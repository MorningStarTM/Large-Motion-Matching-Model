"""
Phase 3 reward, per frame (plan section 6.4).

    reward_t = -(alpha P_slide + beta P_jerk + gamma P_path + lambda P_teach
                 + mu P_limit)

- P_slide  foot sliding, the most visible animation bug.
- P_jerk   the second difference of joint position, that is acceleration.
- P_path   root position and facing error against the desired path.
- P_teach  FK distance to the KNN teacher's reference pose. Acts like the KL
           penalty in RLHF and is the main defence against reward hacking.
- P_limit  anatomical joint limit violation. Not yet implemented; see below.

Each term is computed by the matching module in `mmm.eval`, so the quantity
optimised here and the quantity reported in Phase 4 are the same code rather
than two implementations that drift. Everything is differentiable, since the
direct gradient variant backpropagates through all of it
(`docs/direct-gradient.md`).

Every term is returned per frame and unweighted alongside the total, because a
single scalar hides which term a policy is actually optimising. The known
failure modes are precisely visible that way and invisible otherwise: a frozen
arm shows up as `jerk` collapsing while `teach` climbs, and a character taking
tiny steps shows up as `slide` collapsing while `path` climbs.

What must be detached by the caller
-----------------------------------
Two inputs carry no gradient and must be passed already detached:

- `teacher_positions`, because the KNN lookup behind them is an argmin over a
  database. They are a constant target here, exactly as a supervised label is.
- `contacts`, because `detect_contacts` thresholds with hysteresis. The mask is
  a constant multiplying a differentiable velocity.

Both must come from the *teacher's* reference pose during training, not from
the student's own geometry. See `mmm.eval.foot_sliding` for why: a mask derived
from the student's own feet can be driven to all-false by floating a couple of
centimetres off the ground, which zeroes the sliding penalty without improving
anything.

Joint limits (P_limit), still to implement
------------------------------------------
The other four terms all measure the *trajectory*: where the character went and
how smoothly. None of them says anything about whether the body itself is
possible. A policy can score well on all four while bending an elbow backwards
or spinning a knee, because a hyperextended arm slides no feet and misses no
path point. P_limit is the term that makes anatomy part of the objective rather
than something only a human notices in playback.

Decompose each joint's *local* rotation (relative to its parent, which is what
the model predicts) into swing and twist:

- twist  = rotation about the bone's own long axis. This is forearm
           pronation/supination, and shoulder and hip internal/external
           rotation. Limited as a scalar range.
- swing  = how far the bone direction itself has moved off its rest direction.
           Limited as a cone, elliptical and asymmetric because flexion and
           extension ranges differ (a hip flexes ~120 deg forward but extends
           only ~30 deg back).

Treat the two joint kinds differently, since they fail differently:

- Hinges -- RightForeArm/LeftForeArm (elbow) and RightLeg/LeftLeg (knee) --
  have one real degree of freedom. Swing is allowed along the hinge axis only
  (elbow and knee flexion, roughly 0..145 and 0..140 deg, with a few degrees of
  hyperextension). Off axis swing is penalised from near zero: knees and elbows
  do not abduct, and "knee bending sideways" is the single most recognisable
  failure this term exists to stop.
- Ball joints -- RightArm/LeftArm (shoulder), RightUpLeg/LeftUpLeg (hip),
  RightFoot/LeftFoot (ankle), RightHand/LeftHand (wrist), Neck/Neck1/Head, and
  the Spine chain -- get the full elliptical cone plus a twist range.

Spread the spine and neck limits across their chain (Spine/Spine1/Spine2/
Spine3, Neck/Neck1/Head) rather than giving each link a full torso range:
clinical numbers describe the whole torso or whole neck bending, so applying
them per link would permit roughly four times the real motion.

Do NOT hard code clinical goniometry ranges (AAOS/AMA norms) against this
skeleton directly. Those numbers are measured from an anatomical neutral
standing pose, while "zero local rotation" here means whatever the LaFAN1 rest
pose and its retarget convention happen to be. The two frames are not the same,
so a textbook 145 deg elbow limit applied to a raw local rotation is simply in
the wrong coordinate frame and would fire on correct poses.

Derive the limits from the database instead, which is sound because every pose
in LaFAN1 is real motion capture of a real person and therefore anatomically
achievable by construction: run the database through the same swing/twist
decomposition, take a high percentile rather than the outright max so one
retargeting artifact does not widen a limit, pad by a margin (start around 10
percent) since locomotion does not exercise every joint to its true limit, and
use the clinical numbers only as a sanity check and as a fallback for joints
locomotion barely moves, such as the wrists. Store the fitted limits beside the
database keyed by `mmm.teacher.logger.database_fingerprint`, so limits fitted on
one skeleton can never be silently applied to another.

Whatever form the limit takes, the penalty must be a smooth, C1 continuous
hinge -- squared overshoot, flat and zero inside the limit, quadratic outside --
never a hard clamp or an if/else. The direct gradient variant backpropagates
through this term, so a discontinuous derivative at the boundary makes the
gradient jump exactly where the policy spends most of its time: right at the
edge of the allowed range.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mmm.data.skeleton import Skeleton
from mmm.eval.foot_sliding import sliding
from mmm.eval.jitter import jerk
from mmm.eval.path_error import path_error

__all__ = ["RewardWeights", "reward"]


@dataclass
class RewardWeights:
    """Per term weights, all positive; the reward negates the weighted sum.

    The defaults are placeholders, not tuned values, and they are deliberately
    all 1.0 so that an uncalibrated run is obviously uncalibrated rather than
    quietly biased. The terms are in different units and different magnitudes --
    centimetres per second, centimetres per frame squared, centimetres, radians
    -- so leaving these at 1.0 lets whichever term happens to be numerically
    largest dominate the gradient regardless of how much it matters.

    Calibrate them from the validation pass in `docs/direct-gradient.md` section
    11: running the reward over existing teacher and student rollouts reports
    each term's magnitude, which is exactly what is needed to scale them onto a
    comparable footing before the first training run.

    `path` is split into position and facing because they have different units,
    a distance against an angle, so one weight cannot balance both. Plan section
    6.4's single gamma is the case where these two are equal.

    `teach` should start heavy and be relaxed gradually. It is the leash: it is
    what keeps an improving policy from wandering into motion that scores well
    and looks wrong, in the same role the KL penalty plays in RLHF.
    """

    slide: float = 1.0
    jerk: float = 1.0
    path_position: float = 1.0
    path_facing: float = 1.0
    teach: float = 1.0
    limit: float = 1.0


def reward(
    *,
    joint_positions: torch.Tensor,
    origin: torch.Tensor,
    forward: torch.Tensor,
    teacher_positions: torch.Tensor,
    contacts: torch.Tensor,
    desired_origin: torch.Tensor,
    desired_forward: torch.Tensor,
    skeleton: Skeleton,
    weights: RewardWeights | None = None,
    frame_time: float = 1.0 / 60.0,
    joint_limits=None,
) -> tuple[torch.Tensor, dict]:
    """The per frame reward and its unweighted term breakdown.

    Keyword only: there are eight tensors of similar rank here, and a silent
    transposition of two of them would produce a plausible looking reward that
    is measuring the wrong thing.

    Args:
        joint_positions: `(..., T, J, 3)` the student's FK positions, character
            space, ground at y = 0. Carries gradient.
        origin: `(..., T, 3)` the student's realised root, a floor point.
        forward: `(..., T, 2)` the student's realised unit facing in XZ.
        teacher_positions: `(..., T, J, 3)` the KNN teacher's FK positions for
            the same frames. Must be detached.
        contacts: `(..., T, 2)` foot contacts, left then right, detected on the
            teacher's reference pose. Must be detached.
        desired_origin: `(..., T, 3)` the desired root from `step_root`.
        desired_forward: `(..., T, 2)` the desired unit facing.
        skeleton: for joint indices.
        weights: per term weights. Defaults to an uncalibrated `RewardWeights`.
        frame_time: seconds per frame.
        joint_limits: fitted anatomical limits. Until these exist, `P_limit` is
            zero and the term is reported as such rather than omitted, so that a
            log from before and after it lands has the same shape.

    Returns:
        `(reward, terms)`. `reward` is `(..., T)` and negative. `terms` maps
        each term name to its `(..., T)` *unweighted* penalty, plus `total` for
        the weighted sum that was negated. Unweighted, because the point of the
        breakdown is to see the behaviour change, and a weighted term moves when
        the weight is retuned even though the motion did not.
    """
    weights = weights or RewardWeights()

    slide_per_foot = sliding(joint_positions, contacts, skeleton, frame_time)
    p_slide = slide_per_foot.sum(dim=-1)

    p_jerk = jerk(joint_positions).mean(dim=-1)

    p_path_position, p_path_facing = path_error(
        origin, forward, desired_origin, desired_forward
    )

    # Mean over joints, not sum: the magnitude then does not depend on the
    # skeleton's joint count, so a weight tuned on the 24 joint locomotion
    # skeleton still means the same thing on the 22 joint SMPL tree.
    p_teach = torch.linalg.vector_norm(
        joint_positions - teacher_positions, dim=-1
    ).mean(dim=-1)

    if joint_limits is None:
        p_limit = torch.zeros_like(p_jerk)
    else:
        raise NotImplementedError(
            "P_limit is specified in this module's docstring but not yet "
            "implemented; pass joint_limits=None until it is."
        )

    total = (
        weights.slide * p_slide
        + weights.jerk * p_jerk
        + weights.path_position * p_path_position
        + weights.path_facing * p_path_facing
        + weights.teach * p_teach
        + weights.limit * p_limit
    )

    terms = {
        "slide": p_slide,
        "jerk": p_jerk,
        "path_position": p_path_position,
        "path_facing": p_path_facing,
        "teach": p_teach,
        "limit": p_limit,
        "total": total,
    }
    return -total, terms
