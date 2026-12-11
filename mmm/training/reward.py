"""
Phase 3 reward, per frame (plan section 6.4).

    reward_t = -(alpha P_slide + beta P_jerk + gamma P_path + lambda P_teach
                 + nu P_move + mu P_limit)

Why P_move exists
-----------------
Without it, the optimum of this reward is a statue. Measured on a Phase 3 run
of 2500 iterations at horizon 8: the policy converged on a pose constant to
four decimal places while the root glided on, and it scored well doing it --
`P_slide` near zero because the feet never move, `P_jerk` at 0.017 because
nothing accelerates, and `P_teach` small because the scored window ends 16
frames after a real seed pose, before the drift has had time to show. Per joint
it articulated 0.012 of what real motion does.

`P_teach` does not stop this, and it is important to understand why. The
teacher is `KnnController.reference_pose`, which is a *pure function* of the
student's pose and the desired path: it holds no playback state, so it is
re-queried from scratch every frame. A student that stops moving therefore
submits the same query every frame and gets the same answer back. Measured over
300 frames, the median change in the teacher's answer between consecutive
frames is exactly zero, and 90% of frames are below 0.07 cm. The leash freezes
with the policy, and then stops pulling.

P_move breaks that by taking its target from inside the matched clip rather
than from the sequence of the teacher's answers. The teacher matched some real
database row; that row has a real successor, and the difference between them is
genuine motion. A frozen student has zero joint velocity against a target that
does not, so the penalty is large and does not vanish as the policy freezes.

Taking the velocity from consecutive teacher *answers* instead would not work.
They are nearest neighbour lookups with no temporal continuity: zero for 90% of
frames, then a 5 to 125 cm jump when the match snaps to another clip. As a
velocity target that is zero almost everywhere, which rewards freezing harder,
plus occasional noise.

- P_slide  foot sliding, the most visible animation bug. Measured in *world*
           space, via the realised root: in character space a planted foot
           sweeps backwards at the character's own speed, so the term rewards
           standing still. See `mmm.eval.foot_sliding`.
- P_jerk   the second difference of joint position, that is acceleration.
- P_path   root position and facing error against the desired path.
- P_teach  FK distance to the KNN teacher's reference pose. Acts like the KL
           penalty in RLHF, but it is *not* on its own a defence against the
           policy freezing -- see P_move.
- P_move   difference between the student's joint velocity and the velocity of
           the real motion at the frame the teacher matched. This is what makes
           standing still expensive.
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

__all__ = ["RewardWeights", "moving_penalty", "reward"]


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
    and looks wrong, in the same role the KL penalty plays in RLHF. It is not,
    by itself, what stops the policy freezing; `move` is.

    `move` should not be set to zero. With it off, the reward's optimum is a
    statue -- see this module's docstring for the measurement.
    """

    slide: float = 1.0
    jerk: float = 1.0
    path_position: float = 1.0
    path_facing: float = 1.0
    teach: float = 1.0
    move: float = 1.0
    limit: float = 1.0


def moving_penalty(
    joint_positions: torch.Tensor, teacher_velocity: torch.Tensor | None
) -> torch.Tensor:
    """How much slower than the real motion the student's joints are, per frame.

    Args:
        joint_positions: `(..., T, J, 3)` the student's FK positions, character
            space. Carries gradient.
        teacher_velocity: `(..., T, J, 3)` the real motion's displacement
            *into* the frame the teacher answered with: the answer frame minus
            its own predecessor in the database, both in character space. Must
            be detached: it comes from an argmin over a database, exactly as
            `teacher_positions` does.
            `None` returns zeros, so a caller that has not plumbed it through
            yet gets the old behaviour and a term reported as zero rather than
            a missing key.

    Returns:
        `(..., T)`, mean over joints, in centimetres per frame.

    Frame 0 is zero because the student has no predecessor there, the same
    convention `mmm.eval.foot_sliding` and `mmm.eval.jitter` use. Measured in
    *character space*, where the root has already been divided out, so this is
    articulation and not travel: a character gliding forward in a fixed pose
    scores badly here, which is the entire point.

    Speeds, one-sidedly -- not the difference of the velocity vectors
    ---------------------------------------------------------------------
    The first version of this term differenced the vectors,
    `|v_student - v_teacher|`, on the reasoning that a limb swung the wrong way
    at the right rate should not count as a solution. That reasoning is sound
    and the term it produced was a disaster, because of what the identity

        E|v_s - v_t|^2  =  |v_s|^2 + |v_t|^2 - 2<v_s, v_t>

    does when the student's velocity is not yet correlated with the target's.
    Measured on the Phase 2 checkpoint at the training horizon, the mean cosine
    between them is **-0.03**: no alignment at all. With the inner product
    gone, the expression is minimised at `v_s = 0`, and so it was -- scaling
    the student's velocities down moved the term monotonically towards its
    floor (2.85 as-is, 1.95 at half speed, 1.13 at zero).

    So the term added to make freezing expensive was instead the single largest
    *reward* for freezing in the objective: 1.72 centimetres per frame, 1.89 of
    weighted reward. A 500 iteration run collected it, dropping articulation
    from 0.282 of real motion to 0.105 and taking 22 of 24 joints below the
    frozen threshold. The vector difference only rewards motion that is already
    correctly aligned, which makes it a guard that works solely on a policy
    that does not need guarding.

    Comparing *speeds* instead removes the inner product from the problem, and
    taking the positive part removes the other direction of cheating:

        relu(|v_teacher| - |v_student|)

    - frozen pays the full `|v_teacher|`, and no amount of shrinking reduces it
    - matching the target's speed, in any direction, pays zero
    - exceeding it pays zero, because overshoot is `P_jerk` and `P_teach`'s to
      price, and charging for it here would reintroduce a ceiling that the
      policy could satisfy by slowing down

    Getting the *direction* right is therefore no longer this term's job. It is
    `P_teach`'s, which compares whole poses against the teacher's answer and is
    the term with the highest priority in the calibration. The division of
    labour is deliberate: this term's only duty is to make standing still cost
    something, and a term with one duty cannot be satisfied by trading it off
    against itself.

    The residual way to cheat is to jitter in place at the target speed, which
    scores zero here while being nonsense. That is the opposite failure, it is
    priced by `P_jerk`, and `scripts/eval_joint_range.py` flags it at a ratio
    above 2.0 -- so it is observable rather than silent, which is the property
    the vector-difference version lacked.
    """
    if teacher_velocity is None:
        return torch.zeros(joint_positions.shape[:-2], dtype=joint_positions.dtype,
                           device=joint_positions.device)

    student_velocity = (
        joint_positions[..., 1:, :, :] - joint_positions[..., :-1, :, :]
    )
    student_speed = torch.linalg.vector_norm(student_velocity, dim=-1)
    teacher_speed = torch.linalg.vector_norm(teacher_velocity[..., 1:, :, :], dim=-1)
    tail = (teacher_speed - student_speed).clamp_min(0.0).mean(dim=-1)
    # Frame 0 carries no student velocity, so scoring it would charge the
    # policy for the whole of the teacher's speed at a frame where it could
    # not have produced one. Built by concatenation rather than by masking in
    # place, which keeps the whole function out of autograd's in-place rules.
    head = torch.zeros_like(tail[..., :1])
    return torch.cat([head, tail], dim=-1)


def reward(
    *,
    joint_positions: torch.Tensor,
    origin: torch.Tensor,
    forward: torch.Tensor,
    teacher_positions: torch.Tensor,
    teacher_velocity: torch.Tensor | None = None,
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

    # origin and forward are what make this measure sliding rather than
    # measuring forward speed; see `mmm.eval.foot_sliding`.
    slide_per_foot = sliding(
        joint_positions, contacts, skeleton, frame_time,
        origin=origin, forward=forward,
    )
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

    p_move = moving_penalty(joint_positions, teacher_velocity)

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
        + weights.move * p_move
        + weights.limit * p_limit
    )

    terms = {
        "slide": p_slide,
        "jerk": p_jerk,
        "path_position": p_path_position,
        "path_facing": p_path_facing,
        "teach": p_teach,
        "move": p_move,
        "limit": p_limit,
        "total": total,
    }
    return -total, terms
