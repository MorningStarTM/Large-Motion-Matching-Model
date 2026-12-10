"""
Foot sliding: the most visible animation bug, and the headline quality metric.

Written against torch tensors rather than NumPy because Phase 3 differentiates
through this: `mmm.training.reward` imports `sliding` directly as the `P_slide`
term, and the evaluation path calls the same function under `torch.no_grad()`.
One implementation means the quantity optimised in Phase 3 and the quantity
reported in Phase 4 cannot drift apart, which is the kind of mismatch that
silently turns a measurement artifact into a claimed improvement.

Sliding is measured at the same joints contact is detected at -- the toes, not
the ankles; see `mmm.data.contacts` for why -- via `contact_joint_indices`, so
the mask and the penalty cannot refer to different joints.

It must be measured in world space
----------------------------------
`origin` and `forward` are not optional refinements; without them this metric
is backwards. In character space the root's translation has been divided out,
so a foot that is genuinely planted on the ground sweeps *backwards past the
body* at exactly the character's forward speed. Standing still is then the only
way to score zero.

Measured: a window of real LaFAN1 walking scores 17.6 in character space,
while a pose held perfectly still scores 0.0. Phase 3 optimised that for 2500
iterations and converged on precisely what it asked for -- a statue gliding
across the floor, articulating 0.012 of what real motion does. The term was
not being gamed; it was being satisfied.

So `origin` and `forward` convert the feet back to world space before any
differencing. They are kept as arguments rather than being made mandatory only
because `None` has to mean something for the handful of call sites that have no
root to offer, and it means "character space, which is wrong" -- it warns.

Which contacts to pass
----------------------
When *comparing methods*, pass contacts from `detect_contacts`, not a model's
predicted contact head, or a model that simply predicts fewer contacts scores
better for doing less.

When *training* (Phase 3), pass the contacts detected on the KNN teacher's
reference pose, detached. Detecting on the student's own geometry leaves a hole:
lifting both feet a couple of centimetres makes every contact label false, which
drives this term to zero without improving the motion at all. The teacher's mask
is not something the student can influence, so there is nothing to game. The
training mask and the evaluation mask therefore differ deliberately -- training
uses the teacher's contacts as supervision, evaluation measures the student
standing alone.
"""

from __future__ import annotations

import warnings

import torch

from mmm.data.contacts import contact_joint_indices
from mmm.data.skeleton import Skeleton

__all__ = ["sliding", "sliding_report", "world_feet"]


def world_feet(
    foot_positions: torch.Tensor, origin: torch.Tensor, forward: torch.Tensor
) -> torch.Tensor:
    """Character space foot positions to world space, differentiably.

    The torch counterpart of `mmm.data.spaces.from_character_space`, kept here
    rather than added to that module so the NumPy path the whole data pipeline
    depends on is not disturbed. Phase 3 backpropagates through this.

    Args:
        foot_positions: `(..., T, n_feet, 3)` character space.
        origin: `(..., T, 3)` the root's floor point, y ignored.
        forward: `(..., T, 2)` the root's unit facing in XZ.

    Returns:
        `(..., T, n_feet, 3)` world space.
    """
    fx = forward[..., None, 0]
    fz = forward[..., None, 1]
    x, y, z = foot_positions[..., 0], foot_positions[..., 1], foot_positions[..., 2]
    # _rotate_out_of_frame on the horizontal part.
    world_x = x * fz + z * fx + origin[..., None, 0]
    world_z = -x * fx + z * fz + origin[..., None, 2]
    return torch.stack([world_x, y, world_z], dim=-1)


def sliding(
    joint_positions: torch.Tensor,
    contacts: torch.Tensor,
    skeleton: Skeleton,
    frame_time: float = 1.0 / 60.0,
    joints=None,
    origin: torch.Tensor | None = None,
    forward: torch.Tensor | None = None,
) -> torch.Tensor:
    """Horizontal speed of each foot while it is labelled planted.

    Args:
        joint_positions: `(..., n_frames, n_joints, 3)`, character space, with
            the ground at y = 0 and y up.
        contacts: `(..., n_frames, n_feet)`, left foot then right foot. Bool or
            float; floats are used as-is, so a soft mask is allowed.
        skeleton: for the joint indices.
        frame_time: seconds per frame, so the result is in units per second
            rather than units per frame.
        joints: joint names to measure at, left then right. Defaults to the
            toes, matching `detect_contacts`.
        origin: `(..., n_frames, 3)` the realised root floor point, and
            `forward` `(..., n_frames, 2)` its unit facing. Together they put
            the feet back in world space, which is the only space in which this
            measures sliding at all -- see the module docstring. Omitting them
            warns and measures in character space, where real locomotion scores
            worse than a statue.
        forward: see `origin`.

    Returns:
        `(..., n_frames, n_feet)`, zero wherever the foot is not planted.

        Frame 0 is zero: it has no predecessor, so it has no displacement. The
        detector copies frame 1's speed into frame 0 instead, because a spurious
        zero there would read as a stationary foot and attract bad retrievals --
        but for a penalty the opposite is true, and inventing a displacement the
        data does not contain would charge the policy for a frame it did not
        produce.
    """
    feet = contact_joint_indices(skeleton, joints)
    foot_positions = joint_positions[..., feet, :]

    if origin is not None and forward is not None:
        foot_positions = world_feet(foot_positions, origin, forward)
    else:
        warnings.warn(
            "sliding() called without origin/forward, so the feet stay in "
            "character space, where a planted foot sweeps backwards at the "
            "character's own speed. Real walking then scores worse than a "
            "frozen pose. Pass the realised root.",
            stacklevel=2,
        )

    # Horizontal only: a planted foot rising or sinking is a different artifact,
    # and penalising it here would fight the contact detector's own height
    # threshold rather than the sliding this term exists to measure.
    horizontal = foot_positions[..., [0, 2]]
    displacement = horizontal[..., 1:, :, :] - horizontal[..., :-1, :, :]
    speed = torch.linalg.vector_norm(displacement, dim=-1) / frame_time

    leading_zero = torch.zeros_like(speed[..., :1, :])
    speed = torch.cat([leading_zero, speed], dim=-2)

    return speed * contacts.to(speed.dtype)


def sliding_report(
    joint_positions: torch.Tensor,
    contacts: torch.Tensor,
    skeleton: Skeleton,
    frame_time: float = 1.0 / 60.0,
    joints=None,
) -> dict:
    """Summary statistics over one sequence, for the Phase 4 tables.

    Reports the 95th percentile alongside the mean because a rare bad transition
    matters more than the average: a controller that slides badly for three
    frames during every sharp reversal is worse to play than its mean suggests,
    and the mean is dominated by the many frames where nothing is wrong.

    Returns:
        `mean`, `p95` and `max` over planted frames only, plus `planted_frames`
        so a near-zero mean caused by almost nothing being planted is visible
        rather than mistaken for quality.
    """
    with torch.no_grad():
        per_frame = sliding(joint_positions, contacts, skeleton, frame_time, joints)
        planted = contacts.to(torch.bool)
        values = per_frame[planted]
        if values.numel() == 0:
            return {"mean": 0.0, "p95": 0.0, "max": 0.0, "planted_frames": 0}
        return {
            "mean": float(values.mean()),
            "p95": float(torch.quantile(values.float(), 0.95)),
            "max": float(values.max()),
            "planted_frames": int(planted.sum()),
        }
