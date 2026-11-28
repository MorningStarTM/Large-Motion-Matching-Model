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

import torch

from mmm.data.contacts import contact_joint_indices
from mmm.data.skeleton import Skeleton

__all__ = ["sliding", "sliding_report"]


def sliding(
    joint_positions: torch.Tensor,
    contacts: torch.Tensor,
    skeleton: Skeleton,
    frame_time: float = 1.0 / 60.0,
    joints=None,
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
