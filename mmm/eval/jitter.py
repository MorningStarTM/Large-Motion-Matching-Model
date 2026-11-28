"""
Jitter: high frequency noise in the motion.

Torch rather than NumPy for the same reason as `mmm.eval.foot_sliding`:
`mmm.training.reward` differentiates through this as the `P_jerk` term, and the
evaluation path calls it under `torch.no_grad()`, so training and reporting
measure one quantity rather than two that drift.

The measure is the second difference of joint position, `p_t - 2 p_{t-1} +
p_{t-2}`, which is acceleration in frames squared. Plan section 6.4 writes it
exactly this way, so the raw second difference is what this returns by default;
pass `frame_time` to convert into units per second squared when a physically
comparable number is wanted for a table.

Interpreting it
---------------
There is no absolute scale at which jitter is "fine". The reference point is the
mocap itself: run this over the database and the result is the floor, since the
target is motion as smooth as the source rather than smoother than reality.
A model scoring *below* the mocap floor is not winning, it is over-smoothing,
which shows up in playback as floaty, dead motion and is one of the reward
hacking failures plan section 5.4 warns about.

Aggregate per joint as well as overall: raw pose output tends to jitter in the
extremities first, so a wrist going noisy is visible per joint long before it
moves the overall mean.
"""

from __future__ import annotations

import torch

__all__ = ["jerk", "jerk_report"]


def jerk(joint_positions: torch.Tensor, frame_time: float | None = None) -> torch.Tensor:
    """Per joint, per frame jerk magnitude.

    Args:
        joint_positions: `(..., n_frames, n_joints, 3)`.
        frame_time: seconds per frame. When given, the second difference is
            divided by `frame_time ** 2` so the result is an acceleration in
            units per second squared. When None, the raw second difference is
            returned, which is the form plan section 6.4 states.

    Returns:
        `(..., n_frames, n_joints)`.

        Frames 0 and 1 are zero: the second difference needs three frames, and
        those two do not have them. Zero rather than a copied value, because
        this feeds a penalty and fabricating acceleration at the window edge
        would charge the policy for frames it did not produce. It also means
        that a window of length 2 or less contributes nothing rather than
        raising, which matters once short horizons are in use.
    """
    if joint_positions.shape[-3] < 3:
        return torch.zeros_like(joint_positions[..., 0])

    second_difference = (
        joint_positions[..., 2:, :, :]
        - 2.0 * joint_positions[..., 1:-1, :, :]
        + joint_positions[..., :-2, :, :]
    )
    if frame_time is not None:
        second_difference = second_difference / (frame_time * frame_time)

    magnitude = torch.linalg.vector_norm(second_difference, dim=-1)
    leading = torch.zeros_like(magnitude[..., :2, :])
    return torch.cat([leading, magnitude], dim=-2)


def jerk_report(
    joint_positions: torch.Tensor,
    frame_time: float | None = None,
    joint_names=None,
) -> dict:
    """Summary statistics over one sequence, for the Phase 4 tables.

    Args:
        joint_positions: `(..., n_frames, n_joints, 3)`.
        frame_time: as `jerk`.
        joint_names: when given, `per_joint` is keyed by name instead of index,
            which is what makes "the wrists are the problem" readable in a table.

    Returns:
        `mean`, `p95` and `max` over the frames that have a second difference,
        plus `per_joint` means.
    """
    with torch.no_grad():
        per_frame = jerk(joint_positions, frame_time)
        if per_frame.shape[-2] <= 2:
            return {"mean": 0.0, "p95": 0.0, "max": 0.0, "per_joint": {}}

        # Drop the two padded frames so they do not drag every statistic down.
        values = per_frame[..., 2:, :]
        flat = values.reshape(-1).float()
        per_joint_mean = values.reshape(-1, values.shape[-1]).mean(dim=0)

        if joint_names is not None:
            per_joint = {name: float(v) for name, v in zip(joint_names, per_joint_mean)}
        else:
            per_joint = {i: float(v) for i, v in enumerate(per_joint_mean)}

        return {
            "mean": float(flat.mean()),
            "p95": float(torch.quantile(flat, 0.95)),
            "max": float(flat.max()),
            "per_joint": per_joint,
        }
