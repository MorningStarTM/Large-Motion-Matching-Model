"""
Path following error: does the character go where the joystick asked.

Torch rather than NumPy, for the reason given in `mmm.eval.foot_sliding`:
`mmm.training.reward` differentiates through this as the `P_path` term and the
evaluation path calls it under `torch.no_grad()`.

What "desired" means here
-------------------------
The reference is `TrajectoryPredictor.step_root`'s desired root for *this*
frame -- the spring damper's smoothed target, which is what the KNN teacher
itself follows -- and not the 20/40/60 frame lookahead carried in the joystick
vector. Two reasons. The lookahead is a prediction of the future rather than a
target for now, so a horizon shorter than 20 frames never reaches the first of
its points and the term would be undefined for the short horizons Phase 3
starts with. And the lookahead is already an *input* to the model, so scoring
the model against it partly rewards reproducing its own input rather than
following the player.

Position and facing are returned separately rather than pre-summed. They have
different units -- distance against radians -- so the weighting between them is
a decision for the reward, and keeping them apart means the per term logging
plan section 5.4 asks for can show which of the two a policy is sacrificing.
"""

from __future__ import annotations

import torch

__all__ = ["path_error", "path_error_report"]


def path_error(
    origin: torch.Tensor,
    forward: torch.Tensor,
    desired_origin: torch.Tensor,
    desired_forward: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Position and facing error against the desired root path.

    Args:
        origin: `(..., n_frames, 3)` the realised root, a point on the floor
            under the hips, or `(..., n_frames, 2)` if already reduced to XZ.
        forward: `(..., n_frames, 2)` realised unit forward in the XZ plane.
        desired_origin: the same shape as `origin`, from `step_root`.
        desired_forward: `(..., n_frames, 2)` desired unit forward.

    Returns:
        `(position_error, facing_error)`, each `(..., n_frames)`. Position error
        is a distance in the data's own units; facing error is an unsigned angle
        in radians.
    """
    # The root frame's Y is zero by construction, so dropping it changes
    # nothing -- but doing it explicitly means a caller who passes full 3D
    # positions by mistake gets a ground plane distance rather than one
    # polluted by hip height.
    if origin.shape[-1] == 3:
        origin = origin[..., [0, 2]]
    if desired_origin.shape[-1] == 3:
        desired_origin = desired_origin[..., [0, 2]]

    position_error = torch.linalg.vector_norm(origin - desired_origin, dim=-1)

    # Signed angle between two XZ directions via atan2, then unsigned. atan2 is
    # smooth everywhere except at the origin, which unit vectors never reach,
    # and unlike acos(dot) it does not have infinite gradient as the vectors
    # align -- which is exactly where a well following policy spends its time.
    cross = forward[..., 0] * desired_forward[..., 1] - forward[..., 1] * desired_forward[..., 0]
    dot = forward[..., 0] * desired_forward[..., 0] + forward[..., 1] * desired_forward[..., 1]
    facing_error = torch.atan2(cross, dot).abs()

    return position_error, facing_error


def path_error_report(
    origin: torch.Tensor,
    forward: torch.Tensor,
    desired_origin: torch.Tensor,
    desired_forward: torch.Tensor,
    frame_time: float = 1.0 / 60.0,
) -> dict:
    """Summary statistics over one sequence, for the Phase 4 tables.

    Reports responsiveness separately from accuracy. A controller can track the
    path closely on average and still feel unresponsive, and it is the lag that
    players notice: `facing_lag_frames` is the shift at which the realised
    facing best matches the desired facing, found by correlating the two angle
    sequences, so a controller that follows the path perfectly but half a beat
    late is distinguishable from one that is simply inaccurate.
    """
    with torch.no_grad():
        position, facing = path_error(origin, forward, desired_origin, desired_forward)
        realised_angle = torch.atan2(forward[..., 1], forward[..., 0])
        desired_angle = torch.atan2(desired_forward[..., 1], desired_forward[..., 0])

        lag_frames = _best_lag(realised_angle.reshape(-1), desired_angle.reshape(-1))

        return {
            "position_mean": float(position.mean()),
            "position_p95": float(torch.quantile(position.reshape(-1).float(), 0.95)),
            "facing_mean_rad": float(facing.mean()),
            "facing_p95_rad": float(torch.quantile(facing.reshape(-1).float(), 0.95)),
            "facing_lag_frames": lag_frames,
            "facing_lag_seconds": lag_frames * frame_time,
        }


def _best_lag(realised: torch.Tensor, desired: torch.Tensor, max_lag: int = 30) -> int:
    """The shift, in frames, at which `realised` best matches `desired`.

    Positive means the character reacts *after* the input, which is the normal
    case and the quantity of interest. Searched by brute force over a small
    window, since the sequences are short and this runs once per evaluation.
    """
    n = realised.shape[0]
    if n < 4:
        return 0
    limit = min(max_lag, n - 2)
    best_lag, best_error = 0, None
    for lag in range(0, limit + 1):
        # Compare the character's later frames against the input's earlier ones.
        difference = realised[lag:] - desired[: n - lag]
        # Wrap into (-pi, pi] so a crossing of the angle discontinuity is not
        # read as a near 2*pi error.
        wrapped = torch.atan2(torch.sin(difference), torch.cos(difference))
        error = float(wrapped.abs().mean())
        if best_error is None or error < best_error:
            best_lag, best_error = lag, error
    return best_lag
