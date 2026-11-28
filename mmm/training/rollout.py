"""
Autoregressive rollout over a known joystick sequence, shared by all phases.

The model's own previous output is one of its inputs, so training and
evaluation both need a loop that feeds predictions back in while carrying the
backbone's hidden state. Keeping one implementation means Phase 1 drift,
Phase 2 DAgger state collection and Phase 3 episodes cannot diverge in subtle
ways.

This covers the case where the joystick for every frame is known up front: a
window drawn from the database, or a burn-in replayed from recorded poses. The
Phase 3 free-running episode is *not* that case and does not use this function.
There the joystick vector is rebuilt each frame from the character's own
facing, so it depends on where the rollout has got to and cannot be supplied in
advance; `mmm.envs.kinematic_env` owns that loop for exactly that reason.

Teacher forcing and free running are the same loop with different
`sampling_probability`:

    0.0  always feed `ground_truth`             -- teacher forcing
    1.0  always feed the model's own output     -- free running
    0<p<1 sample per frame per batch element    -- scheduled sampling

Differentiability
-----------------
`keep_graph` decides whether the feedback edge carries a gradient. With it off,
the pose is detached before being fed back, so gradients reach each frame's
prediction but never cross from one frame to the previous one -- which is what
Phase 1 wants, and why its window cost stays linear. With it on, the graph
spans the whole horizon and a reward at the last frame can reach the first
frame's decision. That is the mechanism the Phase 3 direct gradient variant is
built on, and it is why the horizon stays short: the cost and the gradient
conditioning both degrade with length (`docs/direct-gradient.md`).
"""

from __future__ import annotations

import torch

__all__ = ["rollout"]


def rollout(
    policy,
    joystick: torch.Tensor,
    initial_pose: torch.Tensor,
    state=None,
    keep_graph: bool = False,
    ground_truth: torch.Tensor | None = None,
    sampling_probability: float = 1.0,
    generator: torch.Generator | None = None,
):
    """Step the policy across a window, feeding its output back in.

    Args:
        policy: anything with `step(joystick, previous_pose, state)`, which is
            `MmmPolicy`'s recurrent interface and is identical across the
            Mamba, GRU and GPT backbones.
        joystick: `(batch, horizon, joystick_dim)`.
        initial_pose: `(batch, pose_dim)`, the pose before frame 0.
        state: backbone hidden state, or None to start fresh.
        keep_graph: keep autograd across the feedback edge. See the module
            docstring.
        ground_truth: `(batch, horizon, pose_dim)` poses to feed instead of the
            model's own. Required when `sampling_probability < 1`.
        sampling_probability: probability of feeding the model's own output.
        generator: optional RNG, so a scheduled sampling run is reproducible.

    Returns:
        `(poses, contacts, state)`. `poses` is `(batch, horizon, pose_dim)`;
        `contacts` is `(batch, horizon, n_feet)` or None when the policy has no
        contact head.
    """
    if sampling_probability < 1.0 and ground_truth is None:
        raise ValueError(
            "sampling_probability < 1 feeds ground truth poses, so "
            "ground_truth must be given"
        )

    batch, horizon = joystick.shape[0], joystick.shape[1]
    if state is None:
        state = policy.initial_state(batch, device=joystick.device, dtype=joystick.dtype)

    fed = initial_pose
    poses, contact_list = [], []

    for t in range(horizon):
        pose_t, contacts_t, state = policy.step(joystick[:, t], fed, state)
        poses.append(pose_t)
        if contacts_t is not None:
            contact_list.append(contacts_t)

        if t + 1 < horizon:
            own = pose_t if keep_graph else pose_t.detach()
            if sampling_probability >= 1.0:
                fed = own
            elif sampling_probability <= 0.0:
                fed = ground_truth[:, t]
            else:
                use_own = (
                    torch.rand(
                        batch, 1, device=pose_t.device, generator=generator
                    )
                    < sampling_probability
                ).to(pose_t.dtype)
                fed = use_own * own + (1.0 - use_own) * ground_truth[:, t]

    contacts = torch.stack(contact_list, dim=1) if contact_list else None
    return torch.stack(poses, dim=1), contacts, state
