"""
The stochastic actor and the critic that RLKNF needs and direct gradient does not.

RLKNF is the PPO half of the plan section 9 comparison: reinforcement learning
over the K-Nearest Frames teacher. It shares the environment, the reward and
the rollout with the direct gradient variant and differs only in the update
(`docs/rlknf.md`), but the update needs three things the deterministic policy
does not have, and they live here so that `MmmPolicy` -- which the exporter,
the C++ engine and the viewer all read -- stays exactly what it was.

What PPO needs that direct gradient does not
--------------------------------------------
1. **A distribution over actions.** Direct gradient differentiates the reward
   with respect to the action, so the action can be a single deterministic
   pose. PPO cannot: it never differentiates the reward at all. It perturbs the
   action, keeps what scored well, and needs a probability density to say how
   much more likely the new policy makes an action than the old one did. So the
   pose becomes the mean of a Gaussian and the sampled pose is the action.

2. **A per dimension scale.** The action here is a whole pose: 144 numbers that
   are 6D rotation components living near -1..1, one hips height near 90, and
   six root velocity components. A single scalar standard deviation across all
   151 is meaningless -- noise that barely moves the height would destroy every
   rotation. The scale is therefore initialised from the database's own per
   dimension standard deviation, so "explore a little" means the same fraction
   of each dimension's real range.

3. **A critic.** PPO's advantage needs a baseline, and with a 151 dimensional
   action and a reward dominated by a few terms the gradient is unusable
   without one.

The critic is memoryless, and that is a limitation
--------------------------------------------------
It reads the same vector the policy reads -- joystick concatenated with the
previous pose -- through an MLP, with none of the backbone's recurrent state.
The policy's hidden state carries gait phase and the last few frames of
history, so the critic is estimating the value of a state it can only partly
see, and the value error that results is one of the reasons PPO is expected to
need far more samples here than direct gradient does. Sharing the backbone
would fix it, at the price of pushing value gradients into the actor and making
the section 9 comparison measure the coupling rather than the algorithms. The
honest version with the limitation stated is the more useful experiment.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = [
    "Critic",
    "Exploration",
    "StochasticPolicy",
    "detach_state",
    "pose_scale_from_database",
]


def detach_state(state):
    """Cut the graph from a backbone state of any shape.

    Each backbone keeps a different kind of state -- `MambaState` holds two
    lists of tensors, the GRU baseline a single tensor, the transformer a
    cache -- so this dispatches structurally instead of knowing about any of
    them. RLKNF stores the state the scored window starts from and replays the
    window from it during the update; that stored state must not drag the
    collection rollout's graph along with it.
    """
    if state is None:
        return None
    if hasattr(state, "detach"):
        return state.detach()
    if isinstance(state, (list, tuple)):
        return type(state)(detach_state(item) for item in state)
    if isinstance(state, dict):
        return {key: detach_state(value) for key, value in state.items()}
    return state


def pose_scale_from_database(database, relative_floor: float = 0.1) -> torch.Tensor:
    """Per dimension spread of the real poses, used as the exploration scale.

    Measured rather than chosen, because the pose vector mixes units: 6D
    rotation components near 1, a height in centimetres, and velocities in
    centimetres and radians per second. A single scalar standard deviation
    across all of them would be meaningless.

    The floor is the part that matters
    ----------------------------------
    On the LaFAN1 locomotion skeleton, 14 of the 151 dimensions barely vary at
    all: the vertical linear velocity, the two horizontal components of the
    angular velocity, and several 6D rotation components of joints the
    retarget holds fixed. Their measured standard deviation is around 1e-3,
    five orders of magnitude below the velocity dimensions'.

    Giving those dimensions a proportionally tiny sigma is catastrophic, and
    silently so. The log probability of a Gaussian carries 1/sigma^2, so a
    dimension with sigma = 1e-5 contributes a term 1e10 times the size of a
    normal one, and both the policy gradient and the importance ratio end up
    describing nothing but those few frozen dimensions. Measured on this
    skeleton, one PPO step moved the output of such a dimension by 188 times
    its own data spread while the median dimension moved by 0.25.

    So the floor is relative to the *block* a dimension belongs to -- rotations,
    height, linear velocity, angular velocity -- since the blocks have
    different units and a single absolute floor cannot be right for all four.
    A dimension the data never varies then gets the same order of exploration
    as its neighbours, which is also the honest answer: there is no evidence it
    should be explored more finely, only that it never moved.

    The reference within a block is its *largest* spread, not its median or its
    mean. A block can be mostly degenerate: the root angular velocity is three
    numbers, of which only the one about the up axis ever moves, so its median
    is itself a degenerate value and flooring to a fraction of it would leave
    the two bad dimensions exactly as bad as before. Flooring to a tenth of the
    block's largest spread bounds the ratio between the widest and narrowest
    sigma in a block at 10, and so the ratio between their 1/sigma^2 weights
    at 100.

    Args:
        database: the motion database, read for its poses and joint count.
        relative_floor: each dimension's floor, as a fraction of the largest
            spread within its own block.
    """
    poses = torch.as_tensor(database.animation.poses, dtype=torch.float32)
    scale = poses.std(dim=0)

    n_joints = database.skeleton.n_joints
    rotations = n_joints * 6
    blocks = [
        slice(0, rotations),  # 6D rotations
        slice(rotations, rotations + 1),  # hips height
        slice(rotations + 1, rotations + 4),  # root linear velocity
        slice(rotations + 4, rotations + 7),  # root angular velocity
    ]
    for block in blocks:
        part = scale[block]
        floor = (relative_floor * part.max()).clamp_min(1e-6)
        scale[block] = part.clamp_min(floor)
    return scale


class Critic(nn.Module):
    """State value, as an MLP over the policy's own input vector.

    Args:
        obs_dim: width of `joystick + previous_pose`.
        hidden: width of each hidden layer.
        layers: number of hidden layers.
    """

    def __init__(self, obs_dim: int, hidden: int = 256, layers: int = 2):
        super().__init__()
        widths = [obs_dim] + [hidden] * layers
        stack: list[nn.Module] = []
        for a, b in zip(widths[:-1], widths[1:]):
            stack += [nn.Linear(a, b), nn.SiLU()]
        stack.append(nn.Linear(widths[-1], 1))
        self.net = nn.Sequential(*stack)
        # The reward is a sum of penalties and so is always negative and often
        # large; starting the head at zero is still the right initialisation,
        # but it means the first iterations' advantages are dominated by the
        # value error rather than by the policy. That settles within a few
        # dozen iterations and is visible in the logged `value_loss`.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        """`(..., obs_dim)` -> `(...)`."""
        return self.net(observation).squeeze(-1)


class Exploration(nn.Module):
    """The action standard deviation: one learnable vector with hard bounds.

    Its own module rather than a parameter on the actor so that it has a
    `state_dict` of its own and can be checkpointed beside the critic under
    `extra_modules`, leaving the saved policy tensors byte for byte what a
    direct gradient run would have written. A resumed RLKNF run that silently
    restarted its exploration scale from the initial value would show up as the
    reward dropping and recovering over a few hundred iterations, which is very
    hard to tell from ordinary PPO noise.

    Args:
        action_scale: `(pose_dim,)` per dimension spread of real poses.
        init_fraction: starting standard deviation, as a fraction of it.
        min_fraction: floor. Without one the standard deviation collapses:
            noise is pure cost under `P_teach`, so the fastest way to raise the
            reward is to stop exploring, after which every importance ratio is
            exactly 1 and PPO learns nothing while its logs still look healthy.
        max_fraction: ceiling, so a bad early advantage estimate cannot drive
            the policy into emitting noise.
    """

    def __init__(
        self,
        action_scale: torch.Tensor,
        init_fraction: float = 0.01,
        min_fraction: float = 1e-3,
        max_fraction: float = 0.25,
    ):
        super().__init__()
        if not min_fraction <= init_fraction <= max_fraction:
            raise ValueError(
                "need min_fraction <= init_fraction <= max_fraction; got "
                f"{min_fraction}, {init_fraction}, {max_fraction}"
            )
        scale = action_scale.detach().clone().float()
        self.register_buffer("action_scale", scale)
        self.log_std = nn.Parameter(torch.log(scale * init_fraction))
        self.register_buffer("log_std_min", torch.log(scale * min_fraction))
        self.register_buffer("log_std_max", torch.log(scale * max_fraction))

    def std(self) -> torch.Tensor:
        """The clamped per dimension standard deviation, `(pose_dim,)`.

        Clamped on read rather than in place on the parameter, so the gradient
        still reaches `log_std` from inside the range and the optimizer's
        moments stay consistent with a parameter nobody mutates behind its back.
        """
        return torch.exp(torch.clamp(self.log_std, self.log_std_min, self.log_std_max))

    def fraction(self) -> float:
        """Current standard deviation as a fraction of `action_scale`.

        One number for the log. If it sits on the floor the policy has stopped
        exploring and the run has become an expensive way of doing nothing.
        """
        return float((self.std() / self.action_scale).mean())


class StochasticPolicy(nn.Module):
    """A deterministic `MmmPolicy` read as the mean of a Gaussian, plus a critic.

    Args:
        policy: the Phase 2 policy being polished. Its parameters are the
            actor's parameters; nothing is copied.
        action_scale: `(pose_dim,)` the per dimension spread of real poses,
            from `pose_scale_from_database`.
        init_std_fraction: the standard deviation starts at this fraction of
            `action_scale`. Small on purpose: the action is fed straight back in
            as the next frame's input, so exploration noise is not a nudge to a
            torque, it is a corrupted pose that the policy then has to recover
            from. 0.01 perturbs each dimension by one percent of its real range.
        min_std_fraction, max_std_fraction: see `Exploration`.
        critic_hidden, critic_layers: see `Critic`.
    """

    def __init__(
        self,
        policy,
        action_scale: torch.Tensor,
        init_std_fraction: float = 0.01,
        min_std_fraction: float = 1e-3,
        max_std_fraction: float = 0.25,
        critic_hidden: int = 256,
        critic_layers: int = 2,
    ):
        super().__init__()
        self.policy = policy
        self.exploration = Exploration(
            action_scale, init_std_fraction, min_std_fraction, max_std_fraction
        )
        self.critic = Critic(policy.spec.input_dim, critic_hidden, critic_layers)

    # -- distribution -----------------------------------------------------

    def std(self) -> torch.Tensor:
        return self.exploration.std()

    def distribution(self, mean: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(mean, self.std().expand_as(mean))

    def initial_state(self, batch: int, device=None, dtype=torch.float32):
        return self.policy.initial_state(batch, device=device, dtype=dtype)

    # -- acting -----------------------------------------------------------

    def act(self, joystick, previous_pose, state=None, deterministic: bool = False):
        """One frame: sample an action and score it.

        Returns:
            `(action, log_prob, value, new_state, mean)` with `action`
            `(B, pose_dim)`, `log_prob` and `value` `(B,)`. The log probability
            is summed over the pose dimensions, since the Gaussian is diagonal
            and the action is the whole pose at once.
        """
        mean, _contacts, new_state = self.policy.step(joystick, previous_pose, state)
        distribution = self.distribution(mean)
        action = mean if deterministic else distribution.sample()
        log_prob = distribution.log_prob(action).sum(dim=-1)
        value = self.critic(self.policy.build_input(joystick, previous_pose))
        return action, log_prob, value, new_state, mean

    def evaluate(self, joystick, previous_pose, actions, state=None):
        """Re-score a stored window under the current parameters.

        Args:
            joystick: `(B, T, joystick_dim)` as recorded.
            previous_pose: `(B, T, pose_dim)` what was actually fed in at each
                frame, which is the *sampled* action of the frame before. Fed
                from the record rather than from this replay's own output: PPO
                must evaluate the trajectory that was collected, and letting the
                replay feed itself would evaluate a different one that drifts
                further from the record at every frame.
            actions: `(B, T, pose_dim)` the sampled poses whose probability is
                being re-measured.
            state: the backbone state the window started from.

        Returns:
            `(log_prob, entropy, value)`, each `(B, T)`.

        Stepped frame by frame rather than run through the backbone's parallel
        mode. The parallel path is equivalent only where the recurrence is
        exactly linear, which holds for Mamba and not for the GRU and
        transformer baselines this comparison also has to run; stepping is what
        the rollout did, so stepping is what reproduces it. The cost is T policy
        steps per epoch, which is nothing beside the KNN searches the rollout
        already paid for.
        """
        log_probs, entropies, values = [], [], []
        horizon = joystick.shape[1]
        for t in range(horizon):
            mean, _contacts, state = self.policy.step(
                joystick[:, t], previous_pose[:, t], state
            )
            distribution = self.distribution(mean)
            log_probs.append(distribution.log_prob(actions[:, t]).sum(dim=-1))
            entropies.append(distribution.entropy().sum(dim=-1))
            values.append(
                self.critic(self.policy.build_input(joystick[:, t], previous_pose[:, t]))
            )
        return (
            torch.stack(log_probs, dim=1),
            torch.stack(entropies, dim=1),
            torch.stack(values, dim=1),
        )

    # -- reporting --------------------------------------------------------

    def mean_std_fraction(self) -> float:
        return self.exploration.fraction()

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

