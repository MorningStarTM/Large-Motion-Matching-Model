"""
Phase 3: RL polish with the KNN teacher in the loop. Learns to beat the teacher.

Plan section 5.4. Two algorithms live here, and they are the plan section 9
comparison:

- **Direct gradient**, `DirectGradientTrainer`. Backpropagates the reward
  through the rollout. See `docs/direct-gradient.md`.
- **RLKNF**, `PpoTrainer`. Reinforcement learning over the K-Nearest Frames
  teacher: PPO with a clipped objective, GAE and a critic. See `docs/rlknf.md`.

They share the environment, the reward, the rollout, the checkpoint format and
every line of bookkeeping in `Phase3Trainer`, and differ *only* in the update.
That is not tidiness, it is the condition for the comparison meaning anything:
two trainers that each built their own rollout would be compared on their
plumbing as much as on their algorithms.

Direct gradient, per iteration
------------------------------
    roll out H frames keeping the autograd graph
    -> reward every frame
    -> loss = -(reward * alive).sum()
    -> backward through all H steps, clip, step

That is Phase 1's training loop with a different loss. There is no critic, no
action distribution, no advantage estimation and no clipped objective.

RLKNF, per iteration
--------------------
    roll out H+1 frames under no_grad, sampling each pose from a Gaussian
    -> reward every frame
    -> GAE over the H transitions, bootstrapped from the extra frame
    -> several epochs of the clipped surrogate on the recorded window

The extra frame exists so the final transition has a real bootstrap value
rather than a zero that would tell the critic the episode ended when it only
stopped being recorded.

What to watch
-------------
Reward curves cannot tell "better motion" from "better at the reward", so every
term is logged separately. The known failure modes are visible only that way: a
frozen arm is `jerk` collapsing while `teach` climbs, and mincing steps are
`slide` collapsing while `path` climbs. Render rollouts every few iterations
regardless; the plan says so twice.

RLKNF adds one more gauge, `std`, the exploration scale as a fraction of the
data's own spread. If it sits on its floor the policy has stopped exploring,
every importance ratio is 1, and the run is an expensive no-op whose reward
curve still looks fine.

Why there is no "best" checkpoint
---------------------------------
Phase 1 and Phase 2 keep a best checkpoint because they have a held out
validation loss: an honest measure of the thing actually wanted, on data the
model did not train on. Phase 3 has no such measure. The reward *is* the
training objective, and the whole reason the plan insists on visual inspection
is that a higher reward does not reliably mean better motion -- that is what
reward hacking means. Selecting a checkpoint by reward would therefore pick
whichever policy best exploited the metric that is least trusted, and would do
it silently.

So this saves on a schedule instead: `last.safetensors` every `save_every`
iterations as the resume point, and a numbered `iter_NNNNNN.safetensors` every
`snapshot_every` iterations as a record of the progression. Choosing among them
is a decision made by rendering rollouts and looking, which is the only
instrument that can tell the two apart.
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import dataclass, field

import torch

from mmm.models.stochastic import (
    StochasticPolicy,
    detach_state,
    pose_scale_from_database,
)
from mmm.training.checkpoints import (
    load_checkpoint,
    load_extra_module,
    read_metadata,
    save_checkpoint,
)
from mmm.training.reward import RewardWeights, reward

__all__ = [
    "DirectGradientConfig",
    "DirectGradientTrainer",
    "Phase3Trainer",
    "PpoConfig",
    "PpoTrainer",
]


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over the frames that are still alive.

    `clamp_min(1)` rather than a guard: a batch in which nothing is alive is
    caught earlier and fatally, and this must not be the place that quietly
    turns it into a zero.
    """
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


# --------------------------------------------------------------- shared parts


class Phase3Trainer:
    """Everything both Phase 3 algorithms do identically.

    Subclasses set `algorithm`, build `self.optimizer`, and implement `train`
    and `_log`. Resume, checkpoint writing, history and divergence handling are
    here once so that a fix to any of them cannot land on one algorithm and
    miss the other -- which, in a comparison, would read as a result.

    Args:
        policy: the Phase 2 checkpoint to polish, already on `config.device`.
            Always the plain `MmmPolicy`, even for RLKNF, so that what gets
            written to disk is loadable by the viewer and the exporter with
            nothing to strip.
        env: a `mmm.envs.kinematic_env.KinematicEnv`.
        config: the algorithm's config dataclass.
        checkpoint_dir: where checkpoints and `history.json` are written.
        architecture: the architecture dict from the Phase 2 manifest, carried
            into this run's checkpoints so the result stays loadable by
            `build_policy` without the original checkpoint beside it.
    """

    algorithm = "unset"

    def __init__(
        self,
        policy,
        env,
        config,
        checkpoint_dir: str = "runs/phase3",
        architecture: dict | None = None,
    ):
        self.policy = policy
        self.env = env
        self.config = config
        self.checkpoint_dir = checkpoint_dir
        self.architecture = architecture or {}
        self.history: dict[str, list] = {}
        self.start_iteration = 1
        self.optimizer: torch.optim.Optimizer | None = None

        os.makedirs(checkpoint_dir, exist_ok=True)

    # -- subclass hooks ---------------------------------------------------

    def _extra_modules(self) -> dict:
        """Training machinery that is not part of the deployed policy.

        Empty for direct gradient, which has none; RLKNF's critic and
        exploration scale go here.
        """
        return {}

    def _log(self, iteration: int, metrics: dict, seconds: float) -> None:
        raise NotImplementedError

    def train(self) -> dict:
        raise NotImplementedError

    # -- resume -----------------------------------------------------------

    def resume(self, path: str) -> int:
        """Continue a run from a checkpoint, returning the next iteration.

        Restores the weights, the optimizer moments and the iteration counter,
        so a resumed run continues the same optimisation rather than restarting
        Adam's moments from zero -- which would show up as a visible jolt in
        the reward for the first few hundred iterations.

        The history is restored too, so a run interrupted halfway still ends
        with one continuous curve to plot rather than two fragments.
        """
        # Checked before anything is loaded. The two trainers hold different
        # optimizer parameter groups, so a cross-algorithm resume would fail
        # somewhere inside Adam's state_dict with a shape error that says
        # nothing about what actually went wrong.
        saved = (read_metadata(path) or {}).get("algorithm")
        if saved and saved != self.algorithm:
            raise ValueError(
                f"{path} was written by the {saved!r} trainer but this is "
                f"{self.algorithm!r}. Resuming across algorithms would restore "
                "optimizer moments belonging to a different objective; start a "
                "fresh run from that checkpoint with --checkpoint instead."
            )

        metadata = load_checkpoint(
            path, policy=self.policy, optimizer=self.optimizer, device=self.config.device
        )
        # `load_state_dict` copies into the existing tensors, so these stay on
        # whatever device they were built on.
        for name, module in self._extra_modules().items():
            load_extra_module(path, name, module)

        finished = int(metadata.get("iteration") or 0)
        self.start_iteration = finished + 1

        history_path = os.path.join(os.path.dirname(path), "history.json")
        if os.path.isfile(history_path):
            with open(history_path, encoding="utf-8") as handle:
                self.history = json.load(handle) or {}
            # Drop anything after the checkpoint: `last.safetensors` is written
            # every `save_every` iterations while the history is written with
            # it, so a crash can leave the history ahead of the weights. Keeping
            # those rows would plot iterations the resumed weights never saw.
            keep = [i for i, v in enumerate(self.history.get("iteration", [])) if v <= finished]
            if keep:
                cut = keep[-1] + 1
                self.history = {k: v[:cut] for k, v in self.history.items()}

        print(
            f"resumed {path} at iteration {finished}; continuing from "
            f"{self.start_iteration}"
        )
        return self.start_iteration

    # -- divergence -------------------------------------------------------

    def _raise_all_diverged(self, episode, iteration: int) -> None:
        """Every frame was marked diverged, so the loss would be exactly zero.

        Raised rather than skipped, because a run in this state looks healthy
        from the outside -- iterations tick by, checkpoints are written -- while
        the gradient is identically zero and nothing is learned. Silently
        training nothing for an hour of GPU time is a worse outcome than
        stopping, so this is deliberately fatal.
        """
        n_joints = self.env.n_joints
        height = episode.poses[..., n_joints * 6].detach()
        low, high = self.env.divergence_height
        raise RuntimeError(
            f"iteration {iteration}: every frame of every episode diverged, so "
            f"the loss is zero and nothing would be learned.\n"
            f"  hips height observed: {float(height.min()):.1f} to "
            f"{float(height.max()):.1f}\n"
            f"  accepted range:       {low:.1f} to {high:.1f}\n"
            "Either the checkpoint does not produce usable poses, or the "
            "accepted range does not match this dataset's units -- the default "
            "is centimetres, as in LaFAN1 resolved. Set KinematicEnv("
            "divergence_height=...) if the data is in metres."
        )

    # -- reporting --------------------------------------------------------

    def _record(self, iteration: int, metrics: dict) -> None:
        self.history.setdefault("iteration", []).append(iteration)
        for name, value in metrics.items():
            self.history.setdefault(name, []).append(value)

    def _save(self, name: str, iteration: int, metrics: dict) -> None:
        # The optimizer goes in because Phase 3 runs are long and get
        # interrupted -- a Colab session ending at iteration 4000 of 5000 is a
        # normal event, not an exception -- and resuming without Adam's moments
        # restarts them at zero, which shows up as a jolt in the reward for the
        # first few hundred iterations afterwards. `publish_checkpoint.py`
        # strips it again before anything is published.
        save_checkpoint(
            os.path.join(self.checkpoint_dir, name),
            self.policy,
            optimizer=self.optimizer,
            metadata={
                "phase": 3,
                "algorithm": self.algorithm,
                "iteration": iteration,
                "architecture": self.architecture,
                "metrics": metrics,
            },
            extra_modules=self._extra_modules(),
        )
        with open(
            os.path.join(self.checkpoint_dir, "history.json"), "w", encoding="utf-8"
        ) as handle:
            json.dump(self.history, handle)


# ------------------------------------------------------------ direct gradient


@dataclass
class DirectGradientConfig:
    """Settings for a direct gradient run.

    `horizon` starts short on purpose. Backpropagating through H chained
    nonlinear steps is BPTT and conditions badly as H grows, so 8 is the
    starting point and 32 the plan's illustrative upper end; grow it only once
    the gradient norm stays stable (`docs/direct-gradient.md` section 6).

    `learning_rate` is far below Phase 1's for a reason: this starts from an
    already trained Phase 2 policy, and Phase 3 is polish. A rate that would be
    reasonable from scratch will destroy a good checkpoint in a few hundred
    steps.
    """

    iterations: int = 1000
    horizon: int = 8
    burn_in: int = 16
    batch: int = 4
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    device: str = "cpu"
    seed: int = 0
    weights: RewardWeights = field(default_factory=RewardWeights)
    log_every: int = 1
    save_every: int = 50
    snapshot_every: int = 500
    smoothing: int = 50


class DirectGradientTrainer(Phase3Trainer):
    """Optimises a policy by backpropagating the reward through the rollout."""

    algorithm = "direct"

    def __init__(
        self,
        policy,
        env,
        config: DirectGradientConfig | None = None,
        checkpoint_dir: str = "runs/phase3",
        architecture: dict | None = None,
    ):
        super().__init__(
            policy, env, config or DirectGradientConfig(), checkpoint_dir, architecture
        )
        self.optimizer = torch.optim.AdamW(
            policy.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

    def train(self) -> dict:
        """Run the configured number of iterations. Returns the history."""
        config = self.config
        self.policy.train()
        started = time.time()
        metrics: dict = {}
        # Seeded from the restored history on a resume, so the reported average
        # carries on from where it was rather than spending the first
        # `smoothing` iterations refilling.
        recent: deque[float] = deque(
            self.history.get("reward", [])[-config.smoothing :], maxlen=config.smoothing
        )

        for iteration in range(self.start_iteration, config.iterations + 1):
            episode = self.env.rollout(
                self.policy,
                horizon=config.horizon,
                batch=config.batch,
                burn_in=config.burn_in,
                seed=config.seed + iteration,
                keep_graph=True,
            )

            per_frame, terms = reward(
                weights=config.weights,
                frame_time=self.env.frame_time,
                **episode.reward_inputs(self.env.skeleton),
            )

            # Diverged frames contribute nothing. Their gradient would describe
            # the explosion rather than the policy, and it would dominate: a
            # blown up rollout's numbers are orders of magnitude larger than a
            # healthy one's.
            alive = episode.alive.to(per_frame.dtype)
            if float(alive.sum()) == 0.0:
                self._raise_all_diverged(episode, iteration)
            live_frames = alive.sum().clamp_min(1.0)
            loss = -(per_frame * alive).sum() / live_frames

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.policy.parameters(), config.grad_clip
            )
            self.optimizer.step()

            metrics = {
                "loss": float(loss),
                "reward": float((per_frame * alive).sum() / live_frames),
                "grad_norm": float(grad_norm),
                "alive_fraction": float(alive.mean()),
            }
            for name, value in terms.items():
                metrics[name] = float((value * alive).sum() / live_frames)

            recent.append(metrics["reward"])
            metrics["reward_smoothed"] = sum(recent) / len(recent)
            self._record(iteration, metrics)

            if iteration % config.log_every == 0:
                self._log(iteration, metrics, time.time() - started)

            if iteration % config.save_every == 0:
                self._save("last.safetensors", iteration, metrics)
            if config.snapshot_every and iteration % config.snapshot_every == 0:
                self._save(f"iter_{iteration:06d}.safetensors", iteration, metrics)

        if metrics:
            self._save("last.safetensors", config.iterations, metrics)
        return self.history

    def _log(self, iteration: int, metrics: dict, seconds: float) -> None:
        print(
            f"iter {iteration:5d}/{self.config.iterations} "
            f"| reward {metrics['reward']:9.3f} "
            f"(avg {metrics['reward_smoothed']:9.3f}) "
            f"| slide {metrics['slide']:7.3f} jerk {metrics['jerk']:6.3f} "
            f"path {metrics['path_position']:6.2f}/{metrics['path_facing']:5.3f} "
            f"teach {metrics['teach']:6.3f} move {metrics['move']:6.3f} "
            f"| grad {metrics['grad_norm']:7.3f} "
            f"| alive {metrics['alive_fraction']:.2f} "
            f"| {seconds:.0f}s",
            flush=True,
        )


# -------------------------------------------------------------------- RLKNF


class _TapedActor:
    """Makes a `StochasticPolicy` look like the policy `KinematicEnv` expects.

    The environment calls `initial_state` and `step` and feeds the returned
    pose back in as the next frame's input. A PPO actor has to do the same
    thing while also recording what it sampled and what it believed, so this
    presents the deterministic three-value interface outward and keeps a tape
    inward.

    Written as an adapter rather than as a mode inside `KinematicEnv` on
    purpose: the environment is the shared half of the section 9 comparison,
    and an `if ppo:` branch inside its inner loop is exactly the kind of thing
    that ends up differing between the two runs.
    """

    def __init__(self, agent: StochasticPolicy):
        self.agent = agent
        self.tape: list[dict] = []

    def initial_state(self, batch: int, device=None, dtype=torch.float32):
        return self.agent.initial_state(batch, device=device, dtype=dtype)

    def step(self, joystick, previous_pose, state=None):
        recorded_state = detach_state(state)
        action, log_prob, value, new_state, _mean = self.agent.act(
            joystick, previous_pose, state
        )
        self.tape.append(
            {
                "state": recorded_state,
                "joystick": joystick,
                "previous_pose": previous_pose,
                "action": action,
                "log_prob": log_prob,
                "value": value,
            }
        )
        # No contact logits: the environment ignores them, and inventing a
        # distribution over them would add a head to the comparison that the
        # direct gradient variant does not have.
        return action, None, new_state


@dataclass
class PpoConfig:
    """Settings for an RLKNF run.

    `horizon` is longer than the direct gradient default because nothing is
    backpropagated through time here: the limit is how far GAE can usefully
    assign credit, not how far a gradient survives, so the BPTT conditioning
    argument that keeps direct gradient at 8 does not apply.

    `batch` is larger for the opposite reason. Direct gradient gets an exact
    gradient from one rollout; PPO estimates one from scored samples and its
    noise falls as the square root of the sample count, so it needs many more
    episodes per update to see the same signal (`docs/rlknf.md` section 2).

    `learning_rate` is far below the direct gradient default and far below what
    PPO papers use, and it has to be. AdamW's step size is set by the learning
    rate rather than by the gradient magnitude, and the log probability of a
    151 dimensional Gaussian is a very sharp function of the mean, so the usual
    numbers move the policy enormously in the only distance that matters here.
    Measured on the LaFAN1 locomotion skeleton, one step at 3e-5 moved the
    median output dimension by 0.22 of its data spread and produced an
    approximate KL of 1.5e5; 1e-7 moves it by 5e-4 and lands near `target_kl`.

    These defaults are chosen on the health of the update -- a KL just below
    target, most epochs used, a low clip fraction -- and not on a measured
    reward improvement. Sixty iterations is nowhere near enough to see one: the
    reward difference between iterations is dominated by which episodes were
    drawn, and the direct gradient run needed around two thousand iterations
    before its own signal cleared that noise. Treat them as a starting point
    that is known not to be destructive, not as a calibration.

    `target_kl` is the guard that makes a wrong learning rate visible instead
    of silently destructive: the epoch loop stops as soon as the update has
    moved the policy further than that, and `epochs_used` in the log says how
    often it fired. A run that never gets past its first epoch has too high a
    learning rate.

    `entropy_coef` defaults to 0 and the exploration floor does the work
    instead. An entropy bonus on a 151 dimensional Gaussian is a large, blunt
    pressure that fights `P_teach` directly; a hard floor keeps exploration
    alive without putting a second term in the objective being compared.
    """

    iterations: int = 1000
    horizon: int = 32
    burn_in: int = 16
    batch: int = 16
    learning_rate: float = 1e-7
    critic_learning_rate: float = 3e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    target_kl: float = 0.02
    init_std_fraction: float = 0.1
    min_std_fraction: float = 0.01
    max_std_fraction: float = 0.5
    critic_hidden: int = 256
    critic_layers: int = 2
    device: str = "cpu"
    seed: int = 0
    weights: RewardWeights = field(default_factory=RewardWeights)
    log_every: int = 1
    save_every: int = 50
    snapshot_every: int = 500
    smoothing: int = 50


class PpoTrainer(Phase3Trainer):
    """RLKNF: PPO with the K-Nearest Frames teacher in the loop.

    Args:
        policy: the Phase 2 policy to polish. It becomes the mean of the
            action distribution; it is not copied, and it is what gets saved.
        env: the same `KinematicEnv` the direct gradient trainer uses.
        config: see `PpoConfig`.
        checkpoint_dir: where checkpoints and `history.json` are written.
        architecture: carried into the checkpoints.
        action_scale: `(pose_dim,)` per dimension exploration scale. Defaults
            to the standard deviation of the database's own poses, which is the
            only scale that means the same thing in every dimension of a pose
            vector mixing 6D rotation components, a height and velocities.
    """

    algorithm = "ppo"

    def __init__(
        self,
        policy,
        env,
        config: PpoConfig | None = None,
        checkpoint_dir: str = "runs/phase3_rlknf",
        architecture: dict | None = None,
        action_scale: torch.Tensor | None = None,
    ):
        super().__init__(policy, env, config or PpoConfig(), checkpoint_dir, architecture)
        config = self.config

        if action_scale is None:
            action_scale = pose_scale_from_database(env.database)
        self.agent = StochasticPolicy(
            policy,
            action_scale.to(config.device),
            init_std_fraction=config.init_std_fraction,
            min_std_fraction=config.min_std_fraction,
            max_std_fraction=config.max_std_fraction,
            critic_hidden=config.critic_hidden,
            critic_layers=config.critic_layers,
        ).to(config.device)

        # Three groups, because the critic learns from scratch while the actor
        # is being polished: one learning rate cannot be right for both. A
        # critic kept at the actor's rate stays uninformative for thousands of
        # iterations, and every advantage in that window is mostly value error.
        self.optimizer = torch.optim.AdamW(
            [
                {"params": list(self.policy.parameters()), "lr": config.learning_rate},
                {
                    "params": list(self.agent.exploration.parameters()),
                    "lr": config.learning_rate,
                },
                {
                    "params": list(self.agent.critic.parameters()),
                    "lr": config.critic_learning_rate,
                },
            ],
            weight_decay=config.weight_decay,
        )

    def _extra_modules(self) -> dict:
        return {"critic": self.agent.critic, "exploration": self.agent.exploration}

    # -- collection -------------------------------------------------------

    def _collect(self, iteration: int) -> tuple[dict, dict]:
        """One batch of sampled episodes, plus the metrics describing it.

        Rolls out `horizon + 1` frames and scores all of them, then trains on
        the first `horizon` transitions. The extra frame is the bootstrap: GAE
        needs V(s_{t+1}) for the last transition too, and using zero there
        would teach the critic that the window's end is the end of the episode,
        which it is not.
        """
        config = self.config
        actor = _TapedActor(self.agent)

        with torch.no_grad():
            episode = self.env.rollout(
                actor,
                horizon=config.horizon + 1,
                batch=config.batch,
                burn_in=config.burn_in,
                seed=config.seed + iteration,
                keep_graph=False,
            )
            per_frame, terms = reward(
                weights=config.weights,
                frame_time=self.env.frame_time,
                **episode.reward_inputs(self.env.skeleton),
            )

        alive = episode.alive.to(per_frame.dtype)
        if float(alive.sum()) == 0.0:
            self._raise_all_diverged(episode, iteration)

        # The tape also holds the burn-in frames, which warmed the recurrent
        # state and are not scored. Slicing from the end rather than counting
        # burn-in forward keeps this correct whatever the environment does
        # before the scored window.
        tape = actor.tape[-(config.horizon + 1) :]

        def stacked(key):
            return torch.stack([entry[key] for entry in tape], dim=1)

        horizon = config.horizon
        data = {
            "joystick": stacked("joystick")[:, :horizon],
            "previous_pose": stacked("previous_pose")[:, :horizon],
            "action": stacked("action")[:, :horizon],
            "log_prob": stacked("log_prob")[:, :horizon],
            "value": stacked("value"),
            "state": tape[0]["state"],
            "reward": per_frame,
            "alive": alive,
        }

        mask = alive[:, :horizon]
        metrics = {
            "reward": float(_masked_mean(per_frame[:, :horizon], mask)),
            "alive_fraction": float(mask.mean()),
            "std": self.agent.mean_std_fraction(),
        }
        for name, value in terms.items():
            metrics[name] = float(_masked_mean(value[:, :horizon], mask))
        return data, metrics

    def _advantages(self, data: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generalised advantage estimation over the scored window.

        Returns `(advantages, returns, mask)`, each `(B, horizon)`.

        A frame whose successor is dead gets no bootstrap and stops the
        backward recursion there, so an episode that diverged mid window
        contributes its real frames and nothing beyond them. Without that, the
        value of a blown-up state would leak backwards into the frames that
        were still fine.
        """
        config = self.config
        rewards, values, alive = data["reward"], data["value"], data["alive"]
        horizon = config.horizon

        advantages = torch.zeros_like(rewards[:, :horizon])
        running = torch.zeros_like(rewards[:, 0])
        for t in reversed(range(horizon)):
            nonterminal = alive[:, t + 1]
            delta = rewards[:, t] + config.gamma * values[:, t + 1] * nonterminal - values[:, t]
            running = delta + config.gamma * config.gae_lambda * nonterminal * running
            advantages[:, t] = running

        returns = advantages + values[:, :horizon]
        mask = alive[:, :horizon]

        # Normalised over the live frames only. Including dead frames would
        # shift the mean by however many episodes happened to diverge, which
        # makes the update's scale depend on episode luck rather than on the
        # policy.
        mean = _masked_mean(advantages, mask)
        variance = _masked_mean((advantages - mean) ** 2, mask)
        advantages = (advantages - mean) / (variance.sqrt() + 1e-8)
        return advantages * mask, returns, mask

    # -- update -----------------------------------------------------------

    def _update(self, data: dict) -> dict:
        """`epochs` passes of the clipped surrogate over the collected window.

        The whole batch is one minibatch. The window is recurrent, so a
        minibatch would have to be whole episodes anyway -- the recurrent state
        cannot be sliced mid episode and replayed from nothing -- and at the
        batch sizes this runs at, splitting a few dozen episodes into smaller
        groups buys less than the extra replays cost.
        """
        config = self.config
        advantages, returns, mask = self._advantages(data)
        old_log_prob = data["log_prob"]

        used = 0
        totals = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "clip_fraction": 0.0,
            "grad_norm": 0.0,
        }

        for _epoch in range(config.epochs):
            log_prob, entropy, value = self.agent.evaluate(
                data["joystick"], data["previous_pose"], data["action"], data["state"]
            )

            ratio = torch.exp(log_prob - old_log_prob)
            unclipped = ratio * advantages
            clipped = torch.clamp(ratio, 1.0 - config.clip, 1.0 + config.clip) * advantages
            policy_loss = -_masked_mean(torch.min(unclipped, clipped), mask)
            value_loss = _masked_mean((value - returns) ** 2, mask)
            entropy_mean = _masked_mean(entropy, mask)

            loss = (
                policy_loss
                + config.value_coef * value_loss
                - config.entropy_coef * entropy_mean
            )

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.agent.parameters(), config.grad_clip
            )
            self.optimizer.step()

            with torch.no_grad():
                # Schulman's low variance estimator; it is non-negative, which
                # the naive mean of (old - new) is not, so a run drifting too
                # far per update is visible rather than cancelling itself out.
                difference = log_prob - old_log_prob
                approx_kl = _masked_mean(torch.exp(difference) - 1.0 - difference, mask)
                clip_fraction = _masked_mean(
                    ((ratio - 1.0).abs() > config.clip).to(ratio.dtype), mask
                )

            totals["policy_loss"] += float(policy_loss)
            totals["value_loss"] += float(value_loss)
            totals["entropy"] += float(entropy_mean)
            totals["approx_kl"] += float(approx_kl)
            totals["clip_fraction"] += float(clip_fraction)
            totals["grad_norm"] += float(grad_norm)
            used += 1

            # Stop re-using a batch the policy has already walked away from.
            # The clipped objective bounds the ratio but not the distance
            # travelled, and on a 151 dimensional Gaussian a single epoch can
            # cover more ground than the surrogate is still a valid
            # approximation over.
            if config.target_kl and float(approx_kl) > config.target_kl:
                break

        metrics = {name: value / used for name, value in totals.items()}
        metrics["epochs_used"] = float(used)
        metrics["loss"] = metrics["policy_loss"] + config.value_coef * metrics["value_loss"]
        metrics["value_mean"] = float(_masked_mean(data["value"][:, : config.horizon], mask))
        return metrics

    # -- loop -------------------------------------------------------------

    def train(self) -> dict:
        """Run the configured number of iterations. Returns the history."""
        config = self.config
        self.agent.train()
        started = time.time()
        metrics: dict = {}
        recent: deque[float] = deque(
            self.history.get("reward", [])[-config.smoothing :], maxlen=config.smoothing
        )

        for iteration in range(self.start_iteration, config.iterations + 1):
            data, metrics = self._collect(iteration)
            metrics.update(self._update(data))

            recent.append(metrics["reward"])
            metrics["reward_smoothed"] = sum(recent) / len(recent)
            self._record(iteration, metrics)

            if iteration % config.log_every == 0:
                self._log(iteration, metrics, time.time() - started)

            if iteration % config.save_every == 0:
                self._save("last.safetensors", iteration, metrics)
            if config.snapshot_every and iteration % config.snapshot_every == 0:
                self._save(f"iter_{iteration:06d}.safetensors", iteration, metrics)

        if metrics:
            self._save("last.safetensors", config.iterations, metrics)
        return self.history

    def _log(self, iteration: int, metrics: dict, seconds: float) -> None:
        print(
            f"iter {iteration:5d}/{self.config.iterations} "
            f"| reward {metrics['reward']:9.3f} "
            f"(avg {metrics['reward_smoothed']:9.3f}) "
            f"| slide {metrics['slide']:7.3f} jerk {metrics['jerk']:6.3f} "
            f"path {metrics['path_position']:6.2f}/{metrics['path_facing']:5.3f} "
            f"teach {metrics['teach']:6.3f} move {metrics['move']:6.3f} "
            f"| vloss {metrics['value_loss']:9.2f} kl {metrics['approx_kl']:.4f} "
            f"clip {metrics['clip_fraction']:.2f} std {metrics['std']:.4f} "
            f"ep {metrics['epochs_used']:.1f}/{self.config.epochs} "
            f"| alive {metrics['alive_fraction']:.2f} "
            f"| {seconds:.0f}s",
            flush=True,
        )
