"""
Phase 3: RL polish with the KNN teacher in the loop. Learns to beat the teacher.

Plan section 5.4. The direct gradient variant is implemented here; PPO is the
section 9 comparison and is not yet written. Both are meant to share the
environment, the reward and the rollout and to differ *only* in the update, or
the comparison measures the plumbing rather than the algorithms
(`docs/direct-gradient.md` section 9), so when PPO lands it joins this module
rather than forking a parallel one.

Direct gradient, per iteration
------------------------------
    roll out H frames keeping the autograd graph
    -> reward every frame
    -> loss = -(reward * alive).sum()
    -> backward through all H steps, clip, step

That is Phase 1's training loop with a different loss. There is no critic, no
action distribution, no advantage estimation and no clipped objective: those
are PPO's, and skipping them is most of Phase 3's complexity
(`docs/direct-gradient.md` section 2.2).

What to watch
-------------
Reward curves cannot tell "better motion" from "better at the reward", so every
term is logged separately and the gradient norm with them. The known failure
modes are visible only that way: a frozen arm is `jerk` collapsing while
`teach` climbs, and mincing steps are `slide` collapsing while `path` climbs.
Render rollouts every few iterations regardless; the plan says so twice.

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

from mmm.training.checkpoints import load_checkpoint, save_checkpoint
from mmm.training.reward import RewardWeights, reward

__all__ = ["DirectGradientConfig", "DirectGradientTrainer"]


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


class DirectGradientTrainer:
    """Optimises a policy by backpropagating the reward through the rollout.

    Args:
        policy: the Phase 2 checkpoint to polish, already on `config.device`.
        env: a `mmm.envs.kinematic_env.KinematicEnv`.
        config: see `DirectGradientConfig`.
        checkpoint_dir: where checkpoints and `history.json` are written.
        architecture: the architecture dict from the Phase 2 manifest, carried
            into this run's checkpoints so the result stays loadable by
            `build_policy` without the original checkpoint beside it.
    """

    def __init__(
        self,
        policy,
        env,
        config: DirectGradientConfig | None = None,
        checkpoint_dir: str = "runs/phase3",
        architecture: dict | None = None,
    ):
        self.policy = policy
        self.env = env
        self.config = config or DirectGradientConfig()
        self.checkpoint_dir = checkpoint_dir
        self.architecture = architecture or {}
        self.history: dict[str, list] = {}
        self.start_iteration = 1

        os.makedirs(checkpoint_dir, exist_ok=True)
        self.optimizer = torch.optim.AdamW(
            policy.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

    def resume(self, path: str) -> int:
        """Continue a run from a checkpoint, returning the next iteration.

        Restores the weights, the optimizer moments and the iteration counter,
        so a resumed run continues the same optimisation rather than restarting
        Adam's moments from zero -- which would show up as a visible jolt in
        the reward for the first few hundred iterations.

        The history is restored too, so a run interrupted halfway still ends
        with one continuous curve to plot rather than two fragments.
        """
        metadata = load_checkpoint(
            path, policy=self.policy, optimizer=self.optimizer, device=self.config.device
        )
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

    def train(self) -> dict:
        """Run the configured number of iterations. Returns the history."""
        config = self.config
        self.policy.train()
        started = time.time()
        metrics: dict = {}
        # Seeded from the restored history on a resume, so the reported average
        # and the best-checkpoint test carry on from where they were rather
        # than spending the first `smoothing` iterations refilling.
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

    def _log(self, iteration: int, metrics: dict, seconds: float) -> None:
        print(
            f"iter {iteration:5d}/{self.config.iterations} "
            f"| reward {metrics['reward']:9.3f} "
            f"(avg {metrics['reward_smoothed']:9.3f}) "
            f"| slide {metrics['slide']:7.3f} jerk {metrics['jerk']:6.3f} "
            f"path {metrics['path_position']:6.2f}/{metrics['path_facing']:5.3f} "
            f"teach {metrics['teach']:6.3f} "
            f"| grad {metrics['grad_norm']:7.3f} "
            f"| alive {metrics['alive_fraction']:.2f} "
            f"| {seconds:.0f}s",
            flush=True,
        )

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
                "algorithm": "direct",
                "iteration": iteration,
                "architecture": self.architecture,
                "metrics": metrics,
            },
        )
        with open(
            os.path.join(self.checkpoint_dir, "history.json"), "w", encoding="utf-8"
        ) as handle:
            json.dump(self.history, handle)
