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
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import torch

from mmm.training.checkpoints import save_checkpoint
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

        os.makedirs(checkpoint_dir, exist_ok=True)
        self.optimizer = torch.optim.AdamW(
            policy.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

    def train(self) -> dict:
        """Run the configured number of iterations. Returns the history."""
        config = self.config
        self.policy.train()
        best = None
        started = time.time()

        for iteration in range(1, config.iterations + 1):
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
            self._record(iteration, metrics)

            if iteration % config.log_every == 0:
                self._log(iteration, metrics, time.time() - started)

            if best is None or metrics["reward"] > best:
                best = metrics["reward"]
                self._save("best.safetensors", iteration, metrics)
            if iteration % config.save_every == 0:
                self._save("last.safetensors", iteration, metrics)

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
            f"| slide {metrics['slide']:7.3f} jerk {metrics['jerk']:6.3f} "
            f"path {metrics['path_position']:6.2f}/{metrics['path_facing']:5.3f} "
            f"teach {metrics['teach']:6.3f} "
            f"| grad {metrics['grad_norm']:7.3f} "
            f"| alive {metrics['alive_fraction']:.2f} "
            f"| {seconds:.0f}s",
            flush=True,
        )

    def _save(self, name: str, iteration: int, metrics: dict) -> None:
        save_checkpoint(
            os.path.join(self.checkpoint_dir, name),
            self.policy,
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
