"""
Phase 3 entry point: RL polish with the KNN teacher in the loop.

Thin wrapper over `mmm.training.phase3_rl`. Starts from a Phase 2 checkpoint,
builds the kinematic environment around the same database the teacher searches,
and optimises the reward of plan section 6.4.

`--algo` picks the update. `direct` backpropagates the reward through the
rollout (`docs/direct-gradient.md`); `ppo` is RLKNF, reinforcement learning
over the K-Nearest Frames teacher (`docs/rlknf.md`). They are the plan section
9 comparison, so they are one script with one switch rather than two scripts
that quietly drift apart, and everything but the update is shared code.

The defaults of `--horizon`, `--burn-in`, `--batch` and `--learning-rate`
follow whichever algorithm is selected, because the right values differ by an
order of magnitude between them. Pass them explicitly to override.

`--dataset` must describe the same database the Phase 2 rollouts were collected
against -- same source, same `--pattern`, same `--trim-calibration` -- for the
same reason it must in `train_phase2.py`: the teacher searches those rows, and
a different database makes `P_teach` compare against a different teacher.

Local:
    python scripts/train_phase3.py --dataset data/bvh/bvh --checkpoint runs/phase2/best.safetensors --out runs/phase3

Kaggle, direct gradient:
    !python scripts/train_phase3.py \
        --dataset /kaggle/input/datasets/ernestbeckham/lafan1/bvh \
        --checkpoint /kaggle/working/phase2_dagger2_v2/best.safetensors \
        --iterations 2000 --horizon 8 --batch 4 --device cuda \
        --resume auto --run-name phase3_dg --out /kaggle/working/runs/phase3_dg

Kaggle, RLKNF:
    !python scripts/train_phase3.py --algo ppo \
        --dataset /kaggle/input/datasets/ernestbeckham/lafan1/bvh \
        --checkpoint /kaggle/working/phase2_dagger2_v2/best.safetensors \
        --iterations 5000 --device cuda \
        --resume auto --run-name phase3_rlknf --out /kaggle/working/runs/phase3_rlknf

"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from mmm.data.database import MotionDatabase
from mmm.data.prepare import LOCOMOTION_PATTERN, ensure_database
from mmm.envs.joystick import JoystickConfig
from mmm.envs.kinematic_env import KinematicEnv
from mmm.models.runtime import load_policy_from_manifest
from mmm.training.phase3_rl import (
    DirectGradientConfig,
    DirectGradientTrainer,
    PpoConfig,
    PpoTrainer,
)
from mmm.training.reward import RewardWeights
from mmm.workspace import Workspace


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    data = parser.add_argument_group("data")
    data.add_argument("--dataset", required=True, help="BVH source directory")
    data.add_argument("--pattern", default=LOCOMOTION_PATTERN)
    data.add_argument("--max-frames", type=int, default=0)
    data.add_argument("--trim-calibration", action="store_true")
    data.add_argument("--full-skeleton", action="store_true")
    data.add_argument(
        "--elevated-contacts", action="store_true",
        help="label a foot planted at any height, not only near the ground. "
        "Match whatever Phase 2 trained with: P_slide would otherwise "
        "penalise a different set of frames than the policy learned on.",
    )

    model = parser.add_argument_group("model")
    model.add_argument(
        "--checkpoint", required=True,
        help="the Phase 2 checkpoint to polish. Phase 3 is polish, never a "
        "run from scratch: the residual case starts from zero correction, "
        "which is exactly classic motion matching.",
    )
    model.add_argument("--manifest", default="", help="defaults to one beside the checkpoint")
    model.add_argument(
        "--resume", default="",
        help="continue an interrupted Phase 3 run from its checkpoint, "
        "restoring the optimizer, the iteration counter and the history. "
        "'auto' picks up last.safetensors in --out if there is one, which is "
        "what a Colab session that timed out needs.",
    )

    algo = parser.add_argument_group("algorithm")
    algo.add_argument("--algo", default="direct", choices=["direct", "ppo"])
    algo.add_argument("--iterations", type=int, default=1000)
    algo.add_argument(
        "--horizon", type=int, default=None,
        help="scored frames per episode. direct: frames backpropagated "
        "through, so grow from 8 only once the gradient norm stays stable, "
        "because this is BPTT and conditions badly. ppo: how far GAE assigns "
        "credit, which has no such limit, so it starts at 32.",
    )
    algo.add_argument("--burn-in", type=int, default=None)
    algo.add_argument(
        "--batch", type=int, default=None,
        help="episodes per iteration. ppo needs many more than direct: it "
        "estimates its gradient from scored samples and that noise falls only "
        "as the square root of the count.",
    )
    algo.add_argument("--learning-rate", type=float, default=None)
    algo.add_argument("--weight-decay", type=float, default=0.0)
    algo.add_argument("--grad-clip", type=float, default=1.0)
    algo.add_argument("--k", type=int, default=16, help="teacher search breadth")

    ppo = parser.add_argument_group("RLKNF, --algo ppo only")
    ppo.add_argument("--gamma", type=float, default=0.99)
    ppo.add_argument("--gae-lambda", type=float, default=0.95)
    ppo.add_argument("--clip", type=float, default=0.2, help="PPO ratio clip")
    ppo.add_argument(
        "--epochs", type=int, default=4,
        help="passes of the clipped surrogate over each collected batch",
    )
    ppo.add_argument("--value-coef", type=float, default=0.5)
    ppo.add_argument(
        "--target-kl", type=float, default=0.02,
        help="stop re-using a batch once the update has moved the policy "
        "further than this. The logged ep N/M says how often it fired; a run "
        "that never gets past its first epoch has too high a learning rate.",
    )
    ppo.add_argument(
        "--entropy-coef", type=float, default=0.0,
        help="0 by default: the exploration floor keeps the policy exploring "
        "without adding a second term that fights P_teach directly.",
    )
    ppo.add_argument("--critic-learning-rate", type=float, default=3e-4)
    ppo.add_argument("--critic-hidden", type=int, default=256)
    ppo.add_argument("--critic-layers", type=int, default=2)
    ppo.add_argument(
        "--init-std", type=float, default=0.1,
        help="initial action standard deviation, as a fraction of each pose "
        "dimension's own spread in the database, floored per block so that the "
        "dimensions the data holds constant cannot dominate the update. The "
        "sampled pose is fed back in as the next frame's input, so this is not "
        "a nudge to a torque: it is a corrupted pose the policy then has to "
        "recover from.",
    )
    ppo.add_argument(
        "--min-std", type=float, default=0.01,
        help="exploration floor. Without one the standard deviation collapses "
        "-- noise is pure cost under P_teach -- after which every importance "
        "ratio is 1 and PPO learns nothing while the logs still look healthy.",
    )
    ppo.add_argument("--max-std", type=float, default=0.5)

    rewards = parser.add_argument_group("reward weights")
    rewards.add_argument("--w-slide", type=float, default=1.0)
    rewards.add_argument("--w-jerk", type=float, default=1.0)
    rewards.add_argument("--w-path-position", type=float, default=1.0)
    rewards.add_argument("--w-path-facing", type=float, default=1.0)
    rewards.add_argument(
        "--w-move", type=float, default=1.0,
        help="the anti-freeze term: how far the student's joint velocity is "
        "from the real motion's at the frame the teacher matched. Do not set "
        "this to 0 -- with it off, the optimum of this reward is a statue "
        "sliding across the floor, which is what a 2500 iteration run at "
        "horizon 8 actually converged on.",
    )
    rewards.add_argument(
        "--w-teach", type=float, default=1.0,
        help="the leash. Start heavy and relax it: this is what keeps an "
        "improving policy from wandering into motion that scores well and "
        "looks wrong.",
    )

    runtime = parser.add_argument_group("runtime")
    runtime.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    runtime.add_argument("--seed", type=int, default=0)
    runtime.add_argument("--out", default="")
    runtime.add_argument("--run-name", default="phase3")
    runtime.add_argument("--work-dir", default="")
    runtime.add_argument("--database-dir", default="")
    runtime.add_argument("--cache-dir", default="")
    runtime.add_argument("--log-every", type=int, default=1)
    runtime.add_argument(
        "--save-every", type=int, default=50,
        help="iterations between writes of last.safetensors, the resume point",
    )
    runtime.add_argument(
        "--snapshot-every", type=int, default=500,
        help="iterations between numbered snapshots kept as a record of the "
        "progression. No checkpoint is selected by reward: a higher reward "
        "does not reliably mean better motion, so the choice between snapshots "
        "is made by rendering rollouts and looking. 0 disables them.",
    )
    runtime.add_argument(
        "--smoothing", type=int, default=50,
        help="iterations averaged for the reported running mean. Each episode "
        "is a fresh random start and joystick, so a single iteration's reward "
        "reflects episode difficulty as much as policy quality.",
    )

    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    torch.manual_seed(args.seed)

    workspace = Workspace.resolve(
        out=args.out or None,
        database=args.database_dir or None,
        cache=args.cache_dir or None,
        root=args.work_dir or None,
        run_name=args.run_name,
    )
    print(workspace)

    database_path = ensure_database(
        source=args.dataset,
        out_dir=workspace.database,
        cache_dir=workspace.cache,
        pattern=args.pattern,
        max_frames=args.max_frames,
        full_skeleton=args.full_skeleton,
        trim_calibration=args.trim_calibration,
    )
    database = MotionDatabase.load(database_path)
    print(database)

    policy, architecture, _ = load_policy_from_manifest(
        args.checkpoint, manifest=args.manifest or None, device=args.device
    )
    print(f"policy: {policy.n_parameters():,} parameters (from {args.checkpoint})")

    env = KinematicEnv(
        database,
        device=args.device,
        k=args.k,
        joystick_config=JoystickConfig(),
        elevated_contacts=args.elevated_contacts,
    )

    config_class = PpoConfig if args.algo == "ppo" else DirectGradientConfig
    # The four shared knobs default to None so that each algorithm's own
    # dataclass default applies. Hard coding one pair of numbers in the parser
    # would silently give whichever algorithm it did not suit a handicap, and
    # in a section 9 comparison that reads as a result rather than as a flag.
    defaults = config_class()
    common = dict(
        iterations=args.iterations,
        horizon=defaults.horizon if args.horizon is None else args.horizon,
        burn_in=defaults.burn_in if args.burn_in is None else args.burn_in,
        batch=defaults.batch if args.batch is None else args.batch,
        learning_rate=(
            defaults.learning_rate if args.learning_rate is None else args.learning_rate
        ),
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        device=args.device,
        seed=args.seed,
        weights=RewardWeights(
            slide=args.w_slide,
            jerk=args.w_jerk,
            path_position=args.w_path_position,
            path_facing=args.w_path_facing,
            teach=args.w_teach,
            move=args.w_move,
        ),
        log_every=args.log_every,
        save_every=args.save_every,
        snapshot_every=args.snapshot_every,
        smoothing=args.smoothing,
    )

    if args.algo == "ppo":
        config = PpoConfig(
            **common,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip=args.clip,
            epochs=args.epochs,
            value_coef=args.value_coef,
            target_kl=args.target_kl,
            entropy_coef=args.entropy_coef,
            critic_learning_rate=args.critic_learning_rate,
            critic_hidden=args.critic_hidden,
            critic_layers=args.critic_layers,
            init_std_fraction=args.init_std,
            min_std_fraction=args.min_std,
            max_std_fraction=args.max_std,
        )
    else:
        config = DirectGradientConfig(**common)

    print(
        f"algorithm: {args.algo} | horizon {config.horizon} "
        f"batch {config.batch} lr {config.learning_rate:g}"
    )

    with open(os.path.join(workspace.out, "run_args.json"), "w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)

    trainer_class = PpoTrainer if args.algo == "ppo" else DirectGradientTrainer
    trainer = trainer_class(
        policy, env, config, checkpoint_dir=workspace.out, architecture=architecture
    )
    if args.algo == "ppo":
        print(
            f"critic + exploration: "
            f"{trainer.agent.n_parameters() - policy.n_parameters():,} extra "
            "parameters, saved beside the policy and not part of it"
        )

    resume = args.resume
    if resume == "auto":
        candidate = os.path.join(workspace.out, "last.safetensors")
        resume = candidate if os.path.exists(candidate) else ""
        print(f"--resume auto: {'resuming ' + resume if resume else 'nothing to resume from'}")
    if resume:
        trainer.resume(resume)

    trainer.train()
    print(f"done -> {workspace.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
