"""
Phase 3 entry point: RL polish with the KNN teacher in the loop.

Thin wrapper over `mmm.training.phase3_rl`. Starts from a Phase 2 checkpoint,
builds the kinematic environment around the same database the teacher searches,
and optimises the reward of plan section 6.4.

Only `--algo direct` exists. PPO is the section 9 comparison and is not written
yet; the flag is present so that the comparison, when it lands, is one script
with one switch rather than two scripts that quietly drift apart
(`docs/direct-gradient.md` section 9).

`--dataset` must describe the same database the Phase 2 rollouts were collected
against -- same source, same `--pattern`, same `--trim-calibration` -- for the
same reason it must in `train_phase2.py`: the teacher searches those rows, and
a different database makes `P_teach` compare against a different teacher.

Local:
    python scripts/train_phase3.py --dataset data/bvh/bvh --checkpoint runs/phase2/best.safetensors --out runs/phase3

Kaggle:
    !python scripts/train_phase3.py \\
        --dataset /kaggle/input/datasets/ernestbeckham/lafan1/bvh \\
        --pattern "*" --trim-calibration \\
        --checkpoint /kaggle/working/runs/gpt_2m_dagger1/best.safetensors \\
        --iterations 2000 --horizon 8 --batch 4 \\
        --run-name gpt-2m-rl --out /kaggle/working/runs/gpt_2m_rl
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
from mmm.training.phase3_rl import DirectGradientConfig, DirectGradientTrainer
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
        "--horizon", type=int, default=8,
        help="frames backpropagated through. Grow from 8 only once the "
        "gradient norm stays stable; this is BPTT and conditions badly.",
    )
    algo.add_argument("--burn-in", type=int, default=16)
    algo.add_argument("--batch", type=int, default=4)
    algo.add_argument("--learning-rate", type=float, default=1e-5)
    algo.add_argument("--weight-decay", type=float, default=0.0)
    algo.add_argument("--grad-clip", type=float, default=1.0)
    algo.add_argument("--k", type=int, default=16, help="teacher search breadth")

    rewards = parser.add_argument_group("reward weights")
    rewards.add_argument("--w-slide", type=float, default=1.0)
    rewards.add_argument("--w-jerk", type=float, default=1.0)
    rewards.add_argument("--w-path-position", type=float, default=1.0)
    rewards.add_argument("--w-path-facing", type=float, default=1.0)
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

    if args.algo == "ppo":
        print(
            "error: --algo ppo is not implemented yet. The direct gradient "
            "variant is; see docs/direct-gradient.md.",
            file=sys.stderr,
        )
        return 1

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

    config = DirectGradientConfig(
        iterations=args.iterations,
        horizon=args.horizon,
        burn_in=args.burn_in,
        batch=args.batch,
        learning_rate=args.learning_rate,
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
        ),
        log_every=args.log_every,
        save_every=args.save_every,
        snapshot_every=args.snapshot_every,
        smoothing=args.smoothing,
    )

    with open(os.path.join(workspace.out, "run_args.json"), "w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)

    trainer = DirectGradientTrainer(
        policy, env, config, checkpoint_dir=workspace.out, architecture=architecture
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
