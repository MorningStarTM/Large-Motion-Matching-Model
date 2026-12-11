"""
Is the policy moving its limbs, or has it bought smoothness by freezing them?

Phase 3's `P_jerk` term rewards low acceleration, and the cheapest way to have
low acceleration is to not move. A policy that locks its arms scores a
beautiful `jerk` and a plausible `slide`, and nothing in the reward log
distinguishes that from genuinely smooth motion -- which is why the plan
insists on visual inspection twice. This is the numeric half of that check, so
the decision does not rest entirely on the eye.

What it measures
----------------
Per joint, the mean frame-to-frame displacement in *character space*, which is
the space the root has already been divided out of. So this is articulation --
how much each limb moves relative to the body -- and not how far the character
travelled.

The reference is the **database's own motion** -- consecutive frames within a
clip, which is real captured movement. The ratio is the number to read.

    ratio ~ 1.0   the joint moves about as much as real motion does
    ratio < 0.5   the joint is noticeably stiffer than real motion
    ratio < 0.2   the joint is frozen; `jerk` was bought, not earned
    ratio > 2.0   the joint is jittering, the opposite failure

Why not compare against the KNN teacher
---------------------------------------
Because the teacher's per-frame answers are not a trajectory. `reference_pose`
returns the nearest database row to the current query, and consecutive queries
can land in unrelated clips, so the difference between two successive teacher
poses is mostly the size of the jump between them. Measured on the Phase 2
checkpoint, that denominator made every one of the 24 joints read as "frozen"
at a suspiciously uniform ratio of 0.15 -- which is what a systematic scale
error looks like, and what a real freeze does not. The teacher is the right
reference for `P_teach`, which compares single poses, and the wrong one for
anything that differences across time.

Usage:
    python scripts/eval_joint_range.py --dataset data/bvh/bvh --checkpoint runs/phase3_dg/iter_002500.safetensors --frames 600 --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from mmm.data.database import MotionDatabase, pose_to_root_velocity
from mmm.data.prepare import LOCOMOTION_PATTERN, ensure_database
from mmm.envs.joystick import JoystickConfig
from mmm.envs.kinematic_env import KinematicEnv
from mmm.models.runtime import load_policy_from_manifest
from mmm.workspace import Workspace


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True, help="BVH source directory")
    parser.add_argument("--pattern", default=LOCOMOTION_PATTERN)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--trim-calibration", action="store_true")
    parser.add_argument("--full-skeleton", action="store_true")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default="")
    parser.add_argument(
        "--frames", type=int, default=600,
        help="scored frames per episode. 600 is ten seconds at 60fps, which "
        "covers several gait cycles and a few turns.",
    )
    parser.add_argument("--burn-in", type=int, default=30)
    parser.add_argument(
        "--episodes", type=int, default=4,
        help="episodes averaged. Each gets its own random seed pose and "
        "joystick, so one episode's numbers reflect that episode's difficulty "
        "as much as the policy.",
    )
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--run-name", default="joint_range")
    parser.add_argument("--work-dir", default="")
    parser.add_argument("--database-dir", default="")
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--out", default="", help="optional JSON report path")
    return parser.parse_args(argv)


def mean_displacement(positions: torch.Tensor) -> torch.Tensor:
    """Mean frame-to-frame displacement per joint.

    Args:
        positions: `(B, T, J, 3)` character space joint positions.

    Returns:
        `(J,)` averaged over episodes and frames. Frame 0 has no predecessor
        and is excluded rather than counted as zero movement, which would
        otherwise pull every number down by 1/T.
    """
    steps = positions[:, 1:] - positions[:, :-1]
    return torch.linalg.vector_norm(steps, dim=-1).mean(dim=(0, 1))


def database_displacement(env, database) -> torch.Tensor:
    """The same quantity on the real captured motion, `(J,)`.

    Only steps between two rows of the *same* clip are counted. A step across
    a clip boundary is a cut, not movement, and with 18 clips it would be a
    small number of enormous values -- exactly the kind of contamination that
    quietly inflates a denominator.
    """
    import numpy as np

    positions = env._positions_numpy(database.animation.poses)
    steps = np.linalg.norm(positions[1:] - positions[:-1], axis=-1)
    clip_ids = database.matching.clip_ids
    same_clip = clip_ids[1:] == clip_ids[:-1]
    return torch.as_tensor(steps[same_clip].mean(axis=0), dtype=torch.float32)


def main(argv=None) -> int:
    args = parse_args(argv)

    workspace = Workspace.resolve(
        out=args.out and os.path.dirname(args.out) or None,
        database=args.database_dir or None,
        cache=args.cache_dir or None,
        root=args.work_dir or None,
        run_name=args.run_name,
    )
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

    policy, _architecture, _metadata = load_policy_from_manifest(
        args.checkpoint, manifest=args.manifest or None, device=args.device
    )
    policy.eval()
    print(f"policy: {policy.n_parameters():,} parameters (from {args.checkpoint})")

    env = KinematicEnv(
        database, device=args.device, k=args.k, joystick_config=JoystickConfig()
    )

    with torch.no_grad():
        episode = env.rollout(
            policy,
            horizon=args.frames,
            batch=args.episodes,
            burn_in=args.burn_in,
            seed=args.seed,
            keep_graph=False,
        )

    student = mean_displacement(episode.joint_positions.float()).cpu()
    reference = database_displacement(env, database)
    # A joint the real motion barely moves carries no information about
    # freezing, and dividing by its displacement would manufacture a dramatic
    # ratio out of numerical noise.
    ratio = student / reference.clamp_min(1e-4)

    alive = float(episode.alive.to(torch.float32).mean())
    print(f"\nalive fraction: {alive:.3f}  ({args.episodes} episodes x {args.frames} frames)")

    # Travel speed, and the speed regime the teacher is retrieving.
    #
    # The `real` column below is the mean over the *whole* database, which
    # holds walks, runs and sprints. A policy that simply moves slowly
    # therefore scores a low ratio without being frozen at all, and the two
    # failures need telling apart before the table is read: a frozen policy
    # articulates less than the clips the teacher matches it to, while a slow
    # one articulates less than the database average but about as much as the
    # slow clips it is being matched against.
    frames = episode.origin.shape[1]
    travel = torch.linalg.vector_norm(
        episode.origin[:, 1:] - episode.origin[:, :-1], dim=-1
    )
    speed = float(travel.mean()) / env.frame_time
    matched = float(
        torch.linalg.vector_norm(episode.teacher_velocity.float()[:, 1:], dim=-1).mean()
    )
    database_speed = float(
        np.linalg.norm(
            pose_to_root_velocity(database.animation.poses, database.skeleton.n_joints)[0],
            axis=-1,
        ).mean()
    )
    print(f"root speed: {speed:.1f} cm/s  (database {database_speed:.1f} cm/s, "
          f"ratio {speed / max(database_speed, 1e-6):.3f})")
    print(f"teacher is matching clips that articulate {matched:.3f} cm/frame")
    # What the joystick asked for. A policy travelling slower than its own
    # desired path is not obeying a slow instruction, it is falling behind --
    # and at a short training horizon `P_path_position` barely charges it for
    # that, because position error needs frames to accumulate.
    wanted = np.linalg.norm(
        np.diff(episode.desired_origin.cpu().numpy(), axis=1), axis=-1
    ).mean() / env.frame_time
    print(f"desired speed: {wanted:.1f} cm/s  ->  the policy realises "
          f"{speed / max(wanted, 1e-6):.2f} of what was asked")
    if alive < 0.9:
        print(
            "  warning: episodes diverged, so the frames below include states "
            "the policy had already lost control of."
        )

    print(f"\n{'joint':<18s} {'policy':>9s} {'real':>9s} {'ratio':>7s}")
    print("-" * 47)
    rows = []
    for index, name in enumerate(database.skeleton.names):
        s, t, r = float(student[index]), float(reference[index]), float(ratio[index])
        flag = ""
        if t < 1e-3:
            flag = "  (still in the data, ignore)"
        elif r < 0.2:
            flag = "  FROZEN"
        elif r < 0.5:
            flag = "  stiff"
        elif r > 2.0:
            flag = "  jittering"
        print(f"{name:<18s} {s:9.4f} {t:9.4f} {r:7.3f}{flag}")
        rows.append({"joint": name, "policy": s, "real": t, "ratio": r})

    informative = [row for row in rows if row["real"] >= 1e-3]
    frozen = [row["joint"] for row in informative if row["ratio"] < 0.2]
    stiff = [row["joint"] for row in informative if 0.2 <= row["ratio"] < 0.5]
    overall = (
        sum(row["policy"] for row in informative)
        / max(sum(row["real"] for row in informative), 1e-6)
    )

    print(f"\noverall articulation vs real motion: {overall:.3f}")
    print(f"frozen joints ({len(frozen)}): {', '.join(frozen) or 'none'}")
    print(f"stiff joints  ({len(stiff)}): {', '.join(stiff) or 'none'}")
    # The verdict is deliberately a sentence rather than an exit code: this is
    # a diagnostic to read beside the rendered rollout, not a gate.
    if frozen:
        print(
            "\nThe low jerk is at least partly bought by not moving. Treat the "
            "reward as unreliable and relax the jerk weight, or raise the "
            "teach weight, before reading anything else into it."
        )
    elif overall < 0.7:
        print(
            "\nNo joint is outright frozen, but the whole body moves less than "
            "the teacher's. That is the same failure, spread thin."
        )
    else:
        print("\nArticulation is comparable to real motion; the jerk term is earned.")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "checkpoint": args.checkpoint,
                    "frames": args.frames,
                    "episodes": args.episodes,
                    "alive_fraction": alive,
                    "overall_ratio": overall,
                    "frozen": frozen,
                    "stiff": stiff,
                    "joints": rows,
                },
                handle,
                indent=2,
            )
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
