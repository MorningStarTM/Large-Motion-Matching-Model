"""
The reward weight calibration pass, `docs/direct-gradient.md` section 11.

The Phase 3 terms are in different units and different magnitudes -- world
space centimetres per second, centimetres per frame squared, centimetres,
radians -- so leaving every weight at 1.0 does not mean "unbiased". It means
whichever term happens to be numerically largest owns the gradient, regardless
of how much it matters. On this database `slide` is forty times `path_facing`,
so `path_facing` is not being traded off against anything; it is being ignored.

This measures each term on three reference trajectories and reports weights
that put them on a comparable footing:

- **real motion**: a contiguous window of the database, scored as though a
  policy had produced it, with its root integrated from its own stored
  velocities. This is the floor -- what the terms read for motion that is by
  definition correct. Nothing should be asked to score better than this.
- **statue**: the first frame of that window held for its whole length, with
  the same root motion. This is the degenerate solution Phase 3 converged on
  once already, and every term's reading here is what freezing *buys*.
- **the checkpoint**: a real free-running rollout, at the *same horizon and
  burn-in training uses*. That match matters more than it looks. `P_path` is
  the only term that accumulates: the desired path advances on its own, so the
  root's error against it grows with the window, and it read 229 over 240
  frames against 6 over the 8 that training actually scores. Calibrating it at
  the wrong horizon would have shrunk its weight by a factor of forty and
  removed path following from the objective entirely.

The suggested weight is `priority / magnitude`, where the magnitude is the
larger of the real-motion and checkpoint readings. So a term contributes about
`priority` to the total at the scale it actually occurs at, and the priorities
-- not the units -- decide what the policy optimises.

Usage:
    python scripts/calibrate_reward.py --dataset data/bvh/bvh --checkpoint runs/phase3_dg/iter_002500.safetensors
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from mmm.data.contacts import detect_contacts
from mmm.data.database import MotionDatabase, pose_to_root_velocity
from mmm.data.prepare import LOCOMOTION_PATTERN, ensure_database
from mmm.data.spaces import integrate_root
from mmm.envs.joystick import JoystickConfig
from mmm.envs.kinematic_env import KinematicEnv
from mmm.models.runtime import load_policy_from_manifest
from mmm.training.reward import RewardWeights, reward
from mmm.workspace import Workspace

TERMS = ("slide", "jerk", "path_position", "path_facing", "teach", "move")

# What each term should be worth once its units are divided out. These are the
# only judgement calls in this script, and they are deliberately few.
#
# `teach` is heaviest because it is the leash, and the leash is what keeps an
# improving policy inside motion that still looks right. `jerk` is lightest
# because it is the term that pays for freezing: it was 0.017 on the statue,
# and giving it real weight is how the statue got chosen.
# How much of the total reward each term should account for, at the scale it
# actually occurs at. These are the research decision the calibration exists to
# express; the weights that come out are arithmetic. Override with --priority.
#
# `jerk` is held well below the rest because it is the term that paid for a
# statue once: the cheapest way to have low acceleration is to not move.
PRIORITY = {
    "slide": 1.0,
    "jerk": 0.25,
    "path_position": 1.0,
    "path_facing": 1.0,
    "teach": 2.0,
    "move": 1.0,
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--pattern", default=LOCOMOTION_PATTERN)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--trim-calibration", action="store_true")
    parser.add_argument("--full-skeleton", action="store_true")
    parser.add_argument("--checkpoint", default="", help="optional, but strongly advised")
    parser.add_argument("--manifest", default="")
    # `jerk` varies by two orders of magnitude between rollouts -- the Phase 3
    # training log ranges 0.007 to 2.68 across iterations of 64 episodes. An
    # eight episode sample of it read 0.020 against a true value of ~2.3, which
    # gave it seventeen times the weight it should have had and cost a 500
    # iteration run. These defaults are set by that term's variance, not by
    # what is quick.
    parser.add_argument(
        "--priority", action="append", default=[], metavar="TERM=VALUE",
        help="override a term's priority, e.g. --priority path_position=3 "
             "--priority slide=0.5. Repeatable.",
    )
    parser.add_argument("--windows", type=int, default=16, help="real-motion windows")
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--episodes", type=int, default=128, help="checkpoint rollouts")
    parser.add_argument(
        "--rollout-horizon", type=int, default=8,
        help="must match the --horizon you will train with: P_path accumulates "
        "over the window, so its magnitude is horizon dependent.",
    )
    parser.add_argument("--rollout-burn-in", type=int, default=8)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--run-name", default="calibrate")
    parser.add_argument("--work-dir", default="")
    parser.add_argument("--database-dir", default="")
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--out", default="")
    return parser.parse_args(argv)


def real_root(poses: np.ndarray, n_joints: int, frame_time: float):
    """Integrate a window's own stored root velocities into origin and forward.

    Needed because `P_slide` is a world space quantity: without the root, a
    planted foot sweeps backwards at the character's own speed and real motion
    scores worse than a statue. See `mmm.eval.foot_sliding`.
    """
    linear, angular = pose_to_root_velocity(poses, n_joints)
    frames = len(poses)
    origin = np.zeros((frames, 3), np.float32)
    forward = np.zeros((frames, 2), np.float32)
    point = np.zeros(3, np.float32)
    facing = np.array([0.0, 1.0], np.float32)
    for frame in range(frames):
        origin[frame], forward[frame] = point, facing
        point, facing = integrate_root(
            point, facing, linear[frame], angular[frame], frame_time
        )
    return origin, forward


def score_real_window(env, database, start: int, frames: int) -> dict:
    """Every term, for a window of the database scored against itself.

    `teach` and `move` are zero by construction here -- the trajectory *is* the
    reference -- which is the point: it shows what the other four terms read
    for motion that cannot be improved on.
    """
    poses = database.animation.poses[start : start + frames]
    positions = torch.from_numpy(env._positions_numpy(poses))[None].to(env.device)
    velocity = torch.zeros_like(positions)
    velocity[:, 1:] = positions[:, 1:] - positions[:, :-1]
    contacts = torch.from_numpy(
        detect_contacts(
            positions[0].cpu().numpy(), database.skeleton, frame_time=database.frame_time
        ).astype(np.float32)
    )[None].to(env.device)

    origin, forward = real_root(poses, database.skeleton.n_joints, database.frame_time)
    origin_t = torch.from_numpy(origin)[None].to(env.device)
    forward_t = torch.from_numpy(forward)[None].to(env.device)

    shared = dict(
        teacher_positions=positions,
        teacher_velocity=velocity,
        contacts=contacts,
        origin=origin_t,
        forward=forward_t,
        desired_origin=origin_t,
        desired_forward=forward_t,
        skeleton=database.skeleton,
        weights=RewardWeights(),
        frame_time=database.frame_time,
    )
    _r, real = reward(joint_positions=positions, **shared)
    # The same root, carrying a single held pose: the degenerate solution.
    held = positions[:, :1].expand(-1, positions.shape[1], -1, -1).contiguous()
    _r, statue = reward(joint_positions=held, **shared)
    return (
        {name: float(real[name].mean()) for name in TERMS},
        {name: float(statue[name].mean()) for name in TERMS},
    )


class FrozenEcho:
    """The policy, replaced by a statue of its own pose.

    This is the trajectory the question is actually about. The `statue`
    reference built from the database is a *real* frame held still, and on one
    term that makes it misleading: a real frame's nearest neighbour is itself,
    so `P_teach` reads 12.8 for it against 34.2 for the policy's own frozen
    pose, which is off the data manifold and retrieves a worse match. Read from
    the database statue, `P_teach` looks like it rewards freezing. Read from
    here, it charges for it -- which is the truth, and the opposite conclusion.

    Echoing `previous` back is an exact freeze: the env feeds each step's
    output in as the next step's input, so returning the input unchanged holds
    the pose for the whole horizon while everything else -- the root
    integration, the desired path advancing, the teacher's stateless lookup --
    goes on exactly as it does for the real policy.
    """

    def __init__(self, inner):
        self.inner = inner

    def initial_state(self, batch, device=None, dtype=None):
        return self.inner.initial_state(batch, device=device, dtype=dtype)

    def step(self, joystick, previous, state):
        return previous, None, state


def main(argv=None) -> int:
    args = parse_args(argv)
    priority = dict(PRIORITY)
    for item in args.priority:
        name, _, value = item.partition("=")
        if name not in priority:
            raise SystemExit(
                f"unknown term {name!r}; expected one of {', '.join(PRIORITY)}"
            )
        priority[name] = float(value)
    if priority != PRIORITY:
        changed = ", ".join(
            f"{k} {PRIORITY[k]:g}->{priority[k]:g}"
            for k in PRIORITY if priority[k] != PRIORITY[k]
        )
        print(f"priority overrides: {changed}")
    workspace = Workspace.resolve(
        out=None,
        database=args.database_dir or None,
        cache=args.cache_dir or None,
        root=args.work_dir or None,
        run_name=args.run_name,
    )
    database = MotionDatabase.load(
        ensure_database(
            source=args.dataset,
            out_dir=workspace.database,
            cache_dir=workspace.cache,
            pattern=args.pattern,
            max_frames=args.max_frames,
            full_skeleton=args.full_skeleton,
            trim_calibration=args.trim_calibration,
        )
    )
    print(database)
    env = KinematicEnv(
        database, device=args.device, k=args.k, joystick_config=JoystickConfig()
    )

    rng = np.random.RandomState(args.seed)
    real_runs, statue_runs = [], []
    for _ in range(args.windows):
        clip = database.clips[rng.randint(len(database.clips))]
        span = clip.length - args.frames - 1
        if span <= 0:
            continue
        start = clip.start + int(rng.randint(span))
        real, statue = score_real_window(env, database, start, args.frames)
        real_runs.append(real)
        statue_runs.append(statue)

    def average(runs):
        return {name: float(np.mean([r[name] for r in runs])) for name in TERMS}

    real = average(real_runs)
    statue = average(statue_runs)

    checkpoint = None
    frozen = None
    if args.checkpoint:
        policy, _arch, _meta = load_policy_from_manifest(
            args.checkpoint, manifest=args.manifest or None, device=args.device
        )
        policy.eval()
        with torch.no_grad():
            episode = env.rollout(
                policy,
                horizon=args.rollout_horizon,
                batch=args.episodes,
                burn_in=args.rollout_burn_in,
                seed=args.seed,
                keep_graph=False,
            )
            _r, terms = reward(
                weights=RewardWeights(),
                frame_time=env.frame_time,
                **episode.reward_inputs(env.skeleton),
            )
        checkpoint = {name: float(terms[name].mean()) for name in TERMS}

        # The same rollout with the policy replaced by a statue of its own
        # pose: same seed, same horizon, same burn-in, so the two differ only
        # in whether the body moves.
        with torch.no_grad():
            episode = env.rollout(
                FrozenEcho(policy),
                horizon=args.rollout_horizon,
                batch=args.episodes,
                burn_in=args.rollout_burn_in,
                seed=args.seed,
                keep_graph=False,
            )
            _r, terms = reward(
                weights=RewardWeights(),
                frame_time=env.frame_time,
                **episode.reward_inputs(env.skeleton),
            )
        frozen = {name: float(terms[name].mean()) for name in TERMS}

    header = f"{'term':<15s}{'real':>10s}{'statue':>10s}"
    if checkpoint:
        header += f"{'checkpoint':>12s}"
    header += f"{'weight':>10s}{'contributes':>13s}"
    print("\n" + header)
    print("-" * len(header))

    weights = {}
    for name in TERMS:
        magnitude = max(real[name], checkpoint[name] if checkpoint else 0.0, 1e-6)
        weights[name] = priority[name] / magnitude
        line = f"{name:<15s}{real[name]:10.3f}{statue[name]:10.3f}"
        if checkpoint:
            line += f"{checkpoint[name]:12.3f}"
        line += f"{weights[name]:10.4f}{priority[name]:13.2f}"
        print(line)

    # The question the whole exercise exists to answer -- and it has to be
    # asked of the policy, not of the database. The previous version of this
    # verdict compared the database statue against real motion, two
    # trajectories neither of which the policy produces. It reported "freezing
    # LOSES, as it must" on a set of weights under which freezing beat the
    # real policy by 1.8, and a 500 iteration run duly froze: articulation fell
    # from 0.282 of real motion to 0.105, with 22 of 24 joints below the frozen
    # threshold. What matters is the gradient's choice at the policy's own
    # operating point, so that is what is measured.
    if frozen is None:
        print("\nno --checkpoint given: the freeze verdict needs a policy to "
              "freeze, so it is skipped. Weights above are scale only.")
    else:
        header = f"\n{'term':<15s}{'policy':>10s}{'frozen':>10s}{'weighted':>10s}"
        print(header)
        print("-" * (len(header) - 1))
        margin = 0.0
        for name in TERMS:
            delta = weights[name] * (frozen[name] - checkpoint[name])
            margin += delta
            print(f"{name:<15s}{checkpoint[name]:10.3f}{frozen[name]:10.3f}"
                  f"{delta:+10.3f}")
        print("-" * (len(header) - 1))
        print(f"{'margin':<15s}{'':10s}{'':10s}{margin:+10.3f}")
        # A positive margin means the frozen rollout is penalised more than the
        # policy is, so standing still is the worse of the two.
        if margin <= 0:
            print("\nverdict: FREEZING WINS by "
                  f"{-margin:.3f} -- do not train on these weights")
        else:
            against = sum(
                1 for name in TERMS
                if weights[name] * (frozen[name] - checkpoint[name]) > 0
            )
            print(f"\nverdict: freezing loses by {margin:.3f}, on {against} of "
                  f"{len(TERMS)} terms")
            if against <= 2:
                print("         thin: the margin rests on one or two terms, so "
                      "a sampling error in any of them flips it")

    flags = " ".join(
        f"--w-{name.replace('_', '-')} {weights[name]:.4g}" for name in TERMS
    )
    print(f"\n{flags}\n")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(
                {"real": real, "statue": statue, "checkpoint": checkpoint,
                 "priority": PRIORITY, "weights": weights, "flags": flags},
                handle, indent=2,
            )
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
