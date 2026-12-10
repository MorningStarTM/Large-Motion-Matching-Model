"""
The kinematic world used for Phase 3.

No physics: no contact solver, no collision, no friction. A pose is applied
directly and the root is integrated from the root velocity the pose carries.
That is what makes the whole chain from the model's output to the reward
differentiable, and so what makes the direct gradient variant possible at all
(`docs/direct-gradient.md` section 3).

Why the loop lives here rather than in `mmm.training.rollout`
--------------------------------------------------------------
The joystick vector the model reads is the desired future path expressed in
*character space*, so it depends on where the character is facing, which
depends on the rollout so far. It therefore cannot be precomputed for the
horizon the way a database window's can. Each frame runs:

    joystick from the current facing -> policy.step -> integrate the root
    -> advance the desired path -> ask the teacher -> next frame

`mmm.training.rollout` covers the precomputable case and is used here only for
the burn-in.

Two worlds at once
------------------
The root is tracked twice, deliberately:

- in **torch**, integrated from the model's own predicted root velocity, which
  is what `P_path` is differentiated through;
- in **NumPy**, detached, because `TrajectoryPredictor` and the KNN index are
  NumPy and stateful.

The NumPy mirror carries no gradient, which is correct rather than a
compromise: the joystick is an *input* to the policy and the teacher's answer
is a constant target, so neither should propagate one.

The teacher is queried every frame, which is the cadence
`scripts/dagger_round.py` already uses, and its reference pose supplies two
things at once: the `P_teach` target, and the foot contacts for `P_slide`. The
contacts must come from the teacher rather than from the student's own
geometry, or the student can drive the sliding penalty to zero by floating a
couple of centimetres off the ground; see `mmm.eval.foot_sliding`.

Not implemented here
--------------------
Retrieval during the rollout -- the fixed interval or the learned gate of
`mmm/models/regrounding.py` -- is absent, because the Phase 2 policy does not
read retrieved candidates: its input is the joystick plus its own previous
pose. When retrieval returns as a cross-attention encoder it attaches here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from mmm.data.contacts import ContactThresholds, detect_contacts
from mmm.data.database import (
    MotionDatabase,
    pose_to_hips_height,
    pose_to_root_velocity,
    pose_to_rotations,
)
from mmm.data.fk import forward_kinematics, forward_kinematics_torch
from mmm.envs.joystick import JoystickConfig, SyntheticJoystick
from mmm.teacher.controller import KnnController
from mmm.teacher.search import KnnIndex
from mmm.teacher.trajectory import TrajectoryPredictor

__all__ = ["Episode", "KinematicEnv", "integrate_root_torch"]


def integrate_root_torch(origin, forward, linear_velocity, angular_velocity, frame_time):
    """Differentiable `mmm.data.spaces.integrate_root`.

    The NumPy original is the authority on the convention; this must match it
    exactly or the root the reward is scored against would drift away from the
    root the runtime actually produces. Kept as a separate function rather than
    a torch branch inside the original so that the NumPy path, which the whole
    data pipeline depends on, is not disturbed.

    Args:
        origin: `(..., 3)` current floor origin.
        forward: `(..., 2)` current unit forward in XZ.
        linear_velocity: `(..., 3)` character space, units per second.
        angular_velocity: `(..., 3)` rotation vector per second; only the
            component about the world up axis turns the frame.
        frame_time: seconds per frame.

    Returns:
        The new `(origin, forward)`.
    """
    fx, fz = forward[..., 0], forward[..., 1]

    # _rotate_out_of_frame on the planar part of the velocity.
    vx = linear_velocity[..., 0] * frame_time
    vz = linear_velocity[..., 2] * frame_time
    step_x = vx * fz + vz * fx
    step_z = -vx * fx + vz * fz

    new_origin = torch.stack(
        [origin[..., 0] + step_x, torch.zeros_like(step_x), origin[..., 2] + step_z],
        dim=-1,
    )

    angle = angular_velocity[..., 1] * frame_time
    cos_a, sin_a = torch.cos(angle), torch.sin(angle)
    new_forward = torch.stack([fx * cos_a + fz * sin_a, -fx * sin_a + fz * cos_a], dim=-1)
    norm = torch.linalg.vector_norm(new_forward, dim=-1, keepdim=True).clamp_min(1e-8)
    return new_origin, new_forward / norm


@dataclass
class Episode:
    """One batch of rollouts, in exactly the form `mmm.training.reward` wants.

    The student tensors carry gradient; the teacher tensors and the desired
    path do not, and must not -- see the module docstring.

    Attributes:
        joint_positions: `(B, T, J, 3)` student, character space, ground at
            y = 0.
        origin: `(B, T, 3)` student root, integrated from its own prediction.
        forward: `(B, T, 2)` student facing.
        teacher_positions: `(B, T, J, 3)` the KNN teacher's answer at each
            state the student actually reached. Detached.
        contacts: `(B, T, 2)` detected on the teacher's reference pose.
        teacher_velocity: `(B, T, J, 3)` the real motion's displacement into
            each answer frame -- the answer frame minus its own predecessor in
            the database. Detached. This is the target for `P_move`, and it is
            taken from inside the matched clip rather than from the difference
            between consecutive answers, because consecutive answers are not a
            trajectory: `reference_pose` holds no playback state, so a policy
            that stops moving gets the same answer every frame. See
            `mmm.training.reward`.
        desired_origin: `(B, T, 3)` where the joystick asked the character to
            be, advanced by the spring damper independently of what the student
            did, so that drift is visible rather than reset each frame.
        desired_forward: `(B, T, 2)` the facing the joystick asked for.
        alive: `(B, T)` False from the frame an episode diverged onward. The
            trainer masks the reward with this so a blown-up rollout
            contributes nothing instead of poisoning the batch.
        poses: `(B, T, pose_dim)` raw student output, kept for `P_limit` once
            it exists and for rendering.
    """

    joint_positions: torch.Tensor
    origin: torch.Tensor
    forward: torch.Tensor
    teacher_positions: torch.Tensor
    teacher_velocity: torch.Tensor
    contacts: torch.Tensor
    desired_origin: torch.Tensor
    desired_forward: torch.Tensor
    alive: torch.Tensor
    poses: torch.Tensor

    def reward_inputs(self, skeleton) -> dict:
        """Keyword arguments for `mmm.training.reward.reward`."""
        return {
            "joint_positions": self.joint_positions,
            "origin": self.origin,
            "forward": self.forward,
            "teacher_positions": self.teacher_positions,
            "teacher_velocity": self.teacher_velocity,
            "contacts": self.contacts,
            "desired_origin": self.desired_origin,
            "desired_forward": self.desired_forward,
            "skeleton": skeleton,
        }


class KinematicEnv:
    """Runs batched Phase 3 episodes with the KNN teacher in the loop.

    The policy is stepped as a batch, which is what keeps the GPU busy, but the
    joystick, the desired path and the teacher are per episode and NumPy, so
    those are looped. The KNN search dominates either way, which is why the
    cadence rather than the batching is the thing to profile first.

    Args:
        database: the motion database, which supplies seed poses, the skeleton
            and the rows the teacher searches.
        device: where the policy runs.
        k: teacher search breadth.
        root_source: how the student's root advances. "animation" integrates
            the model's own predicted velocity and is the honest test of
            whether it learned to steer, which is what Phase 3 is polishing.
        thresholds: contact detection thresholds, data dependent.
        elevated_contacts: label a foot planted at any height rather than only
            near the ground. Must match the setting Phase 2 trained with, or
            `P_slide` penalises a different set of frames than the policy was
            taught to treat as planted.
        divergence_height: hips height outside this range, in the data's units,
            ends the episode. LaFAN1 resolved is centimetres.
    """

    def __init__(
        self,
        database: MotionDatabase,
        device: str = "cpu",
        k: int = 16,
        root_source: str = "animation",
        joystick_config: JoystickConfig | None = None,
        thresholds: ContactThresholds | None = None,
        elevated_contacts: bool = False,
        divergence_height: tuple[float, float] = (40.0, 140.0),
    ):
        self.database = database
        self.skeleton = database.skeleton
        self.n_joints = database.skeleton.n_joints
        self.frame_time = database.frame_time
        self.device = device
        self.root_source = root_source
        self.joystick_config = joystick_config or JoystickConfig()
        self.thresholds = thresholds or ContactThresholds()
        self.divergence_height = divergence_height

        if elevated_contacts:
            from mmm.data.contacts_elevated import detect_contacts_any_height

            self._detect = detect_contacts_any_height
        else:
            self._detect = detect_contacts

        self.index = KnnIndex(database)
        # search_interval is effectively infinite for the same reason
        # scripts/dagger_round.py sets it so: this controller is never stepped,
        # `reference_pose` is called directly every frame, and nothing should
        # trigger playback of its own.
        self.teacher = KnnController(
            database, index=self.index, search_interval=10_000_000, k=k
        )

    # -- episode ----------------------------------------------------------

    def rollout(
        self,
        policy,
        horizon: int,
        batch: int = 1,
        burn_in: int = 16,
        seed: int = 0,
        keep_graph: bool = True,
    ) -> Episode:
        """Run `batch` episodes for `horizon` scored frames.

        The burn-in runs first, under `no_grad`, purely to warm the backbone's
        hidden state: a random seed frame supplies a pose but leaves the state
        zeroed, and with the graph live those cold-start frames would be
        backpropagated as though they were policy error.

        It is *not* teacher forced. The burn-in is the same free-running loop
        as the scored window, so the policy feeds on its own output from the
        first frame. That is deliberate -- the scored frames must begin from a
        state the policy actually reaches, not from one the database handed it
        -- but it means a policy that collapses autoregressively has already
        collapsed before scoring starts, and the reward will then be measured
        on a frozen pose without saying so. `scripts/eval_joint_range.py`
        exists to detect exactly that.

        Returns:
            An `Episode` covering the `horizon` scored frames only; the burn-in
            is not included in it.
        """
        rng = np.random.RandomState(seed)
        pose_dim = self.database.pose_dim

        joysticks, trajectories = [], []
        seed_poses = np.zeros((batch, pose_dim), np.float32)
        origins = np.zeros((batch, 3), np.float32)
        forwards = np.tile(np.array([0.0, 1.0], np.float32), (batch, 1))

        for b in range(batch):
            seed_poses[b] = self._random_seed_pose(rng)
            joystick = SyntheticJoystick(
                frame_time=self.frame_time,
                config=self.joystick_config,
                seed=int(rng.randint(0, 2**31 - 1)),
            )
            trajectory = TrajectoryPredictor(frame_time=self.frame_time)
            trajectory.reset(forwards[b])
            joysticks.append(joystick)
            trajectories.append(trajectory)

        previous = torch.from_numpy(seed_poses).to(self.device)
        state = policy.initial_state(batch, device=self.device, dtype=previous.dtype)

        origin_t = torch.from_numpy(origins).to(self.device)
        forward_t = torch.from_numpy(forwards).to(self.device)
        desired_origin = origins.copy()
        desired_forward = forwards.copy()

        if burn_in > 0:
            with torch.no_grad():
                previous, state, origin_t, forward_t, desired_origin, desired_forward = (
                    self._advance(
                        policy, previous, state, origin_t, forward_t,
                        desired_origin, desired_forward,
                        joysticks, trajectories, burn_in,
                        keep_graph=False, collect=None,
                    )
                )

        collected: dict = {key: [] for key in (
            "poses", "origin", "forward", "teacher", "matched",
            "desired_origin", "desired_forward", "alive",
        )}
        self._advance(
            policy, previous, state, origin_t, forward_t,
            desired_origin, desired_forward,
            joysticks, trajectories, horizon,
            keep_graph=keep_graph, collect=collected,
        )

        poses = torch.stack(collected["poses"], dim=1)
        joint_positions = self._positions_torch(poses)
        teacher_poses = np.stack(collected["teacher"], axis=1)
        teacher_numpy = self._positions_numpy(teacher_poses)
        teacher_positions = torch.from_numpy(teacher_numpy).to(self.device)
        # The matched frame's own predecessor, so the difference is real motion
        # from inside one clip.
        matched_poses = np.stack(collected["matched"], axis=1)
        teacher_velocity = torch.from_numpy(
            teacher_numpy - self._positions_numpy(matched_poses)
        ).to(self.device)

        return Episode(
            joint_positions=joint_positions,
            origin=torch.stack(collected["origin"], dim=1),
            forward=torch.stack(collected["forward"], dim=1),
            teacher_positions=teacher_positions,
            teacher_velocity=teacher_velocity,
            contacts=torch.from_numpy(self._teacher_contacts(teacher_poses)).to(self.device),
            desired_origin=torch.from_numpy(
                np.stack(collected["desired_origin"], axis=1)
            ).to(self.device),
            desired_forward=torch.from_numpy(
                np.stack(collected["desired_forward"], axis=1)
            ).to(self.device),
            alive=torch.from_numpy(np.stack(collected["alive"], axis=1)).to(self.device),
            poses=poses,
        )

    # -- internals --------------------------------------------------------

    def _advance(
        self, policy, previous, state, origin_t, forward_t,
        desired_origin, desired_forward, joysticks, trajectories, steps,
        keep_graph, collect,
    ):
        """Step `steps` frames, optionally recording them into `collect`."""
        batch = previous.shape[0]
        alive = np.ones(batch, bool)

        for _ in range(steps):
            forward_np = forward_t.detach().cpu().numpy()

            joystick_vectors = np.zeros(
                (batch, 2 * 2 * len(trajectories[0].horizons)), np.float32
            )
            desired = []
            for b in range(batch):
                stick, facing_stick = joysticks[b].step()
                trajectories[b].update(stick, facing_stick)
                positions, directions = trajectories[b].predict(forward_np[b])
                joystick_vectors[b] = np.concatenate(
                    [np.asarray(positions, np.float32).reshape(-1),
                     np.asarray(directions, np.float32).reshape(-1)]
                )
                desired.append((positions, directions))

            joystick = torch.from_numpy(joystick_vectors).to(self.device)
            pose, _contacts, state = policy.step(joystick, previous, state)

            linear, angular = pose_to_root_velocity(pose, self.n_joints)
            if self.root_source == "animation":
                origin_t, forward_t = integrate_root_torch(
                    origin_t, forward_t, linear, angular, self.frame_time
                )
            else:
                raise NotImplementedError(
                    f"root_source {self.root_source!r}: Phase 3 scores the "
                    "model's own steering, so only 'animation' is meaningful "
                    "here. The other modes exist for the runtime viewer."
                )

            pose_np = pose.detach().cpu().numpy().astype(np.float32)
            teacher_poses = np.zeros_like(pose_np)
            matched_poses = np.zeros_like(pose_np)
            for b in range(batch):
                positions, directions = desired[b]
                teacher_poses[b], search = self.teacher.reference_pose(
                    pose_np[b], positions, directions
                )
                # `reference_pose` answers with the frame *after* the best
                # match, so the best match is that answer's predecessor in the
                # database and the two differ by one frame of real motion.
                matched_poses[b] = self.database.animation.poses[int(search.best)]
                new_origin, new_forward = trajectories[b].step_root(
                    desired_origin[b], desired_forward[b]
                )
                desired_origin[b], desired_forward[b] = new_origin, new_forward

            alive = alive & self._is_alive(pose_np)

            if collect is not None:
                collect["poses"].append(pose)
                collect["origin"].append(origin_t)
                collect["forward"].append(forward_t)
                collect["teacher"].append(teacher_poses.copy())
                collect["matched"].append(matched_poses.copy())
                collect["desired_origin"].append(desired_origin.copy())
                collect["desired_forward"].append(desired_forward.copy())
                collect["alive"].append(alive.copy())

            previous = pose if keep_graph else pose.detach()

        return previous, state, origin_t, forward_t, desired_origin, desired_forward

    def _is_alive(self, pose_np: np.ndarray) -> np.ndarray:
        """False where an episode has diverged and should stop being scored.

        A rollout that has blown up produces enormous or non-finite numbers,
        and its gradient would dominate the batch while describing nothing but
        the explosion. Catching it costs one comparison per frame.
        """
        finite = np.isfinite(pose_np).all(axis=-1)
        height = pose_to_hips_height(pose_np, self.n_joints)
        low, high = self.divergence_height
        return finite & (height > low) & (height < high)

    def _teacher_contacts(self, teacher_poses: np.ndarray) -> np.ndarray:
        """Foot contacts detected on the teacher's reference poses.

        Args:
            teacher_poses: `(B, T, pose_dim)`, the whole episode.

        Returns:
            `(B, T, 2)` float, left foot then right foot.

        Detected over the entire episode at once rather than frame by frame.
        Detection is not a per frame function: the speed test needs a
        predecessor, the hysteresis needs the previous label, and the elevated
        detector's second test asks whether a foot has been still for a
        sustained stretch. Called one frame at a time all three degrade --
        silently, and to something that still returns plausible looking
        booleans, which is the dangerous kind of wrong.
        """
        batch = teacher_poses.shape[0]
        positions = self._positions_numpy(teacher_poses)
        contacts = np.zeros(teacher_poses.shape[:2] + (2,), np.float32)
        for b in range(batch):
            contacts[b] = self._detect(
                positions[b], self.skeleton,
                frame_time=self.frame_time, thresholds=self.thresholds,
            ).astype(np.float32)
        return contacts

    def _positions_torch(self, poses: torch.Tensor) -> torch.Tensor:
        """Character space joint positions from a batch of pose sequences."""
        from mmm.data import rotations

        sixd = poses[..., : self.n_joints * 6]
        sixd = sixd.reshape(poses.shape[:-1] + (self.n_joints, 6))
        local = rotations.sixd_to_matrix(sixd)
        height = poses[..., self.n_joints * 6]
        root = torch.stack(
            [torch.zeros_like(height), height, torch.zeros_like(height)], dim=-1
        )
        positions, _ = forward_kinematics_torch(self.skeleton, local, root)
        return positions

    def _positions_numpy(self, poses: np.ndarray) -> np.ndarray:
        local = pose_to_rotations(poses, self.n_joints)
        height = pose_to_hips_height(poses, self.n_joints)
        root = np.stack([np.zeros_like(height), height, np.zeros_like(height)], axis=-1)
        positions, _ = forward_kinematics(self.skeleton, local, root)
        return positions

    def _random_seed_pose(self, rng: np.random.RandomState) -> np.ndarray:
        """A real, valid pose to start an episode from.

        Drawn from the database rather than generated, so the episode begins in
        a state the teacher can actually answer about.
        """
        valid = np.flatnonzero(self.database.matching.valid)
        row = int(valid[rng.randint(len(valid))]) if len(valid) else 0
        return self.database.animation.poses[row].copy()
