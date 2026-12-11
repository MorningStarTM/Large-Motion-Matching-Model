"""
Pose losses for Phases 1 and 2 (plan section 6.2), plus the residual term.

Notation: `y_t` true pose, `yhat_t` predicted pose, `R(.)` joint rotations as
matrices, `FK(.)` joint positions in character space, `r_t` root velocity,
`c_t` foot contacts, `dt` the frame time of 1/60 s.

    L_rot     = mean | R(yhat) - R(y) |                             (L1)
    L_pos     = mean | FK(yhat) - FK(y) |
    L_vel     = mean | d FK(yhat) - d FK(y) | / dt, and the same on rotations
    L_rootlin = mean | vhat - v |      root linear velocity, cm/s
    L_rootang = mean | what - w |      root angular velocity, rad/frame
    L_contact = BCE(chat, c)
    L_res     = w_res * | correction | ^ 2

The velocity term is not optional: plain MSE gave jittery motion in LMM, and
the velocity term is what removes it. The position term is measured after
forward kinematics, where the eye sees the error, rather than in rotation
space, where a small error at the hips and a small error at the wrist count the
same.

The target `y` is mocap in Phase 1 and the KNN teacher's output in Phase 2. The
loss code does not care which, which is why it is shared.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from mmm.data import rotations
from mmm.data.fk import forward_kinematics_torch
from mmm.data.skeleton import Skeleton

__all__ = ["LossWeights", "PoseLoss"]


@dataclass
class LossWeights:
    """Per term weights, set so each term has roughly equal magnitude.

    The defaults are a starting point, not a validated set. Use
    `PoseLoss.calibrate` to measure the actual magnitudes on a batch and get
    suggested weights, rather than leaving them to guesswork -- the terms are
    in different units (radians, centimetres, centimetres per second) and so
    differ by orders of magnitude out of the box.
    """

    rotation: float = 1.0
    position: float = 1.0
    velocity: float = 1.0
    root_linear: float = 1.0
    root_angular: float = 1.0
    hips_height: float = 1.0
    contact: float = 0.1
    residual: float = 0.0

    def as_dict(self) -> dict:
        return {
            "rotation": self.rotation,
            "position": self.position,
            "velocity": self.velocity,
            "root_linear": self.root_linear,
            "root_angular": self.root_angular,
            "hips_height": self.hips_height,
            "contact": self.contact,
            "residual": self.residual,
        }


class PoseLoss:
    """The combined pose loss.

    Args:
        skeleton: needed for forward kinematics inside the loss.
        n_joints: joints in the pose. Taken from the skeleton if omitted.
        frame_time: seconds per frame, for the velocity term.
        weights: per term weights.
        position_scale: divides the position and velocity terms, to bring
            centimetres onto roughly the same scale as the rotation term before
            the weights are applied. LaFAN1 is in centimetres, so joint offsets
            are tens to hundreds; without this the position term dominates by
            two orders of magnitude and the weights have to absorb it.
    """

    def __init__(
        self,
        skeleton: Skeleton,
        frame_time: float = 1.0 / 60.0,
        weights: LossWeights | None = None,
        n_joints: int | None = None,
        position_scale: float = 100.0,
    ):
        self.skeleton = skeleton
        self.n_joints = n_joints if n_joints is not None else skeleton.n_joints
        self.frame_time = frame_time
        self.weights = weights or LossWeights()
        self.position_scale = position_scale

    # -- helpers ----------------------------------------------------------

    def _split(self, pose: torch.Tensor):
        """Pose to `(rotation_matrices, hips_height, linear, angular)`.

        Mirrors `mmm.data.database`'s layout, which packs the root velocity as
        three linear components followed by three angular ones. They are
        returned separately because they are scored separately -- see the note
        above `l_root_linear` in `__call__` for why.

        The 6D block is passed through `sixd_to_matrix`, which
        re-orthonormalises, so a raw network output becomes a valid rotation
        before FK sees it.
        """
        base = self.n_joints * 6
        sixd = pose[..., :base].reshape(pose.shape[:-1] + (self.n_joints, 6))
        matrices = rotations.sixd_to_matrix(sixd)
        hips_height = pose[..., base : base + 1]
        linear = pose[..., base + 1 : base + 4]
        angular = pose[..., base + 4 : base + 7]
        return matrices, hips_height, linear, angular

    def _fk(self, matrices: torch.Tensor, hips_height: torch.Tensor) -> torch.Tensor:
        """Joint positions in character space.

        The root is placed at `(0, hips_height, 0)`, which is where a stored
        pose lives: character space with the ground at y = 0. Heights are
        therefore comparable between prediction and target, which is what makes
        the foot position error meaningful.
        """
        batch_shape = matrices.shape[:-3]
        root = torch.zeros(batch_shape + (3,), device=matrices.device, dtype=matrices.dtype)
        root = torch.cat(
            [root[..., :1], hips_height, root[..., 2:3]], dim=-1
        )
        positions, _ = forward_kinematics_torch(self.skeleton, matrices, root)
        return positions

    # -- the loss ---------------------------------------------------------

    def __call__(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        predicted_contacts: torch.Tensor | None = None,
        target_contacts: torch.Tensor | None = None,
        correction: torch.Tensor | None = None,
    ):
        """Compute the total loss and every term.

        Args:
            predicted: `(batch, seq, pose_dim)`.
            target: `(batch, seq, pose_dim)`.
            predicted_contacts: `(batch, seq, n_feet)` logits, optional.
            target_contacts: `(batch, seq, n_feet)` in `{0, 1}`, optional.
            correction: `(batch, seq, pose_dim)` for the residual variant.

        Returns:
            `(total, terms)` where `terms` is a dict of detached floats, so a
            caller can log every term separately. A single scalar hides which
            term the model is actually improving.
        """
        if predicted.shape != target.shape:
            raise ValueError(
                f"predicted {tuple(predicted.shape)} and target {tuple(target.shape)} "
                "must have the same shape"
            )
        if predicted.dim() != 3:
            raise ValueError(f"expected (batch, seq, pose_dim); got {tuple(predicted.shape)}")

        pred_rot, pred_height, pred_linear, pred_angular = self._split(predicted)
        true_rot, true_height, true_linear, true_angular = self._split(target)

        # Rotation: L1 on the matrices, not on the 6D vectors. Two different 6D
        # vectors can denote the same rotation, so comparing them directly
        # penalises a correct prediction.
        l_rot = (pred_rot - true_rot).abs().mean()

        pred_pos = self._fk(pred_rot, pred_height)
        true_pos = self._fk(true_rot, true_height)
        l_pos = (pred_pos - true_pos).abs().mean() / self.position_scale

        # Velocity, on positions and on rotations. Needs at least two frames.
        if predicted.shape[1] > 1:
            pred_dp = (pred_pos[:, 1:] - pred_pos[:, :-1]) / self.frame_time
            true_dp = (true_pos[:, 1:] - true_pos[:, :-1]) / self.frame_time
            l_vel_pos = (pred_dp - true_dp).abs().mean() / self.position_scale

            pred_dr = (pred_rot[:, 1:] - pred_rot[:, :-1]) / self.frame_time
            true_dr = (true_rot[:, 1:] - true_rot[:, :-1]) / self.frame_time
            l_vel_rot = (pred_dr - true_dr).abs().mean()
            l_vel = l_vel_pos + l_vel_rot
        else:
            l_vel = predicted.new_zeros(())

        # Root velocity, as two terms, and hips height as a third.
        #
        # This is the same bug twice over, found twice. First the height was
        # summed into the root term: velocity carries numbers around 27 (cm/s)
        # while the height carries about 0.8 (centimetres over
        # `position_scale`), a ratio of 33 to 1. `calibrate` sized the single
        # weight from the combined magnitude, which velocity dominated, and
        # the height half was scaled down with it. Measured on the first
        # trained run, a 10 cm error in the character's height cost 1.6% of
        # the loss while a 5 cm/s error in its velocity cost 41%.
        #
        # Splitting the height out left the *same* fault inside the root term,
        # one level down. `root` was a mean over six numbers: three linear
        # components averaging 20.7 cm/s on LaFAN1 walking and three angular
        # ones averaging 0.137 rad, a ratio of 151 to 1. The mean was
        # therefore essentially the linear error alone, and `calibrate` sized
        # the shared weight from it. Measured on walk1_subject1, turning was
        # 0.17% of the total loss. Phase 1's GPT-2M run shows what that buys:
        # a root term of 1.5708 -- pi/2 to four decimals, which is the error
        # you get from an angle prediction carrying no information at all --
        # sitting under a calibrated weight of 0.0098. The model never learned
        # to turn, in any phase, because turning was never asked for.
        #
        # Everything downstream followed from that. Phase 3's policy could
        # not steer, so `path_facing` stuck near 1.0 rad (58 degrees) and
        # never moved in 500 iterations; deleting the turn output entirely
        # (beta = 0 in the angular sweep) scored *better* on facing than the
        # policy's own output, and amplifying it was monotonically worse.
        # A statue is a reasonable policy when you cannot aim.
        #
        # The linear part is divided by `position_scale` like every other
        # centimetre quantity in this file; the angular part is in radians and
        # is left alone. That division is half the fix, not cosmetic: it is
        # what brings the two halves to 0.0070 and 0.0061 on the measurement
        # above, so `calibrate` hands them comparable weights (0.65 and 0.75)
        # instead of one small number sized by the other. Turning's share of
        # the total goes from 0.17% to 16.7%, a factor of 96.
        #
        # Note this changes what the root weight means for a third time: there
        # is no longer a single `root` term, so neither the term nor the
        # weight is comparable with any run made before this split.
        l_root_linear = (pred_linear - true_linear).abs().mean() / self.position_scale
        l_root_angular = (pred_angular - true_angular).abs().mean()
        l_height = (pred_height - true_height).abs().mean() / self.position_scale

        w = self.weights
        total = (
            w.rotation * l_rot
            + w.position * l_pos
            + w.velocity * l_vel
            + w.root_linear * l_root_linear
            + w.root_angular * l_root_angular
            + w.hips_height * l_height
        )
        terms = {
            "rotation": float(l_rot.detach()),
            "position": float(l_pos.detach()),
            "velocity": float(l_vel.detach()),
            "root_linear": float(l_root_linear.detach()),
            "root_angular": float(l_root_angular.detach()),
            "hips_height": float(l_height.detach()),
        }

        if predicted_contacts is not None and target_contacts is not None:
            l_contact = F.binary_cross_entropy_with_logits(
                predicted_contacts, target_contacts.to(predicted_contacts.dtype)
            )
            total = total + w.contact * l_contact
            terms["contact"] = float(l_contact.detach())

        if correction is not None and w.residual > 0.0:
            l_res = correction.pow(2).mean()
            total = total + w.residual * l_res
            terms["residual"] = float(l_res.detach())

        if not torch.isfinite(total):
            raise ValueError(f"non-finite loss: terms were {terms}")

        terms["total"] = float(total.detach())
        return total, terms

    #: The terms `calibrate` sizes. `contact` and `residual` are set by hand:
    #: one is a probability and the other is a regulariser, so neither wants
    #: to be scaled to the rotation term.
    CALIBRATED_TERMS = (
        "rotation",
        "position",
        "velocity",
        "root_linear",
        "root_angular",
        "hips_height",
    )

    def calibrate(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        max_weight: float = 100.0,
    ) -> dict:
        """Measure each term's unweighted magnitude and suggest weights.

        Plan section 6.2 asks for weights "set so each term has roughly equal
        magnitude". This measures them on one batch and returns the reciprocals
        normalized to the rotation term, which is a defensible starting point
        rather than a guess.

        Args:
            predicted: `(batch, seq, pose_dim)`, usually the untrained model's
                own output, so the weights reflect the errors it really makes.
            target: `(batch, seq, pose_dim)`.
            max_weight: ceiling on any suggested weight. A term whose measured
                magnitude is near zero would otherwise be handed an unbounded
                weight and go on to dominate the total. `root_angular` is the
                term at risk: it is the smallest of the six by two orders of
                magnitude, and a batch of mostly straight-line walking has
                almost no turning in it at all. The cap trades a term that is
                slightly under-weighted on an unlucky batch for one that
                cannot blow up the objective. Pass `float("inf")` to disable.

        Returns:
            One weight per name in `CALIBRATED_TERMS`.
        """
        if max_weight <= 0.0:
            raise ValueError(f"max_weight must be positive; got {max_weight}")

        saved = self.weights
        self.weights = LossWeights(
            rotation=1.0, position=1.0, velocity=1.0, root_linear=1.0,
            root_angular=1.0, hips_height=1.0, contact=0.0, residual=0.0,
        )
        try:
            with torch.no_grad():
                _, terms = self(predicted, target)
        finally:
            self.weights = saved

        reference = max(terms["rotation"], 1e-12)
        return {
            name: min(reference / max(terms[name], 1e-12), max_weight)
            for name in self.CALIBRATED_TERMS
        }
