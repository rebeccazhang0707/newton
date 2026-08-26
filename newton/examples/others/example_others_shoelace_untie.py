# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Shoelace Untie
#
# Start from the authored bow knot and untie it using only two open-loop
# force profiles. One finger pulls the first tail until its bight leaves the
# wrap; after that force is fully released, another finger pulls the second
# tail to separate the remaining half knot. Every lace segment remains
# dynamic throughout the sequence.
#
# Command: python -m newton.examples others_shoelace_untie --viewer rtx
#
###########################################################################

from __future__ import annotations

import numpy as np

import newton
import newton.examples
from newton.examples.others import example_others_shoelace as shoelace

FPS = shoelace.FPS

# Each pair is (force start, full-force pull end) [s]. The first force is fully
# released before the second pull starts.
PULL_WINDOWS = ((1.0, 2.0), (1.0, 2.0))
TAIL_GRAB_REGIONS = (shoelace.TAIL_GRAB_FIRST, shoelace.TAIL_GRAB_SECOND)
PULL_FORCE = 0.1  # [N] per finger
PULL_RAMP_UP = 0.5  # [s]
PULL_HOLD = 0.2  # [s]
PULL_RELAX = 0.6  # [s]
FINAL_SETTLE = 1.4  # [s]
DEMO_DURATION = PULL_WINDOWS[-1][1] + PULL_HOLD + PULL_RELAX + FINAL_SETTLE
BIGHT_APEX_SEGMENT = 55


class Example(shoelace.Example):
    """Untie an authored shoelace knot using open-loop tail forces."""

    def __init__(self, viewer, args):
        super().__init__(viewer, args)
        self.guided_duration = DEMO_DURATION

    def _build_tighten_moves(self) -> list[dict]:
        """Omit the parent example's tightening phase."""
        return []

    def _build_untie_moves(self) -> list[dict]:
        """Apply two sequential outward loads to the lace tails."""
        mids = 0.5 * (self.centerline[:-1] + self.centerline[1:])
        knot = 0.5 * (mids[self.first_pin] + mids[self.last_pin])
        moves = []
        for (lo, hi), (start, pull_end) in zip(TAIL_GRAB_REGIONS, PULL_WINDOWS, strict=True):
            segments = list(range(lo, min(hi, len(mids))))
            side = 1.0 if mids[segments].mean(axis=0)[0] >= knot[0] else -1.0
            outward = np.array((side, -0.35, 0.15))
            outward /= np.linalg.norm(outward)
            moves.append(
                {
                    "segments": segments,
                    "t0": start,
                    "t1": pull_end + PULL_HOLD + PULL_RELAX,
                    "direction": outward,
                    "force": PULL_FORCE,
                    "ramp_up": PULL_RAMP_UP,
                    "ramp_down": PULL_RELAX,
                }
            )
        return moves

    def test_post_step(self) -> None:
        """Track dynamic safety metrics after each step."""
        body_q = self.state_0.body_q.numpy()
        if not np.isfinite(body_q).all():
            raise AssertionError(f"non-finite body transform at t={self.sim_time:.3f}")

        lace_q = body_q[self.cable_bodies]
        curve_velocity = self.state_0.body_qd.numpy()[self.cable_bodies, :3]
        speed = np.linalg.norm(curve_velocity, axis=1)
        self.max_free_speed = max(self.max_free_speed, float(speed[self._free_telemetry_mask].max()))

        pulled_inv_mass = self.model.body_inv_mass.numpy()[self._pulled_bodies]
        self.min_pulled_inv_mass_ratio = min(
            self.min_pulled_inv_mass_ratio, float((pulled_inv_mass / self._initial_pulled_inv_mass).min())
        )

        if self._previous_curve_velocity is not None:
            acceleration = np.linalg.norm((curve_velocity - self._previous_curve_velocity) / self.frame_dt, axis=1)
            for pickup, (start, _pull_end) in enumerate(PULL_WINDOWS):
                if start <= self.sim_time <= start + shoelace.PICKUP_TELEMETRY_DURATION:
                    mask = self._pickup_telemetry_masks[pickup]
                    masked_indices = np.flatnonzero(mask)
                    speed_index = int(masked_indices[np.argmax(speed[mask])])
                    peak_speed = float(speed[speed_index])
                    if peak_speed > self.pickup_remote_peak_speed[pickup]:
                        self.pickup_remote_peak_speed[pickup] = peak_speed
                        self.pickup_remote_peak_segment[pickup] = speed_index
                        self.pickup_remote_peak_time[pickup] = self.sim_time
                    self.pickup_remote_peak_accel[pickup] = max(
                        self.pickup_remote_peak_accel[pickup], float(acceleration[mask].max())
                    )
        self._previous_curve_velocity = curve_velocity.copy()

        axes = shoelace._segment_axes(lace_q[:, 3:7])
        left = lace_q[:-1, :3] + axes[:-1] * self._seg_half[:-1, None]
        right = lace_q[1:, :3] - axes[1:] * self._seg_half[1:, None]
        self.max_joint_gap = max(self.max_joint_gap, float(np.linalg.norm(left - right, axis=1).max()))

        first_release = PULL_WINDOWS[0][1] + PULL_HOLD + PULL_RELAX
        if self.sim_time >= first_release:
            near_floor = lace_q[:, 2] < self.cable_radius + 0.002
            free_near_floor = near_floor & self._free_telemetry_mask
            if free_near_floor.any():
                vertical_speed = self.state_0.body_qd.numpy()[self.cable_bodies, 2]
                self.max_floor_impact_speed = max(
                    self.max_floor_impact_speed, float(np.maximum(-vertical_speed[free_near_floor], 0.0).max())
                )
                self.max_floor_rebound_speed = max(
                    self.max_floor_rebound_speed, float(np.maximum(vertical_speed[free_near_floor], 0.0).max())
                )

    def test_final(self) -> None:
        """Verify the force-driven sequence remains stable and unties the lace."""
        peak_pull_forces = self.peak_pull_forces_wp.numpy()
        scheduled_forces = np.asarray([move["force"] for move in self.moves], dtype=np.float32)
        if not np.allclose(peak_pull_forces, scheduled_forces, rtol=1.0e-3, atol=1.0e-5):
            raise AssertionError(
                f"hand did not apply the scheduled forces: expected={scheduled_forces.tolist()} N, "
                f"actual={peak_pull_forces.tolist()} N"
            )
        if self.min_pulled_inv_mass_ratio < 0.999:
            raise AssertionError(
                f"pulled segment became kinematic: inverse-mass ratio={self.min_pulled_inv_mass_ratio:.3f}"
            )

        positions = self.state_0.body_q.numpy()[self.cable_bodies, :3]
        if float(positions[:, 2].min()) < -2.0 * self.cable_radius:
            raise AssertionError(f"lace fell through the floor: min z={positions[:, 2].min():.4f}")
        spread = float(np.linalg.norm(positions - positions.mean(axis=0), axis=1).max())
        if spread > 0.6:
            raise AssertionError(f"lace flung away from the shoe: spread={spread:.3f} m")
        if self.max_free_speed > 3.0:
            raise AssertionError(f"lace popped during the sequence: peak free speed={self.max_free_speed:.2f} m/s")
        if self.max_joint_gap > 0.0015:
            raise AssertionError(f"lace joint opened by {self.max_joint_gap * 1000:.2f} mm")
        if self.max_floor_rebound_speed > 0.8:
            raise AssertionError(f"lace rebounded from the floor at {self.max_floor_rebound_speed:.2f} m/s")
        if float(self.pickup_remote_peak_speed.max()) > shoelace.PICKUP_REMOTE_SPEED_LIMIT:
            raise AssertionError(
                "tail pickup popped the remote curve: "
                f"peak speeds={self.pickup_remote_peak_speed.round(3).tolist()} m/s at "
                f"segments={self.pickup_remote_peak_segment.tolist()}"
            )
        if float(self.pickup_remote_peak_accel.max()) > shoelace.PICKUP_REMOTE_ACCEL_LIMIT:
            raise AssertionError(
                "tail pickup shocked the remote curve: "
                f"peak accelerations={self.pickup_remote_peak_accel.round(1).tolist()} m/s^2"
            )

        knot = 0.5 * (positions[self.first_pin] + positions[self.last_pin])
        reach = float(np.linalg.norm(positions[BIGHT_APEX_SEGMENT] - knot))
        if reach < 0.052:
            raise AssertionError(
                f"second bight never left the wrap: apex {reach * 1000:.0f} mm from knot; "
                f"peak forces={peak_pull_forces.round(3).tolist()} N"
            )
        free_positions = np.r_[positions[: self.first_pin], positions[self.last_pin + 1 :]]
        near = int((np.linalg.norm(free_positions - knot, axis=1) < 0.025).sum())
        if near > 65:
            raise AssertionError(f"knot still tied: {near} free segments within 25 mm of the throat")
        in_mouth = (
            (np.abs(free_positions[:, 0]) < 0.03)
            & (free_positions[:, 1] > 0.0)
            & (free_positions[:, 1] < 0.12)
            & (free_positions[:, 2] < 0.08)
        )
        if in_mouth.any():
            raise AssertionError(f"{int(in_mouth.sum())} lace segments slumped into the shoe mouth")

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument("--contact-buffer", type=int, default=256, help="Per-body VBD rigid-contact capacity.")
        parser.set_defaults(num_frames=540)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
