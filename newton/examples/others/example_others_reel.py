# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Reel
#
# A fishing reel winding in its catch: a cord is anchored to a flanged
# spool that spins up and drags the line around itself, wrap over wrap,
# reeling the lure across the floor and hoisting it into the air. Then the
# spool reverses and pays the line back out, spilling the cord onto the
# ground. Winding is nothing but the anchor carrying the cord around the
# drum plus capsule contact and friction stacking the wraps between the
# flanges. Grab the line with the mouse while it runs.
#
# Command: python -m newton.examples others_reel
#
###########################################################################

from __future__ import annotations

import math

import numpy as np
import warp as wp

import newton
import newton.examples


@wp.kernel
def drive_spool(
    sim_time: wp.array[wp.float32],
    spool_body: int,
    spool_pos: wp.vec3,
    wind_end: float,
    hold_end: float,
    unwind_end: float,
    wind_rate: float,
    unwind_rate: float,
    body_q0: wp.array[wp.transform],
    body_q1: wp.array[wp.transform],
):
    """Spin the kinematic spool: wind, hold, then reverse and pay out."""
    t = sim_time[0]
    t_wind = wp.min(t, wind_end)
    angle = wind_rate * t_wind
    t_unwind = wp.clamp(t - hold_end, 0.0, unwind_end - hold_end)
    angle = angle - unwind_rate * t_unwind

    q = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle)
    xform = wp.transform(spool_pos, q)
    body_q0[spool_body] = xform
    body_q1[spool_body] = xform


@wp.kernel
def advance_time(sim_time: wp.array[wp.float32], dt: float):
    """Advance a device-side time accumulator for graph-captured simulation."""
    sim_time[0] = sim_time[0] + dt


class Example:
    def __init__(self, viewer, args=None):
        self.viewer = viewer
        self.args = args

        # Simulation cadence.
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = 15
        self.sim_iterations = 5
        self.sim_dt = self.frame_dt / self.sim_substeps

        # Spool geometry.
        spool_radius = 0.12
        spool_half_width = 0.06
        flange_radius = 0.22
        self.spool_pos = wp.vec3(0.0, 0.0, 1.25)
        cord_radius = 0.009
        segment_length = 0.045

        # Choreography: wind in, hold the catch, pay back out.
        self.wind_end = 5.5
        self.hold_end = 6.0
        self.unwind_end = 9.0
        self.wind_rate = 6.0  # rad/s
        self.unwind_rate = 8.0  # rad/s

        stretch_stiffness = 5.0e5
        bend_stiffness = 1.0e-2
        bend_damping = 2.0e-2

        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.0
        builder.default_shape_cfg.ke = 1.0e5
        builder.default_shape_cfg.kd = 0.0
        builder.default_shape_cfg.mu = 1.3

        cable_cfg = builder.default_shape_cfg.copy()
        cable_cfg.density = 1400.0

        # Kinematic spool: drum plus two flanges that keep the wraps on.
        self.spool_body = builder.add_link(
            xform=wp.transform(self.spool_pos, wp.quat_identity()),
            is_kinematic=True,
            label="spool",
        )
        drum_rot = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * math.pi)
        builder.add_shape_cylinder(
            body=self.spool_body,
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), drum_rot),
            radius=spool_radius,
            half_height=spool_half_width,
            color=(0.22, 0.23, 0.28),  # dark so the wound cord reads
            label="spool_drum",
        )
        for side in (-1.0, 1.0):
            builder.add_shape_cylinder(
                body=self.spool_body,
                xform=wp.transform(wp.vec3(0.0, side * (spool_half_width + 0.01), 0.0), drum_rot),
                radius=flange_radius,
                half_height=0.01,
                label=f"spool_flange_{int(side)}",
            )

        # The cord: anchored to the drum surface, dropping to the floor and
        # running out to the lure.
        anchor_local = wp.vec3(spool_radius + cord_radius, 0.0, 0.0)
        anchor_world = self.spool_pos + anchor_local
        floor_z = cord_radius + 0.002
        drop = wp.vec3(float(anchor_world[0]) + 0.02, 0.0, floor_z)
        run_end = wp.vec3(2.3, 0.0, floor_z)

        pts = [anchor_world]
        drop_len = float(wp.length(drop - anchor_world))
        n_drop = max(2, int(round(drop_len / segment_length)))
        for i in range(1, n_drop + 1):
            pts.append(anchor_world + (drop - anchor_world) * (i / n_drop))
        run_len = float(wp.length(run_end - drop))
        n_run = max(2, int(round(run_len / segment_length)))
        for i in range(1, n_run + 1):
            pts.append(drop + (run_end - drop) * (i / n_run))

        quats = newton.utils.create_parallel_transport_cable_quaternions(pts)
        rod_bodies, rod_joints = builder.add_rod(
            positions=pts,
            quaternions=quats,
            radius=cord_radius,
            cfg=cable_cfg,
            stretch_stiffness=stretch_stiffness,
            bend_stiffness=bend_stiffness,
            bend_damping=bend_damping,
            wrap_in_articulation=False,
            label="reel_cord",
            body_frame_origin="com",
        )
        self.rod_bodies = [int(b) for b in rod_bodies]
        first_seg_half = 0.5 * float(wp.length(pts[1] - pts[0]))
        last_seg_half = 0.5 * float(wp.length(pts[-1] - pts[-2]))

        # Anchor the cord's first segment to the spool surface: the spinning
        # spool carries it around, and the wraps do the rest.
        anchor_joint = builder.add_joint_ball(
            parent=self.spool_body,
            child=self.rod_bodies[0],
            parent_xform=wp.transform(anchor_local, wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, -first_seg_half), wp.quat_identity()),
            label="cord_anchor",
        )

        # The catch: a dense little lure on the free end.
        lure_radius = 0.035
        lure_cfg = builder.default_shape_cfg.copy()
        lure_cfg.density = 3000.0
        lure_pos = run_end + wp.vec3(lure_radius, 0.0, 0.0)
        self.lure_body = builder.add_link(
            xform=wp.transform(lure_pos, wp.quat_identity()),
            label="lure",
        )
        builder.add_shape_sphere(body=self.lure_body, radius=lure_radius, cfg=lure_cfg, label="lure_shape")
        lure_joint = builder.add_joint_ball(
            parent=self.rod_bodies[-1],
            child=self.lure_body,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, last_seg_half), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(-lure_radius, 0.0, 0.0), wp.quat_identity()),
            label="lure_attach",
        )
        builder.add_articulation(sorted([*rod_joints, anchor_joint, lure_joint]), label="reel_articulation")

        builder.add_ground_plane()
        builder.color()

        sim_device = wp.get_device(args.device) if args and args.device else None
        self.model = builder.finalize(device=sim_device)

        # Size persistent contact history before CUDA graph capture.
        pipeline = newton.CollisionPipeline(self.model, contact_matching="latest")
        self.contacts = self.model.contacts(collision_pipeline=pipeline)

        self.solver = newton.solvers.SolverVBD(
            self.model,
            iterations=self.sim_iterations,
            rigid_body_contact_buffer_size=512,
            rigid_contact_history=True,
        )

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        self.sim_time_wp = wp.zeros(1, dtype=wp.float32, device=self.model.device)
        self.reeled_in = False

        self.viewer.set_model(self.model)
        self.viewer.set_picking_linear_only_bodies(self.rod_bodies)

        picking = getattr(self.viewer, "picking", None)
        if picking is not None:
            pick_state = picking.pick_state.numpy()
            pick_state[0]["pick_stiffness"] = 50.0
            pick_state[0]["pick_damping"] = 1.0
            picking.pick_state.assign(pick_state)

        self.viewer.set_camera(
            pos=wp.vec3(2.6, -0.9, 1.4),
            pitch=-10.0,
            yaw=161.0,
        )

        self.capture()

    def capture(self):
        if self.solver.device.is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()

            wp.launch(
                drive_spool,
                dim=1,
                inputs=[
                    self.sim_time_wp,
                    self.spool_body,
                    self.spool_pos,
                    self.wind_end,
                    self.hold_end,
                    self.unwind_end,
                    self.wind_rate,
                    self.unwind_rate,
                    self.state_0.body_q,
                    self.state_1.body_q,
                ],
                device=self.model.device,
            )

            self.viewer.apply_forces(self.state_0)
            self.model.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

            wp.launch(advance_time, dim=1, inputs=[self.sim_time_wp, self.sim_dt], device=self.model.device)

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    def _check_state(self):
        if self.state_0.body_q is None or self.state_0.body_qd is None:
            raise RuntimeError("Body state is not available.")

        body_q = self.state_0.body_q.numpy()
        body_qd = self.state_0.body_qd.numpy()

        assert np.isfinite(body_q).all(), "Non-finite positions"
        assert np.isfinite(body_qd).all(), "Non-finite velocities"
        assert (np.abs(body_qd[:, 0:3]) < 5.0e2).all(), "Linear velocities exploded"

        pos = body_q[self.rod_bodies, 0:3]
        assert pos[:, 2].min() > -0.06, "Cord fell through the floor"
        assert np.abs(pos).max() < 6.0, "Cord flew away"
        return body_q

    def test_post_step(self):
        body_q = self._check_state()

        # Record that the lure was actually reeled in and hoisted at some
        # point of the wind (it swings like a tetherball, so sample widely).
        if 2.0 < self.sim_time < self.hold_end + 1.5:
            lure = body_q[self.lure_body, 0:3]
            dist = float(np.linalg.norm(lure - np.array([*self.spool_pos])))
            if dist < 0.7 and lure[2] > 0.5:
                self.reeled_in = True

    def test_final(self):
        body_q = self._check_state()
        lure = body_q[self.lure_body, 0:3]

        if self.sim_time >= self.wind_end:
            # THE reel-in: the lure was dragged across the floor and hoisted
            # up near the spool by the wound cord.
            assert self.reeled_in, f"The lure was never reeled in (final lure z {lure[2]:.2f})"

        if self.sim_time >= self.unwind_end + 1.0:
            # And the pay-out dropped it back down.
            assert lure[2] < 0.6, f"The lure never came back down (z {lure[2]:.2f})"


if __name__ == "__main__":
    viewer, args = newton.examples.init()
    newton.examples.run(Example(viewer, args), args)
