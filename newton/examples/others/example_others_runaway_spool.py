# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Runaway Spool
#
# The runaway cable drum: a big flanged wooden spool with five pre-wound
# wraps of heavy cable sits at the top of a loading ramp, its line flaked
# on the dock and tied off to a stout post. A nudge tips it over the edge
# and gravity does the rest: the drum rolls away, unspooling by nothing
# but capsule contact and friction -- and because the flanges roll on a
# bigger radius than the core pays out from, it devours its own slack as
# it accelerates. At the bottom it blasts a crate tower apart at full
# speed, the last wrap rips off the core, and the line snaps taut to the
# post, yanking the runaway to a stop in the debris it made. Grab the
# cable or the drum with the mouse.
#
# Command: python -m newton.examples others_runaway_spool
#
###########################################################################

from __future__ import annotations

import math

import numpy as np
import warp as wp

import newton
import newton.examples


@wp.kernel
def nudge_drum(
    sim_time: wp.array[wp.float32],
    drum_body: int,
    push_start: float,
    push_end: float,
    push_force: float,
    body_f: wp.array[wp.spatial_vector],
):
    """Give the resting drum its starting shove down the ramp."""
    t = sim_time[0]
    if t >= push_start and t < push_end:
        wp.atomic_add(body_f, drum_body, wp.spatial_vector(wp.vec3(push_force, 0.0, 0.0), wp.vec3(0.0)))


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
        self.sim_substeps = 24
        self.sim_iterations = 6
        self.sim_dt = self.frame_dt / self.sim_substeps

        # Ramp: a flat loading dock, then a straight 12-degree slope down to
        # the ground plane. The drum rolls toward +X.
        slope_angle = math.radians(12.0)
        slope_x_end = 8.3  # where the slope surface meets the ground
        dock_h = slope_x_end * math.tan(slope_angle)
        dock_x0 = -3.9

        # Drum: two flange discs and a core cylinder, all wood. The flanges
        # roll; the core pays out less line per meter than the drum covers,
        # so the flaked slack at the top is the budget the run consumes.
        flange_radius = 0.26
        flange_half = 0.02
        core_radius = 0.19  # fat core: payout nearly keeps pace with the roll
        core_half = 0.09
        cable_radius = 0.012
        segment_length = 0.05
        wraps_per_layer = 2.25  # two layers: 4.5 wraps plus the layer change
        wrap_pitch = 0.03  # axial advance per turn, > one cable diameter
        drum_x0 = -0.45
        self.drum_center0 = wp.vec3(drum_x0, 0.0, dock_h + flange_radius)
        # The paying coil's center of mass rides off-axis and steers the
        # drum on the slope; a small initial aim-off cancels the arc.
        aim_yaw = -0.03
        drum_quat0 = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), aim_yaw)

        # Choreography.
        self.push_start = 0.6
        self.push_end = 1.5
        push_force = 110.0

        # Near-limp line: real bend memory would make the freed cable keep
        # its wound curl, silently eating the slack budget along the trail.
        stretch_stiffness = 1.0e6
        bend_stiffness = 5.0e-3
        bend_damping = 1.0e-2

        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.0
        builder.default_shape_cfg.ke = 1.0e5
        builder.default_shape_cfg.kd = 0.0
        builder.default_shape_cfg.mu = 0.8

        cable_cfg = builder.default_shape_cfg.copy()
        cable_cfg.density = 1500.0  # heavy line: ~12 kg over the full length
        cable_cfg.mu = 0.3  # the trail must keep sliding, not lock

        wood_cfg = builder.default_shape_cfg.copy()
        wood_cfg.density = 950.0  # dense hardwood: the drum dominates its coil
        wood_cfg.mu = 0.9  # flanges must roll, not skid

        # Slick core: the coil is carried by its anchor joint, and low core
        # friction lets the freed line peel off instead of re-winding.
        core_cfg = wood_cfg.copy()
        core_cfg.mu = 0.15

        crate_cfg = builder.default_shape_cfg.copy()
        crate_cfg.density = 55.0
        crate_cfg.mu = 0.5

        # --- static rig -------------------------------------------------
        ramp_cfg = builder.default_shape_cfg.copy()
        ramp_cfg.mu = 0.7

        dock_hz = 0.2
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(0.5 * (dock_x0 + 0.05), 0.0, dock_h - dock_hz), wp.quat_identity()),
            hx=0.5 * (0.05 - dock_x0),
            hy=1.3,
            hz=dock_hz,
            cfg=ramp_cfg,
            color=(0.42, 0.40, 0.38),
            label="dock",
        )
        # The slope's top face spans exactly from the dock edge to the foot:
        # any overshoot at either end forms an acute crack against the
        # neighboring surface that pinch-jams the paying cable like a cleat.
        crest = wp.vec3(0.05, 0.0, dock_h - 0.05 * math.tan(slope_angle))
        slope_d = wp.vec3(math.cos(slope_angle), 0.0, -math.sin(slope_angle))
        slope_n = wp.vec3(math.sin(slope_angle), 0.0, math.cos(slope_angle))
        slope_hx = 0.5 * (slope_x_end - float(crest[0])) / math.cos(slope_angle)
        slope_hz = 0.2
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(
                crest + slope_d * slope_hx - slope_n * slope_hz,
                wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), slope_angle),
            ),
            hx=slope_hx,
            hy=1.3,
            hz=slope_hz,
            cfg=ramp_cfg,
            color=(0.45, 0.43, 0.40),
            label="slope",
        )

        # The stout post the cable's outer end is tied to.
        post_pos = wp.vec3(-3.5, 0.75, dock_h + 0.3)
        builder.add_shape_cylinder(
            body=-1,
            xform=wp.transform(post_pos, wp.quat_identity()),
            radius=0.055,
            half_height=0.3,
            cfg=ramp_cfg,
            color=(0.35, 0.25, 0.16),
            label="post",
        )
        self.post_anchor = wp.vec3(float(post_pos[0]) + 0.08, float(post_pos[1]), dock_h + 0.42)

        # --- the drum ---------------------------------------------------
        self.drum_body = builder.add_link(
            xform=wp.transform(self.drum_center0, drum_quat0),
            label="drum",
        )
        axis_rot = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * math.pi)  # cylinder Z -> world Y
        builder.add_shape_cylinder(
            body=self.drum_body,
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), axis_rot),
            radius=core_radius,
            half_height=core_half,
            cfg=core_cfg,
            color=(0.30, 0.21, 0.13),  # dark core so the pale wraps read
            label="drum_core",
        )
        for side in (-1.0, 1.0):
            builder.add_shape_cylinder(
                body=self.drum_body,
                xform=wp.transform(wp.vec3(0.0, side * (core_half + flange_half), 0.0), axis_rot),
                radius=flange_radius,
                half_height=flange_half,
                cfg=wood_cfg,
                color=(0.52, 0.33, 0.17),
                label=f"drum_flange_{int(side)}",
            )

        # --- cable centerline: post -> flaked slack -> wrapped drum ------
        z_lay = dock_h + cable_radius + 0.002
        r_inner = core_radius + cable_radius + 0.002
        r_outer = r_inner + 2.0 * cable_radius + 0.002
        y_wrap = 0.5 * wraps_per_layer * wrap_pitch

        dense = [np.array([*self.post_anchor])]

        def line_to(p, step=0.02):
            a = dense[-1]
            b = np.asarray(p, dtype=np.float64)
            n = max(2, int(np.linalg.norm(b - a) / step))
            for i in range(1, n + 1):
                dense.append(a + (b - a) * (i / n))

        def arc_to(center, r, a0, a1, step=0.02):
            n = max(4, int(abs(a1 - a0) * r / step))
            for i in range(1, n + 1):
                a = a0 + (a1 - a0) * (i / n)
                dense.append(np.array([center[0] + r * math.cos(a), center[1] + r * math.sin(a), z_lay]))

        # Drop from the post, then flaked runs storing the slack. The feed
        # row lies on the roll line: an offset row tugs the drum off course.
        line_to((-3.32, 0.75, z_lay))
        line_to((-2.66, 0.75, z_lay))
        arc_to((-2.66, 0.56), 0.19, 0.5 * math.pi, -0.5 * math.pi)
        line_to((-3.42, 0.37, z_lay))
        arc_to((-3.42, 0.19), 0.18, 0.5 * math.pi, 1.5 * math.pi)

        # Last run eases over to the payout tangent under the drum's core.
        c0 = np.array([*self.drum_center0])

        def to_world(p_local):
            return c0 + np.array([*wp.quat_rotate(drum_quat0, wp.vec3(*p_local))])

        rise_x0 = drum_x0 - 0.7
        line_to((rise_x0, 0.01, z_lay))
        tangent = to_world([0.0, y_wrap, -r_outer])
        n_rise = 36
        for i in range(1, n_rise + 1):
            t = i / n_rise
            ease = 0.5 - 0.5 * math.cos(math.pi * t)
            dense.append(
                np.array(
                    [
                        rise_x0 + (tangent[0] - rise_x0) * t,
                        0.01 + (tangent[1] - 0.01) * ease,
                        z_lay + (tangent[2] - z_lay) * ease,
                    ]
                )
            )

        # The winding: phi from the bottom tangent, wrapped so rolling +X
        # peels cable off at near-zero ground speed. Outer layer first, a
        # half-turn layer change, then the inner layer down on the core.
        phi_layer = wraps_per_layer * 2.0 * math.pi
        phi_end = (2.0 * wraps_per_layer + 0.5) * 2.0 * math.pi
        n_wrap = int(phi_end / 0.02)
        anchor_local = None
        for i in range(1, n_wrap + 1):
            phi = phi_end * i / n_wrap
            if phi < phi_layer:
                r = r_outer
                y = y_wrap - wrap_pitch * phi / (2.0 * math.pi)
            elif phi < phi_layer + math.pi:
                blend = 0.5 - 0.5 * math.cos(phi - phi_layer)
                r = r_outer + (r_inner - r_outer) * blend
                y = -y_wrap
            else:
                r = r_inner
                y = -y_wrap + wrap_pitch * (phi - phi_layer - math.pi) / (2.0 * math.pi)
            anchor_local = [r * math.sin(phi), y, -r * math.cos(phi)]
            dense.append(to_world(anchor_local))

        # Resample the dense centerline to uniform rod segments.
        seg = np.array(dense)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))])
        num_segments = int(arc[-1] / segment_length)
        pts = []
        for i in range(num_segments + 1):
            s = arc[-1] * i / num_segments
            pts.append(wp.vec3(*(np.interp(s, arc, seg[:, k]) for k in range(3))))
        self.cable_length = float(arc[-1])

        quats = newton.utils.create_parallel_transport_cable_quaternions(pts)
        rod_bodies, rod_joints = builder.add_rod(
            positions=pts,
            quaternions=quats,
            radius=cable_radius,
            cfg=cable_cfg,
            stretch_stiffness=stretch_stiffness,
            bend_stiffness=bend_stiffness,
            bend_damping=bend_damping,
            wrap_in_articulation=False,
            color=(0.86, 0.77, 0.55),  # pale hemp against the dark core
            label="drum_cable",
            body_frame_origin="com",
        )
        self.rod_bodies = [int(b) for b in rod_bodies]

        first_half = 0.5 * float(wp.length(pts[1] - pts[0]))
        last_half = 0.5 * float(wp.length(pts[-1] - pts[-2]))

        # Outer end tied to the post.
        post_joint = builder.add_joint_ball(
            parent=-1,
            child=self.rod_bodies[0],
            parent_xform=wp.transform(wp.vec3(*self.post_anchor), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, -first_half), wp.quat_identity()),
            label="post_anchor",
        )
        # Inner end tied to the core surface: the wraps rotate with the drum.
        core_joint = builder.add_joint_ball(
            parent=self.rod_bodies[-1],
            child=self.drum_body,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, last_half), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(*anchor_local), wp.quat_identity()),
            label="core_anchor",
        )
        builder.add_articulation(sorted([post_joint, *rod_joints, core_joint]), label="spool_articulation")

        # --- the condemned crate tower on the lower slope ----------------
        # Placed before the ramp foot so the drum blasts it at full speed
        # and still has momentum left for the taut-line arrest behind it.
        crate_half = 0.15
        self.crate_x0 = 6.65
        q_slope = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), slope_angle)
        crate_colors = [(0.74, 0.34, 0.23), (0.30, 0.54, 0.58), (0.78, 0.62, 0.28)]
        self.crate_bodies = []
        crate_q0 = []
        for level in range(4):
            for col in range(2):
                foot = wp.vec3(
                    self.crate_x0 + crate_half * math.cos(slope_angle),
                    (col - 0.5) * 2.0 * crate_half,
                    0.0,
                )
                surf = wp.vec3(float(foot[0]), float(foot[1]), (slope_x_end - float(foot[0])) * math.tan(slope_angle))
                pos = surf + slope_n * (crate_half * (2.0 * level + 1.0))
                body = builder.add_body(xform=wp.transform(pos, q_slope), label=f"crate_{level}_{col}")
                builder.add_shape_box(
                    body=body,
                    hx=crate_half,
                    hy=crate_half,
                    hz=crate_half,
                    cfg=crate_cfg,
                    color=crate_colors[(level + col) % len(crate_colors)],
                )
                self.crate_bodies.append(body)
                crate_q0.append([*pos])
        self.crate_q0 = np.array(crate_q0)
        self.crate_zone = (self.crate_x0, self.crate_x0 + 2.0 * crate_half)

        ground_cfg = builder.default_shape_cfg.copy()
        ground_cfg.mu = 0.7
        builder.add_ground_plane(cfg=ground_cfg)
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
        self.push_force = push_force

        # Story tracking for the tests.
        self.peak_vx = 0.0
        self.max_drum_x = float(self.drum_center0[0])
        self.arrested = False

        self.viewer.set_model(self.model)
        # Torque-free picking: off-center grabs would spin the light cable
        # segments; the drum is heavy but linear-only keeps it honest too.
        self.viewer.set_picking_linear_only_bodies([*self.rod_bodies, self.drum_body])
        # Capstan-style pick response: full stiffness near the cursor, a
        # tug-scale force plateau far from it (see _update_pick_response).
        self.pick_stiffness_full = 25.0
        self.pick_damping_full = 1.2
        self.pick_plateau_radius = 0.16
        self._pick_stiffness_applied = self.pick_stiffness_full
        self._pick_damping_applied = self.pick_damping_full
        self._pick_lag_prev = None
        picking = getattr(self.viewer, "picking", None)
        if picking is not None:
            pick_state = picking.pick_state.numpy()
            pick_state[0]["pick_stiffness"] = self.pick_stiffness_full
            pick_state[0]["pick_damping"] = self.pick_damping_full
            pick_state[0]["pick_max_acceleration"] = 2.0
            picking.pick_state.assign(pick_state)

        self.viewer.set_camera(pos=wp.vec3(7.0, -8.2, 2.7), pitch=-12.6, yaw=109.4)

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
                nudge_drum,
                dim=1,
                inputs=[
                    self.sim_time_wp,
                    self.drum_body,
                    self.push_start,
                    self.push_end,
                    self.push_force,
                    self.state_0.body_f,
                ],
                device=self.model.device,
            )

            self.viewer.apply_forces(self.state_0)
            self.model.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

            wp.launch(advance_time, dim=1, inputs=[self.sim_time_wp, self.sim_dt], device=self.model.device)

    def _update_pick_response(self):
        """Reshape the mouse-pick spring every frame (capstan recipe).

        Beyond ``pick_plateau_radius`` of cursor lag the stiffness scales by
        1/lag so the pull force plateaus at tug scale instead of saturating
        the kernel's force clamp (which would silence damping and buzz).
        While the cursor leads clearly downward and the grab is closing,
        both gains fade out so the piece free-falls instead of crawling.
        """
        picking = getattr(self.viewer, "picking", None)
        if picking is None:
            return
        pick_state = picking.pick_state.numpy()
        stiffness = self.pick_stiffness_full
        damping = self.pick_damping_full
        if picking.is_picking():
            offset = pick_state[0]["picking_target_world"] - pick_state[0]["picked_point_world"]
            lag = float(np.linalg.norm(offset))
            if lag > self.pick_plateau_radius:
                stiffness *= self.pick_plateau_radius / lag
            closing = 0.0 if self._pick_lag_prev is None else (self._pick_lag_prev - lag) / self.frame_dt
            self._pick_lag_prev = lag
            target_below = lag > 1.0e-6 and offset[2] < -0.35 * lag
            if target_below and closing > 0.3:
                fade = max(0.05, 1.0 - (closing - 0.3))
                stiffness *= fade
                damping *= fade
        else:
            self._pick_lag_prev = None
        if (
            abs(stiffness - self._pick_stiffness_applied) >= 0.02 * self.pick_stiffness_full
            or abs(damping - self._pick_damping_applied) >= 0.02 * self.pick_damping_full
        ):
            pick_state[0]["pick_stiffness"] = stiffness
            pick_state[0]["pick_damping"] = damping
            picking.pick_state.assign(pick_state)
            self._pick_stiffness_applied = stiffness
            self._pick_damping_applied = damping

    def step(self):
        self._update_pick_response()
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

        pos = body_q[:, 0:3]
        assert pos[:, 2].min() > -0.08, "Something fell through the ground"
        assert pos[:, 0].max() < 20.0 and np.abs(pos[:, 1]).max() < 8.0, "Bodies scattered out of the lot"

        # The drum must stay tied to its line (allow dynamic stretch).
        drum = pos[self.drum_body]
        reach = float(np.linalg.norm(drum - np.array([*self.post_anchor])))
        assert reach < self.cable_length * 1.15, f"Cable broke: drum {reach:.2f} m from the post"
        return body_q

    def test_post_step(self):
        body_q = self._check_state()
        body_qd = self.state_0.body_qd.numpy()

        drum_x = float(body_q[self.drum_body, 0])
        drum_vx = float(body_qd[self.drum_body, 0])
        self.max_drum_x = max(self.max_drum_x, drum_x)

        if self.sim_time > self.push_end:
            self.peak_vx = max(self.peak_vx, drum_vx)

        # The taut arrest: past the crates, at speed, then yanked back.
        if drum_x > self.crate_zone[0] and self.peak_vx > 2.0:
            if drum_vx < 0.3 * self.peak_vx or drum_vx < -0.05:
                self.arrested = True

    def test_final(self):
        body_q = self._check_state()

        if self.sim_time < 6.0:
            return

        # Beat 1+2: the drum ran the whole ramp and plowed past the crates
        # (it recoils back through the zone when the line snaps taut).
        drum = body_q[self.drum_body, 0:3]
        assert self.max_drum_x > self.crate_zone[1], (
            f"The drum never descended past the crate zone (max x={self.max_drum_x:.2f})"
        )
        assert self.peak_vx > 2.5, f"The drum never got up to speed (peak vx {self.peak_vx:.2f} m/s)"

        # Beat 2: the crates were smashed and scattered.
        crate_pos = body_q[self.crate_bodies, 0:3]
        displacement = np.linalg.norm(crate_pos - self.crate_q0, axis=1)
        num_scattered = int((displacement > 0.3).sum())
        assert num_scattered >= len(self.crate_bodies) // 2, (
            f"The crate stack survived (only {num_scattered} crates moved)"
        )

        # Beat 3: the cable ran out and snapped taut -- the drum's forward
        # velocity collapsed and it ended within cable reach of the post.
        assert self.arrested, "The line never snapped taut (no arrest detected)"
        reach = float(np.linalg.norm(drum - np.array([*self.post_anchor])))
        assert reach < self.cable_length * 1.1, f"The drum outran its cable ({reach:.2f} m from the post)"


if __name__ == "__main__":
    viewer, args = newton.examples.init()
    newton.examples.run(Example(viewer, args), args)
