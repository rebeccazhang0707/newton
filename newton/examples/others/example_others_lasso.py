# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Lasso
#
# A trick-roping catch, end to end: a kinematic cowboy wrist spins a
# pre-formed lariat loop flat around itself -- centripetal tension and the
# lariat's stiff curved rest shape hold the loop open. The rope's short
# end curls into a honda -- an eye of the rope itself, closed by a ball
# joint splice -- and the running line passes through it under real
# contact, so the loop is a real running noose the sim itself enforces.
# Down the lot a keg drum stands on end
# like a roping post. The wrist slings the spun-up loop: it sails
# down-range, drops over the standing keg, and rings it. A jerk of the
# slack necks the noose around the drum, and the haul does the rest --
# rope pays through the low-friction honda, the cinch seats between the
# chime rims, and the keg skids home a couple of body lengths on its base
# chime. At the end the wrist lets go -- grab the freed tail with the
# mouse and take over.
#
# Command: python -m newton.examples others_lasso
#
###########################################################################

from __future__ import annotations

import math

import numpy as np
import warp as wp

import newton
import newton.examples


@wp.func
def smooth_ramp(t: float, start: float, end: float) -> float:
    u = wp.clamp((t - start) / (end - start), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@wp.kernel
def drive_wrist(
    sim_time: wp.array[wp.float32],
    hand_body: int,
    omega: float,
    r_wrist: float,
    z_hand: float,
    t_spin_end: float,
    key_t0: wp.array[wp.float32],
    key_t1: wp.array[wp.float32],
    key_p: wp.array[wp.vec3],
    body_q0: wp.array[wp.transform],
    body_q1: wp.array[wp.transform],
):
    """Wrist choreography: wind-up circles, then a cascade of keyframes.

    Each keyframe is a smooth ramp toward a target position; ramps complete
    before the next starts, so the path is piecewise smooth. The spin
    circle freezes at its build azimuth (pi) the moment the throw begins.
    """
    t = sim_time[0]

    phi = 3.141592653589793 + omega * wp.min(t, t_spin_end)
    p = wp.vec3(r_wrist * wp.cos(phi), r_wrist * wp.sin(phi), z_hand)

    for k in range(key_t0.shape[0]):
        p = wp.lerp(p, key_p[k], smooth_ramp(t, key_t0[k], key_t1[k]))

    xform = wp.transform(p, wp.quat_identity())
    body_q0[hand_body] = xform
    body_q1[hand_body] = xform


@wp.kernel
def advance_time(sim_time: wp.array[wp.float32], dt: float):
    """Advance a device-side time accumulator for graph-captured simulation."""
    sim_time[0] = sim_time[0] + dt


class Example:
    def __init__(self, viewer, args=None):
        self.viewer = viewer
        self.args = args

        # Simulation cadence: the noose pays rope through the honda at
        # several m/s during the haul, so substeps are high.
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = 24
        self.sim_iterations = 6
        self.sim_dt = self.frame_dt / self.sim_substeps

        # Lariat geometry: an open loop of radius R hangs flat below the
        # wrist, its running line threaded through the honda -- a small
        # eye curled from the rope's own short end -- at the loop's -X
        # edge.
        self.z_hand = 1.55
        self.r_wrist = 0.12
        z_loop = 0.95
        loop_radius = 0.55
        rope_radius = 0.015
        segment_length = 0.06
        gap_angle = 0.10  # loop arc left open where it feeds the honda [rad]
        eye_radius = 0.05  # honda eye centerline radius
        eye_segment_length = 0.04  # finer segments keep the small eye round
        self.omega = 12.0  # spin rate [rad/s], ~1.9 rev/s; the spin is the launch engine

        # Wrist keyframes (ramp start, ramp end, target). The spin ends
        # after exactly two revolutions so the loop returns to its build
        # azimuth for the throw: an upward flick (the sling) whipping down
        # into a short hip-high cast, all one 0.46 s motion -- the hand is
        # dead still well before the loop reaches the keg, so the catch
        # never reads as a flinch. That brief downward whip is the ONLY dip
        # in the whole cast, and it is load-bearing: the standing keg is
        # short (its top is barely knee-high), so with a fixed-length
        # running line the loop only reaches over it if the hand carries it
        # down there -- hold the cast much higher and the loop never rings.
        # The whip curves north (+Y) so spoke tension brakes the loop's
        # spin -- a braked loop lands as an open ring instead of crawling
        # away on leftover rotation.
        # After the cast the hand rides at a taut hip height and never dips
        # to the floor. It cannot ride at full saddle height here: the
        # running line is short, so a hand carried up near its spin height
        # over a keg on the ground leaves the rope no way to reach taut --
        # it drapes into a floor-scraping belly of slack. Hip height is the
        # compromise that keeps the hand clearly off the floor while the
        # short line still pulls into a straight haul. So once the loop is
        # planted the hand lifts just off the cast, gives the slack a small
        # pop to neck the noose, then hauls the catch home and releases at
        # that same hip height -- the haul ramp easing out so the keg is
        # towed, not flung.
        self.t_spin_end = 2.0 * (2.0 * math.pi) / self.omega
        t_throw = self.t_spin_end
        # Taut haul height: off the floor, but low enough the short line pulls straight.
        hip_z = 1.25
        keys = [
            (t_throw, t_throw + 0.26, (0.38, 0.25, 1.85)),  # flick up-and-out: sling the loop off the spin
            (
                t_throw + 0.26,
                t_throw + 0.56,
                (0.90, 0.25, 1.20),
            ),  # whip down to a hip-high cast, held as far back from the keg as the short line still reaches
            (
                3.05,
                5.15,
                (-4.38, 0.0, hip_z),
            ),  # haul home at hip height so the short line stays taut, ramping out gently so the keg is not flung
            (
                4.90,
                5.65,
                (-4.52, 0.0, hip_z),
            ),  # release at hip height: freed tail stays taut, hand never dips to the floor
        ]
        self.haul_start = keys[2][0]  # the long drag; the jerk before it is part of the catch
        self.release_time = keys[-1][1] + 0.08
        self.released = False

        # A lariat has body: high bend stiffness is what holds the thrown
        # loop open as a ring in flight instead of folding into a hairpin.
        stretch_stiffness = 1.0e6
        bend_stiffness = 20.0
        bend_damping = 1.5e-1

        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.0
        builder.default_shape_cfg.ke = 1.0e5
        builder.default_shape_cfg.kd = 0.0
        builder.default_shape_cfg.mu = 0.5

        # Grippy rope: ground friction kills the loop's residual spin at
        # touchdown so the landed loop stays put instead of crawling away.
        # The honda eye's shapes get their mu overridden below so the
        # noose still pays through it freely.
        rope_cfg = builder.default_shape_cfg.copy()
        rope_cfg.density = 900.0
        rope_cfg.mu = 0.5

        # Rope centerline, one continuous rod from grip to spliced tip:
        # a straight spoke blending into one long, gentle turn that enters
        # the honda along the loop tangent (-Y), the loop circle running
        # (2*pi - gap) around, then a short bridge that curls the short
        # end into the honda eye itself. The turn's rest curvature stays
        # near the lariat's natural coil curl, so after the release the
        # line relaxes into rope-like curl instead of holding a kink where
        # a tight blend used to duck through the honda.
        grip = np.array([-self.r_wrist, 0.0, self.z_hand])
        eye_center = np.array([-loop_radius, 0.0, z_loop])
        # The deeper control point buys ~0.35 m of running line: enough
        # reach that the hand can finish the haul at hip height after the
        # cast (no floor-scraping follow-through) and the loop still flies
        # out and lands free instead of being tugged short mid-flight.
        turn_ctrl = eye_center + np.array([0.0, 0.65, 0.0])  # entry tangent -Y
        spoke_end = grip + 0.35 * (turn_ctrl - grip)

        pts_np = []
        num_spoke = max(2, int(round(np.linalg.norm(spoke_end - grip) / segment_length)))
        for i in range(num_spoke):
            pts_np.append(grip + (spoke_end - grip) * (i / num_spoke))
        turn_len = 0.5 * (
            np.linalg.norm(spoke_end - turn_ctrl)
            + np.linalg.norm(turn_ctrl - eye_center)
            + np.linalg.norm(spoke_end - eye_center)
        )
        num_turn = max(4, int(round(turn_len / segment_length)))
        for i in range(num_turn):
            u = i / num_turn
            b = (1.0 - u) ** 2 * spoke_end + 2.0 * u * (1.0 - u) * turn_ctrl + u**2 * eye_center
            pts_np.append(b)
        num_running = len(pts_np)  # segments upstream of the loop arc
        loop_arc = 2.0 * math.pi - gap_angle
        num_loop = max(2, int(round(loop_radius * loop_arc / segment_length)))
        for i in range(num_loop + 1):
            phi = math.pi + loop_arc * i / num_loop
            pts_np.append(np.array([loop_radius * math.cos(phi), loop_radius * math.sin(phi), z_loop]))

        # Honda eye: the short end climbs out of the loop plane over a
        # 2-segment bridge and curls one full turn around the running
        # line's pass-through point, in the plane normal to the entry
        # tangent. The tip meets the eye's own start, where the splice
        # joint below closes it.
        eye_plane = eye_center + np.array([0.0, 0.02, 0.0])
        eye_top = eye_plane + np.array([0.0, 0.0, eye_radius])
        loop_end = pts_np[-1]
        pts_np.append(loop_end + 0.5 * (eye_top - loop_end))
        num_eye = max(6, int(round(2.0 * math.pi * eye_radius / eye_segment_length)))
        for k in range(num_eye + 1):
            theta = 0.5 * math.pi + 2.0 * math.pi * k / num_eye
            pts_np.append(eye_plane + eye_radius * np.array([math.cos(theta), 0.0, math.sin(theta)]))

        pts = [wp.vec3(*p) for p in pts_np]
        quats = newton.utils.create_parallel_transport_cable_quaternions(pts)
        rod_bodies, rod_joints = builder.add_rod(
            positions=pts,
            quaternions=quats,
            radius=rope_radius,
            cfg=rope_cfg,
            stretch_stiffness=stretch_stiffness,
            bend_stiffness=bend_stiffness,
            bend_damping=bend_damping,
            wrap_in_articulation=False,
            color=(0.80, 0.62, 0.36),  # manila lariat
            label="lariat",
            body_frame_origin="com",
        )
        self.rod_bodies = [int(b) for b in rod_bodies]
        self.tail_body = self.rod_bodies[0]
        # Loop-arc segments in rope order: the polygon test_post_step
        # rings the keg with. After them come 2 bridge segments and the
        # honda eye's own segments.
        self.loop_bodies = self.rod_bodies[num_running : num_running + num_loop]
        self.eye_bodies = self.rod_bodies[num_running + num_loop + 2 :]
        self.honda_body = self.eye_bodies[num_eye // 2]  # tracks the noose position
        seg_half_first = 0.5 * float(np.linalg.norm(pts_np[1] - pts_np[0]))
        seg_half_last = 0.5 * float(np.linalg.norm(pts_np[-1] - pts_np[-2]))

        # Kinematic wrist: a glove sphere driven by drive_wrist. It holds
        # the rope tail through a cable joint whose stiffness is zeroed at
        # release time (no model rebuild).
        hand_cfg = builder.default_shape_cfg.copy()
        hand_cfg.density = 1000.0
        self.hand_body = builder.add_link(
            xform=wp.transform(wp.vec3(*grip), wp.quat_identity()),
            label="wrist",
        )
        builder.add_shape_sphere(body=self.hand_body, radius=0.055, cfg=hand_cfg, color=(0.45, 0.28, 0.15))
        builder.body_mass[self.hand_body] = 0.0
        builder.body_inv_mass[self.hand_body] = 0.0
        builder.body_inertia[self.hand_body] = wp.mat33(0.0)
        builder.body_inv_inertia[self.hand_body] = wp.mat33(0.0)

        self.grip_joint = builder.add_joint_cable(
            parent=self.hand_body,
            child=self.tail_body,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, -seg_half_first), wp.quat_identity()),
            stretch_stiffness=stretch_stiffness,
            stretch_damping=2.0e1,
            bend_stiffness=0.0,  # the grip is a ball: the spinning rope never winds up twist
            bend_damping=0.0,
            label="wrist_grip",
        )

        # Honda splice: close the eye with a ball joint from the rope tip
        # back onto the eye's first segment, both anchors at the shared
        # build point -- the loop-closing recipe the net demo's knots use.
        # An articulation must stay a tree, so the splice lives outside
        # it. The running line passes through the eye under real contact:
        # the noose runs because the sim says so, not because a rigid
        # ring stands in for the knot.
        tip_body = self.rod_bodies[-1]
        eye_first = self.eye_bodies[0]
        eye_first_idx = num_running + num_loop + 2
        seg_half_eye = 0.5 * float(np.linalg.norm(pts_np[eye_first_idx + 1] - pts_np[eye_first_idx]))
        builder.add_joint_ball(
            parent=tip_body,
            child=eye_first,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, seg_half_last), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, -seg_half_eye), wp.quat_identity()),
            label="honda_splice",
        )
        builder.add_articulation(sorted([self.grip_joint, *rod_joints]), label="lasso_articulation")

        # Permanent near-contacts around the honda would only inject
        # energy (joints filter just their own parent-child pair): the
        # splice point buries several capsule end caps at one spot, and
        # the loop's tail + bridge run within a couple millimetres of the
        # running line at the neck. Filter those local pairs; the eye
        # tube itself stays live against everything, which is what cages
        # the running line.
        bridge_bodies = self.rod_bodies[num_running + num_loop : num_running + num_loop + 2]
        splice_cluster = [bridge_bodies[-1], *self.eye_bodies[0:2], *self.eye_bodies[-2:]]
        neck_pairs = [
            (a, b)
            for a in self.rod_bodies[num_running - 2 : num_running]
            for b in [*self.loop_bodies[-2:], *bridge_bodies]
        ]
        cluster_pairs = [(a, b) for i, a in enumerate(splice_cluster) for b in splice_cluster[i + 1 :] if a != b]
        for body_a, body_b in [*neck_pairs, *cluster_pairs]:
            for shape_a in builder.body_shapes.get(body_a, []):
                for shape_b in builder.body_shapes.get(body_b, []):
                    builder.add_shape_collision_filter_pair(int(shape_a), int(shape_b))

        # A honda takes a burnished polish (a rawhide burner in the wild):
        # low rope-on-rope friction at the eye keeps the noose paying
        # through freely (pair mu is averaged with the running line's
        # grippy 0.5).
        for body in (*bridge_bodies, *self.eye_bodies):
            for shape in builder.body_shapes.get(body, []):
                builder.shape_material_mu[int(shape)] = 0.06

        # The target keg: a small drum standing on end in the loop's
        # landing zone, tall enough to read as a roping post. The slung
        # loop drops over it; a standing drum gives the noose the full
        # barrel height to catch on, where a drum on its side needs a
        # near-perfect flat landing.
        self.barrel_radius = 0.13
        self.barrel_half_len = 0.21
        rim_offset = 0.02  # chime rims sit this far inside the drum ends
        rim_half_height = 0.025
        # Grippy drum: once the noose necks around it, friction keeps the
        # cinch from sliding along the drum axis and escaping over a rim
        # during the tow. While the keg still stands, necking just pivots
        # it in place, so the grip costs the catch nothing.
        barrel_cfg = builder.default_shape_cfg.copy()
        barrel_cfg.density = 400.0  # a beer-keg-weight drum
        barrel_cfg.mu = 0.30
        # Stand the keg on its base chime: the rims are proud of the drum,
        # so the lower rim's underside is the resting face.
        barrel_z = self.barrel_half_len - rim_offset + rim_half_height
        self.barrel_body = builder.add_body(
            xform=wp.transform(
                wp.vec3(1.45, 0.18, barrel_z),
                wp.quat_identity(),
            ),
            label="barrel",
        )
        builder.add_shape_cylinder(
            body=self.barrel_body,
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
            radius=self.barrel_radius,
            half_height=self.barrel_half_len,
            cfg=barrel_cfg,
            color=(0.70, 0.30, 0.12),
            label="barrel_shape",
        )
        # Proud chime rims bracket the seated noose: the haul cannot slide
        # the cinch off either end of the drum, whether the keg is still
        # standing or already yanked onto its side.
        for side, sign in (("top", 1.0), ("base", -1.0)):
            builder.add_shape_cylinder(
                body=self.barrel_body,
                xform=wp.transform(wp.vec3(0.0, 0.0, sign * (self.barrel_half_len - rim_offset)), wp.quat_identity()),
                radius=0.22,
                half_height=rim_half_height,
                cfg=barrel_cfg,
                color=(0.42, 0.24, 0.14),
                label=f"barrel_rim_{side}",
            )

        ground_cfg = newton.ModelBuilder.ShapeConfig(
            mu=0.5,
            ke=builder.default_shape_cfg.ke,
            kd=builder.default_shape_cfg.kd,
        )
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

        # Launch the whole rig already rotating rigidly about the wrist
        # axis: the loop needs its angular momentum from frame zero, the
        # wrist circles only sustain it.
        if self.state_0.body_q is None or self.state_0.body_qd is None:
            raise RuntimeError("Body state is not available.")
        body_q = self.state_0.body_q.numpy()
        body_qd = self.state_0.body_qd.numpy()
        for b in self.rod_bodies:
            px, py = float(body_q[b, 0]), float(body_q[b, 1])
            body_qd[b, 0:3] = (-self.omega * py, self.omega * px, 0.0)
            body_qd[b, 3:6] = (0.0, 0.0, self.omega)
        self.state_0.body_qd.assign(body_qd)

        self.sim_time_wp = wp.zeros(1, dtype=wp.float32, device=self.model.device)
        self.key_t0_wp = wp.array([k[0] for k in keys], dtype=wp.float32, device=self.model.device)
        self.key_t1_wp = wp.array([k[1] for k in keys], dtype=wp.float32, device=self.model.device)
        self.key_p_wp = wp.array([wp.vec3(*k[2]) for k in keys], dtype=wp.vec3, device=self.model.device)

        # Story metrics accumulated by test_post_step.
        self._prev_ring_azimuth = None
        self._windup_angle = 0.0
        self._ringed_time: float | None = None  # when the landed loop first encircles the keg
        self._catch_point: np.ndarray | None = None  # keg XY when the cinch first locks
        self._hug_streak = 0
        self._hug_streak_max = 0
        self._hug_recent: list[int] = []
        self._barrel_speed_recent: list[float] = []
        self._thrower_stand = np.array(keys[-1][2][0:2])  # wrist XY at the end of the haul

        self.viewer.set_model(self.model)
        # Torque-free picking for the rope (honda included -- it is rope);
        # the freed tail is the star grab target after the release.
        self.viewer.set_picking_linear_only_bodies(self.rod_bodies)
        # Force-plateau + gravity-handoff pick shaping (see _update_pick_response).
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
        self.viewer.set_camera(
            pos=wp.vec3(-0.85, -6.0, 2.1),
            pitch=-12.0,
            yaw=90.0,
        )

        self.capture()

    def release(self):
        """Open the hand: zero the grip joint's penalty stiffness in place.

        SolverVBD re-reads ``joint_penalty_k`` every step and skips
        constraints whose stiffness is zero, so this severs the grip without
        rebuilding the model or the CUDA graph (same recipe as the snap
        demo's cable cut). The line is nearly settled by release time, so
        the grip carries almost no stored stretch to whip on release.
        """
        start = int(self.solver.joint_constraint_start.numpy()[self.grip_joint])
        for arr in (
            self.solver.joint_penalty_k,
            self.solver.joint_penalty_k_min,
            self.solver.joint_penalty_k_max,
        ):
            vals = arr.numpy()
            vals[start] = 0.0  # stretch slot
            vals[start + 1] = 0.0  # bend slot
            arr.assign(vals)
        self.released = True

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
                drive_wrist,
                dim=1,
                inputs=[
                    self.sim_time_wp,
                    self.hand_body,
                    self.omega,
                    self.r_wrist,
                    self.z_hand,
                    self.t_spin_end,
                    self.key_t0_wp,
                    self.key_t1_wp,
                    self.key_p_wp,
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

    def _update_pick_response(self):
        """Reshape the mouse-pick spring every frame (capstan recipe).

        Force plateau: beyond ``pick_plateau_radius`` of cursor lag, scale
        stiffness by 1/lag so the pull force levels off and never saturates
        the picking kernel's force clamp (saturation silences damping and
        makes a snagged rope buzz). Gravity handoff: while the cursor leads
        clearly downward and the grab is closing on it, fade the spring out
        so the rope free-falls instead of sinking at the damping crawl.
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
        if not self.released and self.sim_time + 1.0e-6 >= self.release_time:
            self.release()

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

    def _hug_count(self, body_q: np.ndarray) -> int:
        """Rope segments hugging the barrel: within a snug radial band of
        the barrel's axis (drum surface up to a noose seated against the
        chime rims) and between its end caps."""
        barrel_p = body_q[self.barrel_body, 0:3]
        barrel_quat = body_q[self.barrel_body, 3:7]
        axis = _quat_rotate_np(barrel_quat, np.array([0.0, 0.0, 1.0]))
        rel = body_q[self.rod_bodies, 0:3] - barrel_p
        axial = rel @ axis
        radial = np.linalg.norm(rel - np.outer(axial, axis), axis=1)
        snug = (np.abs(axial) < self.barrel_half_len + 0.1) & (radial < self.barrel_radius + 0.15)
        return int(snug.sum())

    def _keg_ringed(self, body_q: np.ndarray) -> bool:
        """True when the landed loop encircles the standing keg: every loop
        segment has descended below the keg's top (the drum pokes through
        the noose) and the keg's axis pierces the loop polygon."""
        keg_top = body_q[self.barrel_body, 2] + self.barrel_half_len
        loop = body_q[self.loop_bodies, 0:3]
        if loop[:, 2].max() > keg_top + 0.1:
            return False
        poly = loop[:, 0:2] - body_q[self.barrel_body, 0:2]
        crossings = 0
        for i in range(len(poly)):
            a = poly[i]
            b = poly[(i + 1) % len(poly)]
            if (a[1] > 0.0) != (b[1] > 0.0):
                x_cross = a[0] + (b[0] - a[0]) * (0.0 - a[1]) / (b[1] - a[1])
                if x_cross > 0.0:
                    crossings += 1
        return crossings % 2 == 1

    def _check_state(self):
        if self.state_0.body_q is None or self.state_0.body_qd is None:
            raise RuntimeError("Body state is not available.")

        body_q = self.state_0.body_q.numpy()
        body_qd = self.state_0.body_qd.numpy()

        assert np.isfinite(body_q).all(), "Non-finite positions"
        assert np.isfinite(body_qd).all(), "Non-finite velocities"
        assert (np.abs(body_qd) < 5.0e2).all(), "Velocities too large"

        pos = body_q[self.rod_bodies, 0:3]
        assert pos[:, 2].min() > -0.06, "Rope fell through the ground"
        assert np.abs(pos[:, 0]).max() < 8.0 and np.abs(pos[:, 1]).max() < 6.0, "Rope flew off the stage"
        assert pos[:, 2].max() < 4.0, "Rope flew sky-high"

        barrel_z = float(body_q[self.barrel_body, 2])
        assert 0.05 < barrel_z < 1.0, f"Barrel left the ground plane (z={barrel_z:.2f})"
        return body_q

    def test_post_step(self):
        body_q = self._check_state()

        # Wind-up metric: net azimuth the honda travels around the wrist
        # axis before the throw begins.
        if self.sim_time < self.t_spin_end:
            rx, ry = float(body_q[self.honda_body, 0]), float(body_q[self.honda_body, 1])
            if rx * rx + ry * ry > 1.0e-4:
                theta = math.atan2(ry, rx)
                if self._prev_ring_azimuth is not None:
                    delta = math.atan2(
                        math.sin(theta - self._prev_ring_azimuth), math.cos(theta - self._prev_ring_azimuth)
                    )
                    self._windup_angle += delta
                self._prev_ring_azimuth = theta

        # Ringer metric: the moment the slung loop first encircles the keg.
        if self._ringed_time is None and self._keg_ringed(body_q):
            self._ringed_time = self.sim_time

        # Cinch metric: consecutive frames with many rope segments snug
        # around the barrel. The recent windows feed test_final's end-state
        # checks: the noose must STAY seated and the keg must be parked.
        hug = self._hug_count(body_q)
        if hug >= 8:
            self._hug_streak += 1
            self._hug_streak_max = max(self._hug_streak_max, self._hug_streak)
            if self._catch_point is None:
                self._catch_point = body_q[self.barrel_body, 0:2].copy()
        else:
            self._hug_streak = 0
        self._hug_recent = [*self._hug_recent[-29:], hug]
        if self.state_0.body_qd is None:
            raise RuntimeError("Body state is not available.")
        barrel_speed = float(np.linalg.norm(self.state_0.body_qd.numpy()[self.barrel_body, 0:3]))
        self._barrel_speed_recent = [*self._barrel_speed_recent[-29:], barrel_speed]

    def test_final(self):
        body_q = self._check_state()

        if self.sim_time >= 6.5:
            # Beat 1 -- the wind-up: the honda actually circled the wrist.
            turns = abs(self._windup_angle) / (2.0 * math.pi)
            assert turns > 1.5, f"The loop never spun up ({turns:.2f} turns before the throw)"

            # Beat 2 -- the ringer: the slung loop dropped over the standing
            # keg before the haul began (a loop dragged onto the keg along
            # the ground rings it late, and a miss never rings it).
            assert self._ringed_time is not None, "The thrown loop never ringed the keg"
            assert self._ringed_time < self.haul_start, (
                f"The loop only ringed the keg at t={self._ringed_time:.2f} s, after the haul began (throw was a miss)"
            )

            # Beat 3 -- the cinch: the noose stayed closed around the
            # barrel while it was hauled (a missed or slipped catch never
            # sustains this).
            assert self._hug_streak_max >= 40, (
                f"The noose never cinched the barrel (longest hug streak {self._hug_streak_max} frames)"
            )

            # Beat 4 -- the drag: from where the cinch locked, the barrel
            # was displaced back toward the thrower's final stand, and the
            # catch HELD: the keg is parked with the noose still seated
            # around it for the whole final half second (a keg that slips
            # back out through the slack loop after the haul zeroes the hug
            # count and fails here).
            assert self._catch_point is not None, "The cinch never locked"
            to_thrower = self._thrower_stand - self._catch_point
            to_thrower /= np.linalg.norm(to_thrower)
            hauled = float(np.dot(body_q[self.barrel_body, 0:2] - self._catch_point, to_thrower))
            assert hauled > 1.5, f"The barrel was not dragged back toward the thrower (only {hauled:.2f} m)"
            ring_gap = float(np.linalg.norm(body_q[self.honda_body, 0:3] - body_q[self.barrel_body, 0:3]))
            assert ring_gap < 0.55, f"The noose ended {ring_gap:.2f} m away from the barrel"
            assert min(self._hug_recent[-30:], default=0) >= 5, (
                f"The noose slipped off the barrel (hug counts {self._hug_recent[-30:]})"
            )
            assert max(self._barrel_speed_recent[-30:], default=1.0e9) < 0.6, (
                "The barrel is still rolling away at the end "
                f"(recent speeds up to {max(self._barrel_speed_recent[-30:], default=0.0):.2f} m/s)"
            )


def _quat_rotate_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v by quaternion q = (x, y, z, w) (host-side numpy)."""
    u = q[0:3]
    w = q[3]
    return 2.0 * np.dot(u, v) * u + (w * w - np.dot(u, u)) * v + 2.0 * w * np.cross(u, v)


if __name__ == "__main__":
    viewer, args = newton.examples.init()
    newton.examples.run(Example(viewer, args), args)
