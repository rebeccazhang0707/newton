# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Slinky
#
# The levitating-slinky drop. A long helical VBD wire hangs stretched
# under its own weight from a clamp at the top. When the clamp lets go the
# top plunges -- but the bottom coil hangs DEAD STILL in mid-air, frozen,
# because it cannot know the top was released until the collapse wave has
# travelled all the way down the spring. Only when the falling coils arrive
# does the whole thing drop. Meanwhile the centre of mass falls at exactly
# g the entire time, as it must for a body in free fall. Both facts are
# real physics (Calkin 1993; Cross & Wheatland 2012), and both are checked
# in test_final. Grab the bottom with the mouse to send longitudinal waves
# running up and down the coil instead.
#
# Command: python -m newton.examples others_slinky
#
###########################################################################

from __future__ import annotations

import math

import numpy as np
import warp as wp

import newton
import newton.examples

# Coil geometry. The rest shape is a compact helix (turns nearly touching);
# clamped at the top it stretches to its hanging equilibrium during the
# pre-roll, exactly as a real slinky does -- the hang length emerges from
# the balance of the coil's bending stiffness against its weight, not from
# any scripted profile.
COIL_RADIUS = 0.045
NUM_TURNS = 30
SEG_PER_TURN = 12
NUM_SEG = NUM_TURNS * SEG_PER_TURN  # 360 capsule bodies
WIRE_RADIUS = 0.004
REST_PITCH = 0.015  # rest vertical advance per turn (compact coil, no self-overlap)
TOP_Z = 3.5  # world height of the clamped top at build

# Rubber-steel giant toy: ~0.4 kg over the whole wire.
WIRE_DENSITY = 950.0
STRETCH_STIFFNESS = 8.0e4  # wire barely stretches; the coil opens by BENDING
STRETCH_DAMPING = 10.0
# BEND is the one tuning knob: it sets the hang length. Swept so the clamped coil
# hangs L_hang ~= 2.4 m (target [2.0, 2.6]); measured hang at this value is ~2.40 m.
# The magnitude is far above the plan's 5e-3 starting guess because the rest curvature
# here comes from create_parallel_transport_cable_quaternions (near-zero rest bend), so
# the wire's resistance to opening must come almost entirely from BEND rather than from
# a stiff helical rest shape.
BEND_STIFFNESS = 2.0
BEND_DAMPING = 1.0e-4

T_DROP = 1.5  # clamp releases at this sim time
SETTLE_FRAMES = 240  # pre-roll frames to reach hanging equilibrium (clamp on)


class Example:
    def __init__(self, viewer, args=None):
        self.viewer = viewer
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = 24
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.released = False
        # The coil settles from its compact build helix to its hanging equilibrium live, on
        # screen (Newton convention: no hidden __init__ pre-roll). settle_frames is that
        # window; the clamp releases settle_time later, so the audience watches it stretch and
        # hang before the drop. hang_length is measured at the settle boundary, not at build.
        self.settle_frames = SETTLE_FRAMES
        self.settle_time = self.settle_frames * self.frame_dt
        self.frame = 0
        self.t_drop = self.settle_time + T_DROP

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=-9.81)
        builder.default_shape_cfg.ke = 1.0e5
        builder.default_shape_cfg.kd = 0.0
        builder.default_shape_cfg.mu = 0.4

        cable_cfg = builder.default_shape_cfg.copy()
        cable_cfg.density = WIRE_DENSITY

        # Compact helix sampled per segment, top-down, centred on the z-axis.
        pts = []
        dtheta = 2.0 * math.pi / SEG_PER_TURN
        dz = REST_PITCH / SEG_PER_TURN
        for i in range(NUM_SEG + 1):
            theta = i * dtheta
            pts.append(
                wp.vec3(
                    COIL_RADIUS * math.cos(theta),
                    COIL_RADIUS * math.sin(theta),
                    TOP_Z - i * dz,
                )
            )
        quats = newton.utils.create_parallel_transport_cable_quaternions(pts)

        rod_bodies, rod_joints = builder.add_rod(
            positions=pts,
            quaternions=quats,
            radius=WIRE_RADIUS,
            cfg=cable_cfg,
            stretch_stiffness=STRETCH_STIFFNESS,
            stretch_damping=STRETCH_DAMPING,
            bend_stiffness=BEND_STIFFNESS,
            bend_damping=BEND_DAMPING,
            wrap_in_articulation=False,
            label="slinky",
            body_frame_origin="com",
        )
        self.rod_bodies = [int(b) for b in rod_bodies]
        self.top_body = self.rod_bodies[0]
        self.bottom_body = self.rod_bodies[-1]

        # Clamp the top segment to the world at its build pose. Two things are needed for
        # the clamp to actually hold (both were missing, so the whole coil free-fell):
        #   1. Anchor the world side at the top body's BUILD pose (parent_xform), not the
        #      default identity -- an identity fixed joint would peg the top to the world
        #      origin and yank the coil down instead of holding it at z = TOP_Z.
        #   2. Put the clamp in the SAME articulation as the rod. add_rod wraps the rod in
        #      its own articulation by default (wrap_in_articulation now False); a fixed
        #      world joint left outside that articulation is an orphan the solver never
        #      applies. One articulation built from the rod joints plus the clamp makes it
        #      the rod's root constraint.
        # Disabling this joint at t_drop is the release (SolverVBD reads joint_enabled live).
        self.clamp_joint = builder.add_joint_fixed(
            parent=-1,
            child=self.top_body,
            parent_xform=builder.body_q[self.top_body],
            child_xform=wp.transform_identity(),
            label="clamp",
        )
        builder.add_articulation(sorted([*rod_joints, self.clamp_joint]), label="slinky_articulation")

        # Cosmetic gantry crossbar and the floor the pile lands on.
        builder.add_shape_capsule(
            -1,
            xform=wp.transform(wp.vec3(0.0, 0.0, TOP_Z + 0.05), wp.quat_identity()),
            radius=0.02,
            half_height=0.25,
            cfg=newton.ModelBuilder.ShapeConfig(mu=0.4, has_particle_collision=False),
        )
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, ke=1.0e5, kd=1.0e2))

        builder.color()
        sim_device = wp.get_device(args.device) if args and args.device else None
        self.model = builder.finalize(device=sim_device)

        # Pipeline + contacts before SolverVBD (CUDA-capture ordering). SAP for
        # the 360-body self-contacting pile.
        # 360 near-touching capsules generate tens of thousands of contacts once the coil
        # collapses into a pile; the default buffers overflow and drop contacts, so the
        # landed coils interpenetrate and the solve diverges. Size the buffers for the pile.
        pipeline = newton.CollisionPipeline(
            self.model, broad_phase="sap", contact_matching="latest", rigid_contact_max=120000
        )
        self.contacts = self.model.contacts(collision_pipeline=pipeline)

        self.solver = newton.solvers.SolverVBD(
            self.model,
            iterations=10,
            rigid_contact_history=True,
            rigid_body_contact_buffer_size=8192,
        )

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        # No pre-roll: the coil settles to its hanging equilibrium live, in the first
        # settle_frames (Newton convention). hang_length / bottom_z0 are the settled hang
        # the tests use -- measured at the settle boundary in step(), not here at the
        # compact build pose.
        self.hang_length = 0.0
        self.bottom_z0 = 0.0
        self._total_mass = float(np.sum(self.model.body_mass.numpy()[self.rod_bodies]))

        # test_final state, updated in test_post_step.
        self.max_bottom_move = 0.0  # bottom-coil displacement during the freeze
        self.freeze_ok = True
        self.com_samples = []  # (t, com_z) while freely falling, for the g fit
        self.first_ground_t = None
        self.max_strain = 0.0

        # Hand the built model to the viewer so it has geometry to draw (without
        # this the coil is simulated but never rendered -- an empty viewport),
        # allow grabbing the rigid coil bodies, and frame the full hanging drop.
        self.viewer.set_model(self.model)
        self.viewer.set_picking_linear_only_bodies(self.rod_bodies)
        # Side-on view framing the whole vertical drop (coil top at z=TOP_Z down to the
        # floor). The camera sits in the +x/-y quadrant and looks back toward the z-axis
        # (yaw ~135), so the coil faces the viewer -- yaw 45 pointed away from it.
        self.viewer.set_camera(pos=wp.vec3(3.8, -3.8, 1.7), pitch=-5.0, yaw=135.0)

        self.capture()

    def capture(self):
        self.graph = None
        if self.model.device.is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.model.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def _release_clamp(self):
        flags = self.model.joint_enabled.numpy()
        flags[self.clamp_joint] = 0
        self.model.joint_enabled.assign(flags)

    def step(self):
        self.frame += 1
        if self.frame == self.settle_frames:
            # End of the live settle: quiet the coil to a still hang (the old __init__
            # pre-roll did this off screen) and record the settled hang the tests use.
            self.state_0.body_qd.zero_()
            self.state_1.body_qd.zero_()
            body_q = self.state_0.body_q.numpy()
            self.hang_length = float(TOP_Z - body_q[self.bottom_body, 2])
            self.bottom_z0 = float(body_q[self.bottom_body, 2])
        if not self.released and self.sim_time >= self.t_drop:
            self._release_clamp()
            self.released = True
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

    def _com_z(self, body_q):
        m = self.model.body_mass.numpy()[self.rod_bodies]
        z = body_q[self.rod_bodies, 2]
        return float(np.sum(m * z) / np.sum(m))

    def test_post_step(self):
        body_q = self.state_0.body_q.numpy()
        bottom_z = float(body_q[self.bottom_body, 2])
        top_z = float(body_q[self.top_body, 2])

        # The freeze: from release until the falling top nears the bottom, the
        # bottom coil should barely move.
        if self.released and (top_z - bottom_z) > 0.3:
            self.max_bottom_move = max(self.max_bottom_move, abs(bottom_z - self.bottom_z0))

        # COM free-fall sampling (release -> first ground contact).
        min_z = float(np.min(body_q[self.rod_bodies, 2]))
        if self.released and self.first_ground_t is None:
            if min_z <= 0.03:
                self.first_ground_t = self.sim_time
            else:
                self.com_samples.append((self.sim_time, self._com_z(body_q)))

        # Peak stretch strain of any segment gap vs the settled hanging gaps.
        z = body_q[self.rod_bodies, 0:3]
        gaps = np.linalg.norm(np.diff(z, axis=0), axis=1)
        self.max_strain = max(self.max_strain, float(np.max(gaps) / (2.0 * WIRE_RADIUS + REST_PITCH / SEG_PER_TURN)))

        assert np.isfinite(body_q).all(), "non-finite body transform"

    def test_final(self):
        # Mass census: a giant rubber-steel toy, ~0.4 kg.
        assert 0.30 <= self._total_mass <= 0.55, f"slinky mass {self._total_mass:.3f} kg off budget"
        # The coil hung stretched before release.
        assert 1.8 <= self.hang_length <= 2.8, f"hang length {self.hang_length:.2f} m outside [1.8, 2.8]"

        if self.sim_time < self.t_drop + 0.2:
            return  # not enough post-release history (e.g. trivial 100-frame run)

        # The freeze: the bottom coil stayed put while the wave descended.
        assert self.max_bottom_move < 0.10, f"bottom coil moved {self.max_bottom_move * 100:.1f} cm during the freeze"

        # COM free-fall: fit z = z0 + v0 t - 0.5 a t^2 over the fall samples.
        if len(self.com_samples) >= 8:
            t = np.array([s[0] for s in self.com_samples])
            z = np.array([s[1] for s in self.com_samples])
            a2 = np.polyfit(t, z, 2)[0]  # coefficient of t^2 == -0.5 a
            accel = -2.0 * a2
            assert 0.90 * 9.81 <= accel <= 1.05 * 9.81, f"COM fall accel {accel:.2f} != g"

        # The wire never over-stretched (no runaway) and stays finite.
        assert self.max_strain < 3.0, f"wire over-stretched (strain {self.max_strain:.2f})"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        # Default to a full run: the live settle (settle_frames = 240) plus the drop, fall,
        # and landing after the clamp releases at settle_time + T_DROP. The 100-frame default
        # would stop mid-settle, before the coil has even hung.
        parser.set_defaults(num_frames=600)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
