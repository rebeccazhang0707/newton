# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Yoyo
#
# A classic toy-size wooden yo-yo released from the hand: it rolls down
# its own string far slower than free fall, because the string tension has
# to spin up the flywheel through the thin axle, and by the bottom nearly
# all the energy lives in the spin. The tied string then rewinds with the
# opposite wrap and the yo-yo climbs back up, a little lower every bounce.
# The wheel is fully dynamic and the hanging string is a simulated capsule
# rope; the wound turns follow the wheel rigidly through a no-slip winding
# constraint -- exactly what a string tied to a fixed axle does -- whose
# wound length evolves only with the wheel's simulated rotation. A real
# string this thin cannot be wound by contact (milligram segments would
# need microsecond steps), so the constraint stands in for the coil, and
# everything visible moves under simulation. Only the handle is fixed.
# Grab the yo-yo with the mouse to interfere. A physics ledger (live in
# the UI panel, audited by the tests) balances the energy and momentum
# books every frame: the wheel may change energy only through the string.
#
# Command: python -m newton.examples others_yoyo --num-frames 900
#
###########################################################################

from __future__ import annotations

import math

import numpy as np
import warp as wp

import newton
import newton.examples


def _coil_lut(string_length, axle_radius, coil_coeff, axle_gap, rope_radius, wall_margin, samples=4096):
    """Level-wound coil across the axle gap, sampled by arc length from the knot.

    A real fixed-axle yo-yo does not wind its string into a single plane -- the
    string stacks across the width of the axle gap in radial layers, a few turns
    per layer. Collapsing the whole coil into one plane (as a bare Archimedean
    spiral does) packs turns ~0.28 mm apart and makes the capsules overlap by
    construction. Here the string is laid in radial layers of pitch
    ``sqrt(2 A pi coil_coeff)`` (chosen so the radial and axial turn spacing
    match), each layer a helix sweeping the gap from wall to wall, so successive
    turns are separated by ~one string diameter in 3D and never self-intersect.

    Crucially the outer working radius still equals ``sqrt(axle^2 + wound *
    coil_coeff)`` regardless of the layer pitch (annular-area conservation), so
    the winding physics in ``string_force`` / ``wind_update`` is unchanged.

    Returns arrays indexed by arc-from-knot (radius, axial offset, cumulative
    winding angle), the layer pitch, and the total coil arc length.
    """
    a = axle_radius
    half_span = 0.5 * axle_gap - rope_radius - wall_margin  # axial center half-span
    layer_pitch = math.sqrt(2.0 * half_span * math.pi * coil_coeff)

    ts, rs, ys, thetas = [], [], [], []
    theta = 0.0
    layer = 0
    while ((a + layer * layer_pitch) ** 2 - a**2) / coil_coeff < string_length:
        r_mid = a + (layer + 0.5) * layer_pitch
        t_lo = ((a + layer * layer_pitch) ** 2 - a**2) / coil_coeff
        t_hi = ((a + (layer + 1) * layer_pitch) ** 2 - a**2) / coil_coeff
        span = t_hi - t_lo
        y0, y1 = (-half_span, half_span) if layer % 2 == 0 else (half_span, -half_span)
        steps = max(8, int(math.ceil(samples * span / string_length)))
        for k in range(steps + 1):
            f = k / steps
            ts.append(t_lo + f * span)
            rs.append(r_mid)
            ys.append(y0 + (y1 - y0) * f)
            thetas.append(theta + f * span / r_mid)
        theta += span / r_mid
        layer += 1

    ts = np.array(ts)
    rs = np.array(rs)
    ys = np.array(ys)
    thetas = np.array(thetas)
    # Reparameterize by TRUE 3D arc length (the layer steps add a little length),
    # so sampling the rope at uniform arc lands segments a segment-length apart.
    canon = np.stack([rs * np.cos(thetas), rs * np.sin(thetas), ys], axis=1)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(canon, axis=0), axis=1))])
    grid = np.linspace(0.0, arc[-1], samples)
    lut_r = np.interp(grid, arc, rs)
    lut_y = np.interp(grid, arc, ys)
    lut_theta = np.interp(grid, arc, thetas)
    return lut_r, lut_y, lut_theta, layer_pitch, float(arc[-1])


@wp.func
def _lut(arr: wp.array[wp.float32], n: int, inv_dt: float, x: float):
    """Linear interpolation of a uniform arc-indexed table, clamped at the ends."""
    fx = x * inv_dt
    i = int(fx)
    if i < 0:
        return arr[0]
    if i >= n - 1:
        return arr[n - 1]
    f = fx - float(i)
    return arr[i] * (1.0 - f) + arr[i + 1] * f


@wp.kernel
def string_force(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    yoyo: int,
    anchor: wp.vec3,
    string_length: float,
    axle_radius: float,
    coil_coeff: float,
    stiffness_ea: float,
    stiffness_max: float,
    damping: float,
    tension_max: float,
    string_rub: float,
    spin_drag: float,
    dt: float,
    string_state: wp.array[wp.float32],
    string_vis: wp.array[wp.vec3],
    ledger: wp.array[wp.float32],
    body_f: wp.array[wp.spatial_vector],
):
    """Winding-string constraint on the wheel: a unilateral spring along
    the string, applied tangent to the wound coil so the tension's moment
    arm is exactly the coil's outer radius."""
    tf = body_q[yoyo]
    q = wp.transform_get_rotation(tf)
    p = wp.transform_get_translation(tf)
    v = wp.spatial_top(body_qd[yoyo])
    omega = wp.spatial_bottom(body_qd[yoyo])

    axis = wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0))
    spin = wp.dot(omega, axis)

    # The coil is an annulus of packed string, so the outer (working)
    # radius grows with the wound length. The winding itself advances in
    # wind_update, after the solver step, so that both constraint
    # coordinates integrate with post-step velocities.
    wound = string_state[0]
    r_out = wp.sqrt(axle_radius * axle_radius + wp.abs(wound) * coil_coeff)
    free = string_length - wp.abs(wound)

    to_anchor = anchor - p
    dist = wp.length(to_anchor)
    u = to_anchor / wp.max(dist, 1.0e-6)

    # A massless string leaves the coil tangentially, on the side set by
    # the wrap chirality; the side flip through W = 0 is the wrap reversal.
    e = wp.cross(axis, u)
    if wp.length(e) < 1.0e-4:
        e = wp.cross(axis, wp.vec3(0.0, 0.0, 1.0))
    e = wp.normalize(e)
    side = 1.0
    if wound < 0.0:
        side = -1.0
    attach = p - side * r_out * e

    # Unilateral spring-damper: the string only pulls. Stiffness is EA over
    # the free length (capped for stability near the hand). Near-critical
    # damping: each catch absorbs the v = omega*r mismatch in one event, as
    # the real wrap-around-the-axle turnaround does; an underdamped string
    # re-pops the mismatch and the climb stutters through slack-catch
    # chatter (the plastic catch costs only ~1/(1+k) of the energy).
    stretch = dist - free
    free_rate = side * r_out * spin
    tension = 0.0
    if stretch > 0.0:
        ke = wp.min(stiffness_ea / wp.max(free, 0.05), stiffness_max)
        tension = wp.clamp(ke * stretch + damping * (-wp.dot(u, v) - free_rate), 0.0, tension_max)

    force = tension * u
    # Losses: string-axle rub scales with tension (capstan friction), so it
    # concentrates in the turnaround jerk and vanishes with the tension --
    # a spin-proportional drag would demand negative tension near the apex
    # and stall the climb slack. A whiff of air drag spins down free coasts.
    rub = string_rub * tension * r_out * wp.tanh(spin) + spin_drag * spin
    torque = wp.cross(attach - p, force) - rub * axis
    wp.atomic_add(body_f, yoyo, wp.spatial_vector(force, torque))

    # Physics ledger, for the energy/momentum audit: the spin-loss power
    # rub*spin is non-negative by construction, the vertical tension
    # impulse must integrate to the wheel's momentum change, and the slack
    # timer measures how long the string is disengaged.
    ledger[1] = ledger[1] + rub * spin * dt
    if stretch <= 0.0:
        ledger[2] = ledger[2] + dt
    ledger[3] = ledger[3] + tension * u[2] * dt

    string_state[1] = wp.max(string_state[1], tension)
    string_vis[0] = attach
    string_vis[1] = wp.vec3(tension, stretch, r_out)


@wp.kernel
def wind_update(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    yoyo: int,
    axle_radius: float,
    coil_coeff: float,
    string_length: float,
    min_free: float,
    dt: float,
    string_state: wp.array[wp.float32],
):
    """Advance the winding with the post-step spin.

    ``string_state[0]`` is the signed wound length: its sign is the wrap
    chirality, so the single law dW = -r_out * spin * dt unwinds toward
    W = 0 and rewinds through it with the opposite wrap -- the tied-string
    turnaround. Spin never reverses within a bounce; wrap and spin sense
    alternate from one bounce to the next.
    """
    axis = wp.quat_rotate(wp.transform_get_rotation(body_q[yoyo]), wp.vec3(0.0, 1.0, 0.0))
    spin = wp.dot(wp.spatial_bottom(body_qd[yoyo]), axis)
    wound = string_state[0]
    r_out = wp.sqrt(axle_radius * axle_radius + wp.abs(wound) * coil_coeff)
    limit = string_length - min_free
    string_state[0] = wp.clamp(wound - r_out * spin * dt, -limit, limit)


@wp.kernel
def integrate_wheel(
    body_q_in: wp.array[wp.transform],
    body_qd_in: wp.array[wp.spatial_vector],
    body_f: wp.array[wp.spatial_vector],
    yoyo: int,
    mass: float,
    i_spin: float,
    i_trans: float,
    gravity: float,
    dt: float,
    wheel_q_next: wp.array[wp.transform],
    wheel_qd_next: wp.array[wp.spatial_vector],
    ledger: wp.array[wp.float32],
):
    """Integrate the wheel symplectically into a stash, before the solver
    runs (it uses the input state as scratch, so the pristine pre-step
    state only exists here); apply_wheel then overrides the solver's
    result.

    A yo-yo is a near-lossless flywheel and VBD's rigid integrator bleeds
    a third of the spin energy per drop at these rates (the loss is
    first-order in dt); a dedicated semi-implicit step with the gyroscopic
    term keeps the energy audit exact at interactive substep counts. The
    wheel carries no joints and no expected contacts, so the solver result
    it replaces contains nothing else.
    """
    tf = body_q_in[yoyo]
    p = wp.transform_get_translation(tf)
    q = wp.transform_get_rotation(tf)
    v = wp.spatial_top(body_qd_in[yoyo])
    omega = wp.spatial_bottom(body_qd_in[yoyo])
    f = wp.spatial_top(body_f[yoyo])
    tau = wp.spatial_bottom(body_f[yoyo])

    v_new = v + (f / mass + wp.vec3(0.0, 0.0, gravity)) * dt

    # Euler's equations in the body frame (principal axes, spin about Y).
    q_inv = wp.quat_inverse(q)
    om_b = wp.quat_rotate(q_inv, omega)
    tau_b = wp.quat_rotate(q_inv, tau)
    i_diag = wp.vec3(i_trans, i_spin, i_trans)
    l_b = wp.vec3(i_diag[0] * om_b[0], i_diag[1] * om_b[1], i_diag[2] * om_b[2])
    om_dot = wp.vec3(
        (tau_b[0] - (om_b[1] * l_b[2] - om_b[2] * l_b[1])) / i_diag[0],
        (tau_b[1] - (om_b[2] * l_b[0] - om_b[0] * l_b[2])) / i_diag[1],
        (tau_b[2] - (om_b[0] * l_b[1] - om_b[1] * l_b[0])) / i_diag[2],
    )
    om_new = wp.quat_rotate(q, om_b + om_dot * dt)

    p_new = p + v_new * dt
    dq = wp.quat(om_new[0], om_new[1], om_new[2], 0.0) * q
    q_new = wp.normalize(q + dq * (0.5 * dt))

    wheel_q_next[0] = wp.transform(p_new, q_new)
    wheel_qd_next[0] = wp.spatial_vector(v_new, om_new)

    # Ledger: exact work done on the wheel by the applied (non-gravity)
    # forces, with midpoint velocities so it matches this integrator's
    # discrete kinetic-energy change. The audit closes the books with it:
    # the wheel's mechanical energy may change only by this work.
    ledger[0] = ledger[0] + (wp.dot(f, (v + v_new) * 0.5) + wp.dot(tau, (omega + om_new) * 0.5)) * dt


@wp.kernel
def apply_wheel(
    yoyo: int,
    wheel_q_next: wp.array[wp.transform],
    wheel_qd_next: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    """Overwrite the solver's wheel result with the dedicated step."""
    body_q[yoyo] = wheel_q_next[0]
    body_qd[yoyo] = wheel_qd_next[0]


@wp.kernel
def park_wound_string(
    yoyo: int,
    rope_start: int,
    num_segments: int,
    seg_length: float,
    string_length: float,
    anchor: wp.vec3,
    lut_r: wp.array[wp.float32],
    lut_y: wp.array[wp.float32],
    lut_theta: wp.array[wp.float32],
    lut_n: int,
    lut_inv_dt: float,
    string_state: wp.array[wp.float32],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    """Carry the wound portion of the string rigidly with the wheel.

    Wound string tied to a fixed axle cannot slip, so segments past the
    free length are placed on the level-wound coil in the wheel's frame (with
    wheel-consistent velocities) and released back to the solver as the free
    length grows -- a freed segment leaves with the coil's surface velocity,
    which is exactly the physical peel condition. The coil geometry (radius,
    axial offset across the gap, and winding angle as functions of arc-from-knot)
    is precomputed in ``_coil_lut`` so the wound turns spread across the axle gap
    and do not self-intersect; here we look it up and place each segment.
    """
    i = wp.tid()
    wound = string_state[0]
    aw = wp.abs(wound)
    free = string_length - aw
    s_mid = (float(i) + 0.5) * seg_length
    # The last segment is the knot on the axle: parked unconditionally.
    if s_mid <= free and i < num_segments - 1:
        return

    tf = body_q[yoyo]
    p = wp.transform_get_translation(tf)
    q = wp.transform_get_rotation(tf)
    v = wp.spatial_top(body_qd[yoyo])
    omega = wp.spatial_bottom(body_qd[yoyo])
    axis = wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0))

    u_hat = wp.normalize(anchor - p)
    e = wp.cross(axis, u_hat)
    if wp.length(e) < 1.0e-4:
        e = wp.cross(axis, wp.vec3(0.0, 0.0, 1.0))
    e = wp.normalize(e)
    n = wp.normalize(wp.cross(e, axis))
    side = 1.0
    if wound < 0.0:
        side = -1.0
    c1 = -side * e

    # Arc from the knot to this segment; look up the coil's radius, axial
    # offset and winding angle. The peel point (t = aw) is at angle 0 along c1,
    # inner turns wrap by (theta_peel - theta_t).
    u_arc = wp.clamp(s_mid - free, 0.0, aw)
    t = aw - u_arc
    r_i = _lut(lut_r, lut_n, lut_inv_dt, t)
    y_i = _lut(lut_y, lut_n, lut_inv_dt, t)
    theta = _lut(lut_theta, lut_n, lut_inv_dt, aw) - _lut(lut_theta, lut_n, lut_inv_dt, t)
    dir_r = c1 * wp.cos(theta) - n * wp.sin(theta)
    pos = p + r_i * dir_r + y_i * axis

    # Capsule Z along the chain direction (continuing away from the free
    # rope); the wrap sense mirrors with the chirality side.
    tangent = wp.normalize((n * wp.cos(theta) + c1 * wp.sin(theta)) * (-1.0))
    z_axis = wp.vec3(0.0, 0.0, 1.0)
    rot_axis = wp.cross(z_axis, tangent)
    s = wp.length(rot_axis)
    c = wp.dot(z_axis, tangent)
    q_seg = wp.quat_identity()
    if s > 1.0e-6:
        q_seg = wp.quat_from_axis_angle(rot_axis / s, wp.atan2(s, c))
    elif c < 0.0:
        q_seg = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.pi)

    body_q[rope_start + i] = wp.transform(pos, q_seg)
    body_qd[rope_start + i] = wp.spatial_vector(v + wp.cross(omega, pos - p), omega)


class Example:
    def __init__(self, viewer, args=None):
        self.viewer = viewer
        self.args = args

        # Simulation cadence.
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = 32
        self.sim_iterations = 2
        self.sim_dt = self.frame_dt / self.sim_substeps

        # Classic wooden fixed-axle yo-yo (Duncan-class dimensions). The
        # flywheel ratio I/(m r^2) ~ 47 at the bare axle is what makes it a
        # yo-yo: descent at a fraction of g, energy stored in spin.
        disk_radius = 0.029
        disk_half = 0.006
        axle_gap = 0.004  # string gap between the halves
        self.axle_radius = 0.003
        wood_density = 750.0

        # String: ~1 mm twisted poly, tied to the axle (no sleeping). The
        # wound coil packs into the gap and fattens the working radius from
        # 3 mm (bare axle) to ~9 mm (fully wound).
        self.string_length = 0.80
        string_diameter = 0.0010
        coil_packing = 0.7
        self.coil_coeff = string_diameter**2 / (4.0 * coil_packing * axle_gap)
        self.stiffness_ea = 3.0e3  # string axial stiffness EA [N]
        self.stiffness_max = 2.0e4
        self.string_damping = 25.0
        self.tension_max = 60.0
        self.string_rub = 0.07  # effective string-on-axle friction coefficient
        self.spin_drag = 2.0e-7
        self.min_free = 0.02

        self.anchor = wp.vec3(0.0, 0.0, 1.20)

        # Released from rest, fully wound, hanging just below the hand; a
        # slight sideways offset seeds a visible pendulum sway.
        # Far enough that the disk rim clears the hand sphere at the start.
        free0 = 0.06
        offset_x = 0.008
        start = wp.vec3(offset_x, 0.0, float(self.anchor[2]) - math.sqrt(free0**2 - offset_x**2))
        wound0 = self.string_length - free0

        builder = newton.ModelBuilder()
        wood_cfg = builder.default_shape_cfg.copy()
        wood_cfg.density = wood_density
        wood_cfg.mu = 0.6

        # The axle and stripes overlap the disks by construction; same-body
        # contact pairs upset VBD's rigid contact solve, so only the disks
        # (which touch nothing) collide.
        deco_cfg = wood_cfg.copy()
        deco_cfg.has_shape_collision = False

        self.yoyo_body = builder.add_body(xform=wp.transform(start, wp.quat_identity()), label="yoyo")
        axis_rot = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * math.pi)  # cylinder Z -> body Y
        for side in (-1.0, 1.0):
            builder.add_shape_cylinder(
                body=self.yoyo_body,
                xform=wp.transform(wp.vec3(0.0, side * (0.5 * axle_gap + disk_half), 0.0), axis_rot),
                radius=disk_radius,
                half_height=disk_half,
                cfg=wood_cfg,
                color=(0.78, 0.13, 0.10),
                label=f"disk_{int(side)}",
            )
        builder.add_shape_cylinder(
            body=self.yoyo_body,
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), axis_rot),
            radius=self.axle_radius,
            half_height=0.5 * axle_gap,
            cfg=deco_cfg,
            color=(0.85, 0.78, 0.62),
            label="axle",
        )
        # A painted stripe across each face: the disks are axisymmetric, so
        # without it the spin -- the whole story -- is invisible. The stripe
        # runs through the axis, keeping the body balanced.
        for side in (-1.0, 1.0):
            builder.add_shape_box(
                body=self.yoyo_body,
                xform=wp.transform(
                    wp.vec3(0.0, side * (0.5 * axle_gap + 2.0 * disk_half + 0.0015), 0.0), wp.quat_identity()
                ),
                hx=0.8 * disk_radius,
                hy=0.0012,
                hz=0.2 * disk_radius,
                cfg=deco_cfg,
                color=(0.95, 0.91, 0.80),
                label=f"stripe_{int(side)}",
            )

        # The hand the string is looped to.
        builder.add_shape_sphere(
            body=-1,
            xform=wp.transform(self.anchor, wp.quat_identity()),
            radius=0.015,
            cfg=builder.default_shape_cfg.copy(),
            color=(0.87, 0.66, 0.50),
            label="hand",
        )

        # --- the string: a self-colliding capsule rope -------------------
        # ~1 mm twisted poly, so the capsule radius matches the real string
        # (0.4 mm, leaving a thread of clearance between packed turns). The
        # wound turns are laid on a real level-wound coil (see _coil_lut): the
        # string fills the axle gap in radial layers, spaced ~one diameter apart
        # in 3D, so they do not self-intersect. Self-collision is enabled, in
        # its own collision group so the string only collides with itself (the
        # coil never touches the disks, hand, or ground). Enough segments to
        # draw round turns on the ~3.5 mm inner radius.
        rope_radius = 0.00040
        seg_length = 0.0030
        wall_margin = 0.0001
        lut_r, lut_y, lut_theta, _layer_pitch, self.lut_arc = _coil_lut(
            self.string_length, self.axle_radius, self.coil_coeff, axle_gap, rope_radius, wall_margin
        )
        self.lut_n = len(lut_r)
        self.lut_inv_dt = float(self.lut_n - 1) / self.lut_arc

        rope_cfg = builder.default_shape_cfg.copy()
        rope_cfg.density = 500.0  # ~1.3 g/m at 1 mm, real string scale
        rope_cfg.collision_group = 2  # string self-collides only
        rope_cfg.has_shape_collision = True
        rope_cfg.has_particle_collision = False
        rope_cfg.mu = 0.4
        rope_cfg.ke = 1.0e4
        rope_cfg.kd = 1.0e1
        rope_cfg.gap = 0.0  # only real touches contact; the packed turns keep a thread of clearance

        # Initial pose: the free run from the hand to the coil's peel point,
        # then the wound coil inward to the knot, all from the same LUT the
        # parking kernel uses so the build pose and the parked pose agree.
        p0 = np.array([offset_x, 0.0, float(start[2])])
        a0 = np.array([0.0, 0.0, float(self.anchor[2])])
        axis0 = np.array([0.0, 1.0, 0.0])
        u_hat = (a0 - p0) / np.linalg.norm(a0 - p0)
        e0 = np.cross(axis0, u_hat)
        e0 /= np.linalg.norm(e0)
        n0 = np.cross(e0, axis0)
        n0 /= np.linalg.norm(n0)
        c1 = -e0  # side = +1 at build
        grid = np.linspace(0.0, self.lut_arc, self.lut_n)
        theta_peel = np.interp(wound0, grid, lut_theta)

        def coil_point(t):
            r_i = np.interp(t, grid, lut_r)
            y_i = np.interp(t, grid, lut_y)
            theta = theta_peel - np.interp(t, grid, lut_theta)
            return p0 + r_i * (c1 * math.cos(theta) - n0 * math.sin(theta)) + y_i * axis0

        pos_peel = coil_point(wound0)
        n_free = max(2, int(np.linalg.norm(pos_peel - a0) / 0.003))
        dense = [a0 + (pos_peel - a0) * (i / n_free) for i in range(n_free)]
        n_coil = 1600
        dense += [coil_point(wound0 * (1.0 - i / n_coil)) for i in range(n_coil + 1)]

        seg = np.array(dense)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))])
        self.num_segments = int(round(arc[-1] / seg_length))
        pts = []
        for i in range(self.num_segments + 1):
            s = arc[-1] * i / self.num_segments
            pts.append(wp.vec3(*(np.interp(s, arc, seg[:, k]) for k in range(3))))
        self.seg_length = float(arc[-1]) / self.num_segments

        quats = newton.utils.create_parallel_transport_cable_quaternions(pts)
        rod_bodies, rod_joints = builder.add_rod(
            positions=pts,
            quaternions=quats,
            radius=rope_radius,
            cfg=rope_cfg,
            stretch_stiffness=5.0e4,
            stretch_damping=2.0,
            bend_stiffness=1.0e-5,
            bend_damping=1.0e-5,
            wrap_in_articulation=False,
            color=(0.93, 0.91, 0.86),
            label="string",
            body_frame_origin="com",
        )
        self.rope_bodies = [int(b) for b in rod_bodies]
        self.rope_start = self.rope_bodies[0]

        # Adjacent segments are auto-filtered by the cable joints; also filter
        # the small window of near-neighbors that packed turns bring within a
        # capsule diameter, so construction contacts do not jitter the solve.
        reach = 2.0 * rope_radius + 0.0005
        window = max(1, int(reach / self.seg_length) + 2)
        for first in range(len(self.rope_bodies)):
            for second in self.rope_bodies[first + 1 : min(first + 1 + window, len(self.rope_bodies))]:
                for sa in builder.body_shapes.get(self.rope_bodies[first], []):
                    for sb in builder.body_shapes.get(second, []):
                        builder.add_shape_collision_filter_pair(int(sa), int(sb))

        first_half = 0.5 * float(wp.length(pts[1] - pts[0]))
        hand_joint = builder.add_joint_ball(
            parent=-1,
            child=self.rope_bodies[0],
            parent_xform=wp.transform(self.anchor, wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, -first_half), wp.quat_identity()),
            label="hand_anchor",
        )
        builder.add_articulation(sorted([hand_joint, *rod_joints]), label="string_articulation")

        builder.add_ground_plane()
        builder.color()

        sim_device = wp.get_device(args.device) if args and args.device else None
        self.model = builder.finalize(device=sim_device)

        # SAP broad phase for the hundreds of coil capsules; sized rigid-contact
        # buffers with frame-to-frame matching so VBD can warm-start the string's
        # self-contacts (the shipped self-colliding-rope recipe, see slinky.py).
        pipeline = newton.CollisionPipeline(
            self.model, broad_phase="sap", contact_matching="latest", rigid_contact_max=20000
        )
        self.contacts = self.model.contacts(collision_pipeline=pipeline)

        self.solver = newton.solvers.SolverVBD(
            self.model,
            iterations=self.sim_iterations,
            rigid_contact_history=True,
            rigid_body_contact_buffer_size=256,
        )

        # Coil geometry lookup for the parking kernel, on the sim device.
        self.lut_r = wp.array(lut_r, dtype=wp.float32, device=self.model.device)
        self.lut_y = wp.array(lut_y, dtype=wp.float32, device=self.model.device)
        self.lut_theta = wp.array(lut_theta, dtype=wp.float32, device=self.model.device)

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        self.mass = float(self.model.body_mass.numpy()[self.yoyo_body])
        self.wheel_q_next = wp.zeros(1, dtype=wp.transform, device=self.model.device)
        self.wheel_qd_next = wp.zeros(1, dtype=wp.spatial_vector, device=self.model.device)
        self.i_spin = float(self.model.body_inertia.numpy()[self.yoyo_body][1, 1])
        self.i_trans = float(self.model.body_inertia.numpy()[self.yoyo_body][0, 0])

        # [signed wound length, running peak tension]
        self.string_state = wp.array([wound0, 0.0], dtype=wp.float32, device=self.model.device)
        # [attach point, (tension, stretch, coil radius)]
        self.string_vis = wp.zeros(2, dtype=wp.vec3, device=self.model.device)
        # Physics ledger: [work by applied forces on the wheel, cumulative
        # rub+drag loss, slack time, vertical tension impulse]. Released
        # from rest, so the initial energy is purely potential.
        self.ledger = wp.zeros(4, dtype=wp.float32, device=self.model.device)
        self.energy0 = self.mass * 9.81 * float(start[2])

        # Story tracking for the tests.
        self.history = []

        self.viewer.set_model(self.model)
        # Off-center grabs on a body spinning at hundreds of rad/s would
        # inject torque chaos; keep mouse picks translational.
        self.viewer.set_picking_linear_only_bodies([self.yoyo_body, *self.rope_bodies])
        self.viewer.set_camera(pos=wp.vec3(0.55, -1.05, 0.82), pitch=-3.0, yaw=117.6)

        self.capture()

    def capture(self):
        if self.solver.device.is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        # Contacts only matter for hand bumps and mouse-pick abuse; once a
        # frame is plenty and saves a third of the step cost.
        self.model.collide(self.state_0, self.contacts)
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()

            wp.launch(
                string_force,
                dim=1,
                inputs=[
                    self.state_0.body_q,
                    self.state_0.body_qd,
                    self.yoyo_body,
                    self.anchor,
                    self.string_length,
                    self.axle_radius,
                    self.coil_coeff,
                    self.stiffness_ea,
                    self.stiffness_max,
                    self.string_damping,
                    self.tension_max,
                    self.string_rub,
                    self.spin_drag,
                    self.sim_dt,
                    self.string_state,
                    self.string_vis,
                    self.ledger,
                    self.state_0.body_f,
                ],
                device=self.model.device,
            )

            self.viewer.apply_forces(self.state_0)

            wp.launch(
                integrate_wheel,
                dim=1,
                inputs=[
                    self.state_0.body_q,
                    self.state_0.body_qd,
                    self.state_0.body_f,
                    self.yoyo_body,
                    self.mass,
                    self.i_spin,
                    self.i_trans,
                    -9.81,
                    self.sim_dt,
                    self.wheel_q_next,
                    self.wheel_qd_next,
                    self.ledger,
                ],
                device=self.model.device,
            )

            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)

            wp.launch(
                apply_wheel,
                dim=1,
                inputs=[
                    self.yoyo_body,
                    self.wheel_q_next,
                    self.wheel_qd_next,
                    self.state_1.body_q,
                    self.state_1.body_qd,
                ],
                device=self.model.device,
            )

            wp.launch(
                wind_update,
                dim=1,
                inputs=[
                    self.state_1.body_q,
                    self.state_1.body_qd,
                    self.yoyo_body,
                    self.axle_radius,
                    self.coil_coeff,
                    self.string_length,
                    self.min_free,
                    self.sim_dt,
                    self.string_state,
                ],
                device=self.model.device,
            )
            wp.launch(
                park_wound_string,
                dim=self.num_segments,
                inputs=[
                    self.yoyo_body,
                    self.rope_start,
                    self.num_segments,
                    self.seg_length,
                    self.string_length,
                    self.anchor,
                    self.lut_r,
                    self.lut_y,
                    self.lut_theta,
                    self.lut_n,
                    self.lut_inv_dt,
                    self.string_state,
                    self.state_1.body_q,
                    self.state_1.body_qd,
                ],
                device=self.model.device,
            )

            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    def gui(self, ui):
        """Live physics telemetry: the same ledger the tests audit."""
        body_q = self.state_0.body_q.numpy()
        body_qd = self.state_0.body_qd.numpy()
        state = self.string_state.numpy()
        vis = self.string_vis.numpy()
        ledger = self.ledger.numpy()

        qx, qy, qz, qw = body_q[self.yoyo_body, 3:7]
        axis = np.array([2.0 * (qx * qy - qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz + qw * qx)])
        spin = float(np.dot(body_qd[self.yoyo_body, 3:6], axis))
        wound, tension = float(state[0]), float(vis[1][0])
        weight = self.mass * 9.81
        e_mech = self._wheel_energy(body_q, body_qd, spin)
        closure = e_mech - self.energy0 - float(ledger[0])

        ui.text(f"drop below hand: {float(self.anchor[2]) - float(body_q[self.yoyo_body, 2]):.3f} m")
        ui.text(f"spin: {spin * 60.0 / (2.0 * math.pi):+.0f} rpm  (axis tilt z {axis[2]:+.2f})")
        ui.text(f"string: {tension / weight:5.2f} mg tension, {self.string_length - abs(wound):.2f} m free")
        ui.text(f"coil: {float(vis[1][2]) * 1e3:.1f} mm radius, wound {'cw' if wound < 0.0 else 'ccw'}")
        ui.text(f"energy: {100.0 * e_mech / self.energy0:.0f}% kept, rub+drag {float(ledger[1]) * 1e3:.0f} mJ")
        ui.text(f"ledger closure: {closure * 1e3:+.1f} mJ (0 = books balance)")
        ui.text(f"slack: {float(ledger[2]):.2f} s of {self.sim_time:.2f} s")

    def _reference_drop(self):
        """Integrate the textbook model: inextensible string, rolling on the
        coil's outer radius, v = omega * r(w), w_dot = -v.

        With coil buildup, r varies, so the exact (energy-conserving) form
        carries the gear-down term: differentiating E = m v^2 (1 + k) / 2
        with k(w) = I / (m r(w)^2) gives
        v_dot = (g + v^2 k'(w) / 2) / (1 + k); the k' term is the extra
        tension that brakes the body as the last wraps gear it down.
        """
        gravity = 9.81
        dt = 1.0e-4
        v, w = 0.0, self.string_length - 0.06
        t, drop, v_max = 0.0, 0.0, 0.0
        while w > 0.0 and t < 10.0:
            r_sq = self.axle_radius**2 + w * self.coil_coeff
            k = self.i_spin / (self.mass * r_sq)
            dk_dw = -self.i_spin * self.coil_coeff / (self.mass * r_sq * r_sq)
            v += (gravity + 0.5 * v * v * dk_dw) / (1.0 + k) * dt
            drop += v * dt
            w -= v * dt
            t += dt
            v_max = max(v_max, v)
        return t, drop, v_max, v / self.axle_radius

    def _check_state(self):
        if self.state_0.body_q is None or self.state_0.body_qd is None:
            raise RuntimeError("Body state is not available.")

        body_q = self.state_0.body_q.numpy()
        body_qd = self.state_0.body_qd.numpy()

        assert np.isfinite(body_q).all(), "Non-finite positions"
        assert np.isfinite(body_qd).all(), "Non-finite velocities"
        assert float(body_q[self.yoyo_body, 2]) > 0.2, "The yo-yo fell below its string"
        return body_q, body_qd

    def _string_stiffness(self, wound):
        """Host-side mirror of the kernel's free-length spring stiffness."""
        free = self.string_length - abs(wound)
        return min(self.stiffness_ea / max(free, 0.05), self.stiffness_max)

    def _wheel_energy(self, body_q, body_qd, spin):
        """Wheel mechanical energy: potential + translational + rotational."""
        vel = body_qd[self.yoyo_body, 0:3]
        omega = body_qd[self.yoyo_body, 3:6]
        omega_perp_sq = max(float(np.dot(omega, omega)) - spin * spin, 0.0)
        return (
            self.mass * 9.81 * float(body_q[self.yoyo_body, 2])
            + 0.5 * self.mass * float(np.dot(vel, vel))
            + 0.5 * self.i_spin * spin * spin
            + 0.5 * self.i_trans * omega_perp_sq
        )

    def test_post_step(self):
        body_q, body_qd = self._check_state()

        qx, qy, qz, qw = body_q[self.yoyo_body, 3:7]
        # Body Y (the spin axis) in world coordinates.
        axis = np.array([2.0 * (qx * qy - qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz + qw * qx)])
        spin = float(np.dot(body_qd[self.yoyo_body, 3:6], axis))
        state = self.string_state.numpy()
        vis = self.string_vis.numpy()
        ledger = self.ledger.numpy()
        stretch = float(vis[1][1])
        e_elastic = 0.5 * self._string_stiffness(float(state[0])) * max(stretch, 0.0) ** 2
        self.history.append(
            (
                self.sim_time,
                float(body_q[self.yoyo_body, 2]),
                float(body_qd[self.yoyo_body, 2]),
                spin,
                float(state[0]),
                float(vis[1][2]),
                float(vis[1][0]),
                float(state[1]),
                float(axis[2]),
                self._wheel_energy(body_q, body_qd, spin),
                e_elastic,
                float(ledger[0]),
                float(ledger[1]),
                float(ledger[2]),
                float(ledger[3]),
            )
        )
        state[1] = 0.0  # re-arm the per-frame tension peak
        self.string_state.assign(state)

        # The simulated string must stay a connected chain: consecutive
        # free segments never separate by more than a stretched segment.
        rope = body_q[self.rope_bodies, 0:3]
        gaps = np.linalg.norm(np.diff(rope, axis=0), axis=1)
        assert gaps.max() < 3.0 * self.seg_length, f"The string chain broke (gap {gaps.max():.3f} m)"

    def test_final(self):
        self._check_state()

        if self.sim_time < 14.5:
            return

        hist = np.array(self.history)
        t, z, spin = hist[:, 0], hist[:, 1], hist[:, 3]
        wound, r_out, tension, tension_peak, axis_z = hist[:, 4], hist[:, 5], hist[:, 6], hist[:, 7], hist[:, 8]
        vz = hist[:, 2]
        e_mech, e_elastic = hist[:, 9], hist[:, 10]
        w_ext, d_spin, slack_t, j_z = hist[:, 11], hist[:, 12], hist[:, 13], hist[:, 14]
        anchor_z = float(self.anchor[2])
        weight = self.mass * 9.81

        t_ref, drop_ref, v_ref, spin_ref = self._reference_drop()

        # --- the physics ledger: no hidden energy or momentum ------------
        # The books are audited before the story: what "simulation only,
        # no hacks" means in numbers is that the wheel's accounts balance
        # through the string alone.
        e_drop = weight * self.string_length

        # Energy honesty: mechanical energy may change only by the work the
        # applied forces actually did (gravity is inside e_mech).
        closure = np.abs(e_mech - self.energy0 - w_ext)
        assert closure.max() < 0.01 * e_drop, (
            f"Energy books do not balance (residual {closure.max() * 1e3:.1f} mJ): something pumps the wheel"
        )

        # Momentum honesty: the recorded tension impulse and gravity must
        # account for the wheel's vertical momentum at every frame.
        momentum = np.abs(self.mass * vz - (j_z - weight * t))
        assert momentum.max() < 0.03 * self.mass * v_ref, (
            f"Momentum books do not balance (residual {momentum.max() * 1e3:.1f} mN s)"
        )

        # The bounce decay must have a recorded physical source: real
        # losses (rub, drag, catch damping) accumulate in the ledger.
        d_string = -w_ext - e_elastic - d_spin
        assert d_string[-1] + d_spin[-1] > 0.3 * e_drop, "No dissipation: the bounce decay has no physical source"

        # String passivity: the string stores (elastic) or dissipates --
        # it must never create energy.
        assert d_string.min() > -0.02 * e_drop, (
            f"The string created {-d_string.min() * 1e3:.1f} mJ: a non-passive force element"
        )

        # A real yo-yo's string is engaged almost the whole ride; slack
        # only flickers around the turnarounds and apexes.
        assert slack_t[-1] < 0.2 * t[-1], f"String slack {slack_t[-1] / t[-1]:.0%} of the time: not riding taut"

        # Bounces: find bottoms (deep local minima) and the apexes between.
        low = z < anchor_z - (self.string_length - 0.06)
        bottoms = []
        for i in np.flatnonzero(low):
            if not bottoms or t[i] - t[bottoms[-1]] > 0.5:
                bottoms.append(i)
            elif z[i] < z[bottoms[-1]]:
                bottoms[-1] = i
        assert len(bottoms) >= 3, f"Only {len(bottoms)} descents in {t[-1]:.1f} s: it is not yo-yoing"

        # The flywheel drop: it must reach (nearly) the end of the string,
        # on the textbook schedule -- far slower than free fall.
        z_min = float(z[bottoms[0]])
        t_bottom = float(t[bottoms[0]])
        assert abs(z_min - (anchor_z - self.string_length)) < 0.05, f"Wrong drop depth (z_min {z_min:.3f})"
        assert abs(t_bottom - t_ref) < 0.25 * t_ref, f"Descent took {t_bottom:.2f} s, textbook {t_ref:.2f} s"
        t_freefall = math.sqrt(2.0 * drop_ref / 9.81)
        assert t_bottom > 1.6 * t_freefall, "Descent as fast as free fall: the string is not spinning the body"
        v_peak = float(-vz[t < t_bottom + 0.1].min())
        assert 0.65 * v_ref < v_peak < 1.35 * v_ref, f"Bottom speed {v_peak:.2f} m/s, textbook {v_ref:.2f} m/s"

        # Rolling on the string: v = r_out * omega while taut and winding.
        mid = (t > 0.3 * t_ref) & (t < 0.8 * t_ref)
        rolling = np.abs(np.abs(vz[mid]) - r_out[mid] * np.abs(spin[mid])) / np.abs(vz[mid])
        assert np.median(rolling) < 0.12, f"Rolling constraint violated (median residual {np.median(rolling):.2f})"

        # Cruise tension mg*k/(1+k) < mg; spike at the turnaround.
        cruise = np.median(tension[mid]) / weight
        assert 0.55 < cruise < 1.05, f"Cruise tension {cruise:.2f} mg, expected k/(1+k) below 1 mg"
        assert tension_peak.max() > 5.0 * weight, "No tension spike: the turnaround jerk is missing"

        # Spin peaks near the bottom, geared down onto the bare axle.
        spin_peak = float(np.abs(spin).max())
        assert 0.6 * spin_ref < spin_peak < 1.35 * spin_ref, (
            f"Peak spin {spin_peak:.0f} rad/s, textbook {spin_ref:.0f} rad/s (coil buildup wrong?)"
        )

        # The climb: the spin rewinds the string and carries the body up.
        apex_1 = float(z[bottoms[0] : bottoms[1]].max())
        apex_2 = float(z[bottoms[1] : bottoms[2]].max())
        z_start = float(z[0])
        recovery = (apex_1 - z_min) / (z_start - z_min)
        assert 0.4 < recovery < 1.01, f"First return recovered {recovery:.0%} of the drop"
        assert apex_2 < apex_1 - 0.005, "Bounces are not decaying"

        # The tied-string signature: spin never reverses within a bounce,
        # and the second descent spins the opposite way (opposite wrap).
        first_cycle = spin[(t > 0.2) & (t < t[bottoms[0]] + 0.5 * (t[bottoms[1]] - t[bottoms[0]]))]
        fast = first_cycle[np.abs(first_cycle) > 20.0]
        assert (fast > 0.0).all() or (fast < 0.0).all(), "Spin reversed mid-bounce"
        near_second_bottom = spin[np.abs(t - t[bottoms[1]]) < 0.1]
        assert np.sign(np.median(near_second_bottom)) == -np.sign(np.median(fast)), (
            "Second descent should spin the opposite way (wrap chirality alternates)"
        )
        assert np.sign(np.median(wound[: bottoms[0]])) != np.sign(np.median(wound[bottoms[0] : bottoms[1]])), (
            "Wound-length sign should flip at the turnaround"
        )

        # Gyroscopic stability holds the spin axis horizontal while fast.
        early = t < 5.0
        assert np.abs(axis_z[early]).max() < 0.35, "Spin axis tilted: gyroscopic stabilization failed"

        # The climb is a rolling phase too, and the gearing de-spins the
        # wheel exactly at the apex (all energy back in height).
        apex_idx = bottoms[0] + int(np.argmax(z[bottoms[0] : bottoms[1]]))
        t_apex = float(t[apex_idx])
        up = (t > t_bottom + 0.2 * (t_apex - t_bottom)) & (t < t_bottom + 0.8 * (t_apex - t_bottom))
        rolling_up = np.abs(np.abs(vz[up]) - r_out[up] * np.abs(spin[up])) / np.maximum(np.abs(vz[up]), 1.0e-6)
        assert np.median(rolling_up) < 0.12, f"Climb is not rolling (median residual {np.median(rolling_up):.2f})"
        spin_peak_1 = float(np.abs(spin[:apex_idx]).max())
        assert abs(float(spin[apex_idx])) < 0.2 * spin_peak_1, (
            f"Still spinning {spin[apex_idx]:.0f} rad/s at the apex: winding is not geared to height"
        )


if __name__ == "__main__":
    viewer, args = newton.examples.init()
    # A light sim steps far faster than real time; cap the interactive loop
    # at the sim frame rate so the choreography plays at true speed.
    if getattr(args, "render_fps", None) is None and args.viewer == "gl":
        args.render_fps = 60
    newton.examples.run(Example(viewer, args), args)
