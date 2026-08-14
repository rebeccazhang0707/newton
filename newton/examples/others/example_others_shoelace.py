# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Shoelace
#
# A real shoe with a freshly tied -- but loose -- shoelace knot (the lace
# curve is authored in its knotted pose). Two scripted "fingers" grab the bow
# loops and pull them outward to cinch the knot tight, then let go and let
# gravity settle the result, exactly like tightening your laces. Once the
# bow has come to rest, the fingers return and UNTIE it the way bows are
# meant to be untied: one lace end is pulled out sideways (its bight feeds
# back through the wrap, leaving a slip knot), then the other, and the lace
# ends up loose across the throat with the tails draped down the shoe.
#
# The only scripted element is the finger motion: grab, pull, give back a
# little, let go. Everything else is plain simulation with one constant
# material -- the lace's rest shape is a straight untwisted cord (braided
# nylon has no knot memory; the authored knotted curve is just the initial
# configuration), and the knot holds by contact and friction alone.
#
# The section of the lace threaded through the eyelets is pinned (it stands in
# for the eyelet-held lacing); the visible shoe (model.usd) is display-only
# while an invisible simplified shell (collider.usd) handles all lace-shoe
# contact.
#
# Command: python -m newton.examples others_shoelace --viewer rtx
#
###########################################################################

from __future__ import annotations

import os

import numpy as np
import warp as wp
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

import newton
import newton.examples
import newton.usd

COLLIDER_ASSET = newton.examples.get_asset(os.path.join("shoelace", "collider.usd"))
CURVE_ASSET = newton.examples.get_asset(os.path.join("shoelace", "curve.usd"))
MODEL_ASSET = newton.examples.get_asset(os.path.join("shoelace", "model.usd"))

# Simulation cadence.
FPS = 60
SIM_SUBSTEPS = 10
SIM_ITERATIONS = 24

# Lace material (SI units; radius comes from the curve.usd width attribute).
CABLE_DENSITY = 1150.0  # nylon 6/6; the 3 mm cord weighs about 8 g/m
STRETCH_STIFFNESS = 1.0e7
STRETCH_DAMPING = 2.0e2
# A braid bends by yarn slip and cross-section flattening, not as a solid
# nylon cylinder. Use a small fraction of that solid-cylinder upper bound;
# Dahl hysteresis below supplies the braid's rate-independent internal loss.
BEND_STIFFNESS = 0.50
BEND_DAMPING = 0.45  # rate-dependent loss; tames the freed tail's whip-crack, whose rolling
# arrival otherwise flicks floor segments upward past the 0.8 m/s budget in the worst chaos
# draws
# Braided cord has rate-independent inter-yarn hysteresis. SolverVBD's Dahl cable model
# supplies that physical bending friction without changing the rod's rest pose or velocities.
DAHL_MAX_STRAIN = 0.20  # [rad] maximum persistent bend strain
DAHL_DECAY = 0.35  # [rad] curvature travel over which the hysteretic stress evolves

# Contact model.
GRAVITY = -9.81
CONTACT_GAP = 1.0e-4
CONTACT_KE = 1.0e6  # a ~50 mg segment with stiffer contact buzzes visibly at the wrap (contact
# frequency far beyond the substep rate); 1e6 is dead still and the wrap strands do not pass through
CONTACT_KD = 0.0
GROUND_CONTACT_KD = 30.0  # paired normal damping suppresses restitution without destabilizing hard contact
LACE_MU = 0.7  # lace-on-lace: braided nylon grips itself; this is what holds the knot
SHOE_MU = 0.2  # lace-on-shoe: slick enough not to capstan-lock over the collar
GROUND_MU = 0.8  # lace-on-floor: rubbery sole territory; the landed tail must not skate
COLLISION_GROUP = 1

# Tightening schedule [s]: settle, grab both bow loops, pull outward to
# cinch the knot, hold, release, and let gravity finish the job.
SETTLE_END = 0.6  # authored pose settles
TIGHTEN_END = 2.6  # loops pulled outward
RELEASE_TIME = 3.1  # grips let go after a short hold

# Bow-loop grab regions (point ranges on the authored knotted curve) and pull.
LOOP_GRAB_LEFT = (53, 58)
LOOP_GRAB_RIGHT = (392, 397)
PULL_DISTANCE = 0.028  # how far each loop is drawn outward [m]
PULL_LIFT = 0.006  # slight upward component so the loops clear the throat [m]

# Untie schedule [s]: once the tightened bow has rested, pull one lace end out
# sideways to unravel its bight, then the other -- a bow unties by its tails.
UNTIE_FIRST_START = 4.0
UNTIE_FIRST_END = 6.2
UNTIE_SECOND_START = 6.7
UNTIE_SECOND_END = 8.9
UNTIE_SETTLE = 1.4  # post-untie drape
TAIL_GRAB_FIRST = (446, 450)  # first pulled end (point range)
TAIL_GRAB_SECOND = (0, 4)  # second pulled end
# Lace kept slack so the kinematic pull can never draw the chain bar-taut
# against the pinned lacing (an overdraw stores huge stretch that whips the
# tail ballistically on release). The first pull runs closer to its budget:
# it must send its bight fully through the wrap for the knot to release.
UNTIE_RESERVE_FIRST = 0.02  # the first draw must send its bight fully through the wrap at
# peak: at 0.045 the apex rode only 60 mm up the wrap and sprang back still threaded
UNTIE_RESERVE_SECOND = 0.055

UNTIE_HOLD = 0.3  # [s] fingertip stays at the end of each pull before releasing
UNTIE_RELAX = 0.6  # [s] duration of the hand's tension-releasing return
UNTIE_RELAX_DISTANCE = 0.06  # [m] slack returned before the fingertip opens
LOOP_RELAX = 0.4  # [s] the loop grips also relax before opening, like the tail grips
LOOP_RELAX_DISTANCE = 0.012  # [m] otherwise the chain's stored draw residual recoils as a snap
GRIP_CLOSE = 0.15  # [s] the fingers close before the hand moves: flipping a resting segment
# kinematic in one substep dumps the whole joint correction on the free tip stub beyond the
# pinch, which flicks at ~3 m/s; ramping the inverse mass while the drive waits closes softly


# Invisible "foot" capsule filling the collar opening -- the shoe is worn
# while its laces are tightened. Axis along the shoe, top just below the
# collar rim: released loops rest on the tongue instead of pouring into an
# empty shoe.
FOOT_CENTER = (-0.010, 0.075, 0.080)
FOOT_RADIUS = 0.025
FOOT_HALF_LENGTH = 0.05

# Median sRGB of the two lace UV rectangles at the bottom of the backup albedo.
CABLE_COLOR = (112.0 / 255.0, 65.0 / 255.0, 39.0 / 255.0)
SHOE_COLOR = (0.62, 0.55, 0.5)
EYELET_COLOR = (0.20, 0.125, 0.03)  # dark bronze tint multiplied by the eyelets' gold albedo
EYELET_ROUGHNESS = 0.40
EYELET_METALLIC = 0.45

# Curve telemetry around each tail pickup. The local neighborhood follows the
# kinematic fingertip by design; motion outside it exposes a tension impulse
# transmitted into the rest of the lace (the visible "pop").
PICKUP_TELEMETRY_DURATION = 0.35  # a pickup shock is impulsive; a longer window overlaps the
# OTHER tail's scheduled drop (7.9 s falls inside a 0.75 s window from the 7.5 s pickup) and
# attributes that fall to the pickup
PICKUP_TELEMETRY_NEIGHBORS = 8
PICKUP_REMOTE_SPEED_LIMIT = 1.0
PICKUP_REMOTE_ACCEL_LIMIT = 45.0

# Centers of the circular metallic islands authored in defaultMat_Metallic.png.
# Newton currently imports only scalar Preview Surface metalness/roughness, so
# split these triangles into their own render mesh to preserve the atlas intent.
EYELET_UV_DISKS = np.asarray(
    (
        (0.7047619, 0.9787546),
        (0.0312576, 0.4885226),
        (0.0769231, 0.4885226),
        (0.0312576, 0.4518926),
        (0.0219780, 0.2731380),
        (0.0632479, 0.2411477),
        (0.5581197, 0.2415140),
        (0.0219780, 0.2319902),
        (0.5992674, 0.2319902),
        (0.5076923, 0.0304029),
    )
)
EYELET_UV_RADIUS = 0.0159951

# Initial camera: high three-quarter view from the shoe's front-right, framing
# the whole shoe with room for the pulled lace ends on either side.
CAMERA_PITCH = -32.0
CAMERA_YAW = 135.0
CAMERA_DISTANCE = 1.05  # camera distance as a multiple of the scene bounds diagonal
CAMERA_TARGET_LIFT = 0.01  # aim slightly above the collider center, toward the lace action


def _world_points(prim: Usd.Prim) -> np.ndarray:
    points = np.asarray(UsdGeom.PointBased(prim).GetPointsAttr().Get(), dtype=np.float64)
    xform = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)).reshape(4, 4)
    return (np.c_[points, np.ones(len(points))] @ xform)[:, :3]


def _load_usd_mesh(path: str, prim_path: str) -> tuple[np.ndarray, np.ndarray]:
    """World-space vertices and triangle indices (fan-triangulated) of a USD mesh.

    Honors the mesh ``orientation`` attribute and mirroring transforms: a
    leftHanded mesh (or a negative-determinant xform) must have its winding
    flipped, or the collider ends up inside-out and its contact normals push
    the lace through the shoe instead of away from it.
    """
    stage = Usd.Stage.Open(path)
    prim = stage.GetPrimAtPath(prim_path)
    if not prim:
        raise ValueError(f"Missing prim {prim_path} in {path}")
    world = _world_points(prim)
    mesh = UsdGeom.Mesh(prim)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
    left_handed = mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
    xform = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)).reshape(4, 4)
    mirrored = np.linalg.det(xform[:3, :3]) < 0.0
    flip = left_handed != mirrored
    tris = []
    offset = 0
    for count in counts:
        for k in range(1, count - 1):
            a, b, c = indices[offset], indices[offset + k], indices[offset + k + 1]
            tris.append((a, c, b) if flip else (a, b, c))
        offset += count
    return world.astype(np.float32), np.asarray(tris, dtype=np.int32).reshape(-1)


def _load_usd_curve(path: str, prim_path: str) -> tuple[np.ndarray, float]:
    """World-space centerline points and rod radius (half the authored width)."""
    stage = Usd.Stage.Open(path)
    prim = stage.GetPrimAtPath(prim_path)
    if not prim:
        raise ValueError(f"Missing prim {prim_path} in {path}")
    world = _world_points(prim)
    curves = UsdGeom.BasisCurves(prim)
    counts = list(curves.GetCurveVertexCountsAttr().Get())
    if len(counts) != 1 or counts[0] != len(world):
        raise ValueError(f"Expected a single curve in {path}, got counts {counts}")
    widths = curves.GetWidthsAttr().Get()
    if not widths:
        raise ValueError(f"Curve in {path} has no widths attribute")
    return world, 0.5 * float(min(widths))


def _load_usd_visual_mesh(path: str, prim_path: str) -> tuple[newton.Mesh, newton.Mesh]:
    """Textured shoe and metallic eyelet display meshes.

    :func:`newton.usd.get_mesh` splits UV seams and resolves the preview
    material's diffuse texture. Its texture-driven metallic and roughness
    inputs are not imported yet, so the authored metallic UV islands are
    separated and assigned the corresponding scalar material properties.
    """
    stage = Usd.Stage.Open(path)
    prim = stage.GetPrimAtPath(prim_path)
    if not prim:
        raise ValueError(f"Missing prim {prim_path} in {path}")
    mesh = newton.usd.get_mesh(prim, load_normals=True, load_uvs=True)
    xform = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)).reshape(4, 4)
    if not np.allclose(xform, np.eye(4)):
        world = (np.c_[mesh.vertices, np.ones(len(mesh.vertices))] @ xform)[:, :3]
        mesh = newton.Mesh(
            world,
            mesh.indices,
            normals=mesh.normals,
            uvs=mesh.uvs,
            texture=mesh.texture,
            compute_inertia=False,
        )
    triangles = mesh.indices.reshape(-1, 3)
    uv_centers = mesh.uvs[triangles].mean(axis=1)
    eyelet_mask = (
        np.sum((uv_centers[:, None, :] - EYELET_UV_DISKS[None, :, :]) ** 2, axis=2).min(axis=1) < EYELET_UV_RADIUS**2
    )
    if not eyelet_mask.any() or eyelet_mask.all():
        raise ValueError("Could not separate the eyelet UV islands from the shoe mesh")

    common = {
        "vertices": mesh.vertices,
        "normals": mesh.normals,
        "uvs": mesh.uvs,
        "texture": mesh.texture,
        "compute_inertia": False,
    }
    shoe = newton.Mesh(indices=triangles[~eyelet_mask].reshape(-1), **common)
    eyelets = newton.Mesh(
        indices=triangles[eyelet_mask].reshape(-1),
        roughness=EYELET_ROUGHNESS,
        metallic=EYELET_METALLIC,
        **common,
    )
    return shoe, eyelets


def _configure_rtx_scene(viewer, shoe_face_count: int, eyelet_face_count: int) -> None:
    """Complete the USD look-dev data that the RTX viewer does not import yet."""
    if type(viewer).__name__ != "ViewerRTX" or not hasattr(viewer, "stage"):
        return

    shoe_prim = None
    eyelet_prim = None
    for prim in viewer.stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        face_count = len(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get() or [])
        if face_count == shoe_face_count:
            shoe_prim = prim
        elif face_count == eyelet_face_count:
            eyelet_prim = prim

    if shoe_prim is None or eyelet_prim is None:
        raise RuntimeError("Could not identify the RTX shoe and eyelet render meshes")

    # The UV importer duplicates vertices at every triangle. Catmull-Clark on
    # that topology subdivides isolated triangles and leaves a visibly faceted
    # surface. Polygonal interpolation uses the model's authored vertex normals
    # instead, preserving its deliberate hard edges and smooth leather panels.
    UsdGeom.Mesh(shoe_prim).GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    UsdGeom.Mesh(eyelet_prim).GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)

    eyelet_material = UsdShade.MaterialBindingAPI(eyelet_prim).ComputeBoundMaterial()[0]
    surface = UsdShade.Shader(viewer.stage.GetPrimAtPath(eyelet_material.GetPath().AppendChild("PreviewSurface")))
    texture = UsdShade.Shader(viewer.stage.GetPrimAtPath(eyelet_material.GetPath().AppendChild("DiffuseTexture")))
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(EYELET_METALLIC)
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(EYELET_ROUGHNESS)
    texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*EYELET_COLOR, 1.0))

    # Supplement the viewer's intentionally subdued default rig. A broad dome
    # reveals the dark shoe and a warm key/cool fill make the bronze response
    # legible without flattening contact shadows.
    lights = UsdGeom.Xform.Define(viewer.stage, "/root/ShoelaceLights")
    lights.ClearXformOpOrder()
    dome = UsdLux.DomeLight.Define(viewer.stage, "/root/ShoelaceLights/Ambient")
    dome.GetColorAttr().Set(Gf.Vec3f(0.55, 0.65, 0.80))
    dome.GetIntensityAttr().Set(250.0)
    key = UsdLux.DistantLight.Define(viewer.stage, "/root/ShoelaceLights/Key")
    key.GetColorAttr().Set(Gf.Vec3f(1.0, 0.88, 0.68))
    key.GetIntensityAttr().Set(1800.0)
    key.GetAngleAttr().Set(5.0)
    key_xform = UsdGeom.Xformable(key)
    key_xform.ClearXformOpOrder()
    key_xform.AddRotateXYZOp().Set(Gf.Vec3f(-35.0, 25.0, -20.0))
    fill_xform = UsdGeom.Xform.Define(viewer.stage, "/root/ShoelaceLights/Fill")
    fill_xform.ClearXformOpOrder()
    fill_xform.AddTranslateOp().Set(Gf.Vec3d(0.35, -0.25, 0.55))
    fill = UsdLux.SphereLight.Define(viewer.stage, "/root/ShoelaceLights/Fill/Light")
    fill.GetColorAttr().Set(Gf.Vec3f(0.55, 0.72, 1.0))
    fill.GetIntensityAttr().Set(2500.0)
    fill.GetRadiusAttr().Set(0.15)


def _captured_segments(centerline: np.ndarray, radius: float, verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Mask of rod segments held by the shoe's lacing (the eyelet-held span).

    The collision shoe is a thin closed shell; the lace never enters its
    volume but runs through surface grooves across the lacing region. Every
    segment there rests within about a lace radius of the shell, so the held
    span is the contiguous range of segments in near contact with the collider
    in the authored pose. The loose bow can also brush the collar, so the
    search is confined between the grab ranges: loops and tails lie outside
    them by definition. The held segments are pinned: they stand in for the
    eyelet-held lacing, which does not move while the bow is tightened.
    """
    mids = 0.5 * (centerline[:-1] + centerline[1:])
    mesh = wp.Mesh(
        points=wp.array(verts, dtype=wp.vec3),
        indices=wp.array(tris, dtype=wp.int32),
        support_winding_number=True,
    )
    points_wp = wp.array(mids.astype(np.float32), dtype=wp.vec3)
    dist_wp = wp.zeros(len(mids), dtype=wp.float32)
    sign_wp = wp.zeros(len(mids), dtype=wp.float32)
    wp.launch(_query_mesh_clearance, dim=len(mids), inputs=[mesh.id, points_wp, dist_wp, sign_wp])
    near = np.where(dist_wp.numpy() < 2.0 * radius)[0]
    near = near[(near > LOOP_GRAB_LEFT[1]) & (near < LOOP_GRAB_RIGHT[0])]
    if len(near) < 2:
        raise ValueError("Lace does not appear to be threaded through the collision shoe")
    captured = np.zeros(len(mids), dtype=bool)
    captured[near.min() : near.max() + 1] = True
    return captured


@wp.kernel
def _query_mesh_clearance(
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    dist: wp.array[wp.float32],
    sign: wp.array[wp.float32],
):
    tid = wp.tid()
    query = wp.mesh_query_point_sign_winding_number(mesh_id, points[tid], 10.0)
    closest = wp.mesh_eval_position(mesh_id, query.face, query.u, query.v)
    dist[tid] = wp.length(points[tid] - closest)
    sign[tid] = query.sign


def _neighbor_filter_window(points: np.ndarray, radius: float) -> int:
    """Number of adjacent capsules that overlap purely by construction."""
    minimum_length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).min())
    contact_reach = 2.0 * radius + CONTACT_GAP
    return max(1, int(np.floor(contact_reach / minimum_length + 1.0e-9)) + 1)


def _segment_axes(quaternions: np.ndarray) -> np.ndarray:
    """World-space local-Z axes for xyzw quaternions."""
    z = np.zeros((len(quaternions), 3), dtype=quaternions.dtype)
    z[:, 2] = 1.0
    twice_cross = 2.0 * np.cross(quaternions[:, :3], z)
    return z + quaternions[:, 3, None] * twice_cross + np.cross(quaternions[:, :3], twice_cross)


def _filter_rod_neighbors(builder: newton.ModelBuilder, bodies: list[int], window: int) -> None:
    for first, first_body in enumerate(bodies):
        for second_body in bodies[first + 1 : min(first + 1 + window, len(bodies))]:
            for first_shape in builder.body_shapes.get(first_body, []):
                for second_shape in builder.body_shapes.get(second_body, []):
                    builder.add_shape_collision_filter_pair(int(first_shape), int(second_shape))


@wp.kernel
def _drive_moves(
    grab_bodies: wp.array[wp.int32],
    move_t0: wp.array[wp.float32],
    move_t1: wp.array[wp.float32],
    key_offset: wp.array[wp.int32],
    key_count: wp.array[wp.int32],
    key_times: wp.array[wp.float32],
    key_positions: wp.array[wp.vec3],
    start_positions: wp.array[wp.vec3],
    start_rotations: wp.array[wp.quat],
    lift_bulge: wp.array[wp.float32],
    elapsed: wp.array[wp.float32],
    substep_offset: float,
    body_q0: wp.array[wp.transform],
    body_q1: wp.array[wp.transform],
):
    tid = wp.tid()
    time = elapsed[0] + substep_offset
    t0 = move_t0[tid]
    if time < t0 or time > move_t1[tid]:
        return
    # Piecewise smoothstep through (t0, grab position), (key_1) ... (key_n).
    prev_t = t0
    prev_p = start_positions[tid]
    position = prev_p
    offset = key_offset[tid]
    for k in range(key_count[tid]):
        kt = key_times[offset + k]
        kp = key_positions[offset + k]
        if time <= kt:
            u = wp.clamp((time - prev_t) / wp.max(kt - prev_t, 1.0e-6), 0.0, 1.0)
            smooth = u * u * (3.0 - 2.0 * u)
            position = prev_p + smooth * (kp - prev_p)
            if k == 0:
                # First leg: arc up over the collar instead of cutting straight
                # across from wherever the lace was picked up.
                position += wp.vec3(0.0, 0.0, lift_bulge[tid] * wp.sin(3.14159265 * u))
            break
        prev_t = kt
        prev_p = kp
        position = kp
    xform = wp.transform(position, start_rotations[tid])
    body = grab_bodies[tid]
    body_q0[body] = xform
    body_q1[body] = xform


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.frame_dt = 1.0 / FPS
        self.sim_dt = self.frame_dt / SIM_SUBSTEPS
        self.sim_time = 0.0

        self.centerline, self.cable_radius = _load_usd_curve(CURVE_ASSET, "/World/Curve")
        collider_verts, collider_tris = _load_usd_mesh(COLLIDER_ASSET, "/World/Collider")
        visual_mesh, eyelet_mesh = _load_usd_visual_mesh(MODEL_ASSET, "/World/Model")
        captured = _captured_segments(self.centerline, self.cable_radius, collider_verts, collider_tris)
        held = np.where(captured)[0]
        self.first_pin = int(held.min())
        self.last_pin = int(held.max())
        self._collar_top_z = float(collider_verts[:, 2].max())

        self._seg_half = 0.5 * np.linalg.norm(np.diff(self.centerline, axis=0), axis=1)
        self.max_free_speed = 0.0
        self.max_joint_gap = 0.0
        self.max_floor_impact_speed = 0.0
        self.max_floor_rebound_speed = 0.0
        self.pickup_remote_peak_speed = np.zeros(2, dtype=np.float64)
        self.pickup_remote_peak_accel = np.zeros(2, dtype=np.float64)
        self.pickup_remote_peak_segment = np.full(2, -1, dtype=np.int32)
        self.pickup_remote_peak_time = np.zeros(2, dtype=np.float64)
        self._previous_curve_velocity = None
        self._free_telemetry_mask = np.ones(len(self._seg_half), dtype=bool)
        self._free_telemetry_mask[self.first_pin : self.last_pin + 1] = False
        for lo, hi in (LOOP_GRAB_LEFT, LOOP_GRAB_RIGHT, TAIL_GRAB_FIRST, TAIL_GRAB_SECOND):
            self._free_telemetry_mask[min((lo + hi) // 2, len(self._seg_half) - 1)] = False
        self._pickup_telemetry_masks = []
        for _lo, _hi in (TAIL_GRAB_FIRST, TAIL_GRAB_SECOND):
            mask = self._free_telemetry_mask.copy()
            for other_lo, other_hi in (TAIL_GRAB_FIRST, TAIL_GRAB_SECOND):
                other = min((other_lo + other_hi) // 2, len(self._seg_half) - 1)
                mask[max(0, other - PICKUP_TELEMETRY_NEIGHBORS) : other + PICKUP_TELEMETRY_NEIGHBORS + 1] = False
            self._pickup_telemetry_masks.append(mask)

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=GRAVITY)
        newton.solvers.SolverVBD.register_custom_attributes(builder, dahl_defaults_enabled=False)
        builder.rigid_gap = CONTACT_GAP
        builder.default_shape_cfg.ke = CONTACT_KE
        builder.default_shape_cfg.kd = CONTACT_KD
        builder.default_shape_cfg.mu = SHOE_MU

        shoe_body = builder.add_link(mass=0.0, is_kinematic=True, label="shoe")
        collider_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0,
            collision_group=COLLISION_GROUP,
            has_shape_collision=True,
            has_particle_collision=False,
            is_visible=False,
            ke=CONTACT_KE,
            kd=CONTACT_KD,
            mu=SHOE_MU,
            gap=CONTACT_GAP,
        )
        collider_mesh = newton.Mesh(collider_verts, collider_tris, compute_inertia=False)
        collider_shape = builder.add_shape_mesh(shoe_body, mesh=collider_mesh, cfg=collider_cfg, label="shoe_collider")
        visual_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0,
            has_shape_collision=False,
            has_particle_collision=False,
        )
        # A textured mesh must stay white: the shader multiplies color by texture.
        shoe_color = (1.0, 1.0, 1.0) if visual_mesh.texture is not None else SHOE_COLOR
        builder.add_shape_mesh(shoe_body, mesh=visual_mesh, cfg=visual_cfg, color=shoe_color, label="shoe_visual")
        builder.add_shape_mesh(
            shoe_body,
            mesh=eyelet_mesh,
            cfg=visual_cfg,
            color=EYELET_COLOR,
            label="shoe_eyelets",
        )
        builder.add_shape_capsule(
            shoe_body,
            xform=wp.transform(
                wp.vec3(*FOOT_CENTER), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -0.5 * float(np.pi))
            ),
            radius=FOOT_RADIUS,
            half_height=FOOT_HALF_LENGTH,
            cfg=collider_cfg,
            label="foot",
        )
        ground_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0,
            ke=CONTACT_KE,
            kd=GROUND_CONTACT_KD,
            mu=GROUND_MU,
            gap=CONTACT_GAP,
        )
        builder.add_ground_plane(cfg=ground_cfg)

        cable_cfg = newton.ModelBuilder.ShapeConfig(
            density=CABLE_DENSITY,
            collision_group=COLLISION_GROUP,
            has_shape_collision=True,
            has_particle_collision=False,
            ke=CONTACT_KE,
            kd=CONTACT_KD,
            mu=LACE_MU,
            gap=CONTACT_GAP,
        )
        positions = [wp.vec3(*point) for point in self.centerline]
        quaternions = newton.utils.create_parallel_transport_cable_quaternions(positions)
        # Build in the authored knotted pose; the structural rest orientation is
        # replaced with the straight-cord reference after the states are created.
        self.cable_bodies, self.cable_joints = builder.add_rod(
            positions=positions,
            quaternions=quaternions,
            radius=self.cable_radius,
            cfg=cable_cfg,
            stretch_stiffness=STRETCH_STIFFNESS,
            stretch_damping=STRETCH_DAMPING,
            bend_stiffness=BEND_STIFFNESS,
            bend_damping=BEND_DAMPING,
            label="shoelace",
            color=CABLE_COLOR,
            body_frame_origin="com",
        )
        # Pin the eyelet-held span and drop its collision against the shoe it
        # is embedded in (the simplified collider has no eyelet holes).
        for seg in range(self.first_pin, self.last_pin + 1):
            body = self.cable_bodies[seg]
            builder.body_mass[body] = 0.0
            builder.body_inv_mass[body] = 0.0
            builder.body_inertia[body] = wp.mat33()
            builder.body_inv_inertia[body] = wp.mat33()
            for shape in builder.body_shapes.get(body, []):
                builder.add_shape_collision_filter_pair(int(shape), int(collider_shape))

        _filter_rod_neighbors(builder, self.cable_bodies, _neighbor_filter_window(self.centerline, self.cable_radius))

        # Scripted "fingers": each move temporarily turns its grab segment
        # kinematic and steers it along waypoints -- a rigid grip, like fingers.
        self.moves = self._build_tighten_moves() + self._build_untie_moves()
        self.move_state = [0] * len(self.moves)
        self.guided_duration = UNTIE_SECOND_END + UNTIE_HOLD + UNTIE_RELAX + UNTIE_SETTLE

        builder.color()
        self.model = builder.finalize()
        dahl_eps = np.zeros(self.model.joint_count, dtype=np.float32)
        dahl_tau = np.zeros(self.model.joint_count, dtype=np.float32)
        dahl_eps[self.cable_joints] = DAHL_MAX_STRAIN
        dahl_tau[self.cable_joints] = DAHL_DECAY
        self.model.vbd.dahl_eps_max.assign(dahl_eps)
        self.model.vbd.dahl_tau.assign(dahl_tau)
        self.collision_pipeline = newton.CollisionPipeline(self.model, contact_matching="latest")
        self.contacts = self.model.contacts(collision_pipeline=self.collision_pipeline)
        self.solver = newton.solvers.SolverVBD(
            self.model,
            iterations=SIM_ITERATIONS,
            rigid_contact_hard=True,
            rigid_avbd_alpha=0.0,
            rigid_body_contact_buffer_size=int(args.contact_buffer),
            rigid_contact_history=True,
        )
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        device = self.model.device
        self._orig_inv_mass = self.model.body_inv_mass.numpy().copy()
        self._orig_inv_inertia = self.model.body_inv_inertia.numpy().copy()

        # Flatten the move table for the driver kernel.
        key_times, key_positions, key_offsets, key_counts = [], [], [], []
        for move in self.moves:
            key_offsets.append(len(key_times))
            key_counts.append(len(move["keys"]) + 1)
            # Reserved slot: filled at grab time with a point straight above the
            # pickup, so every move lifts clear of the shoe before traveling.
            key_times.append(move["t0"] + GRIP_CLOSE + 0.35 * (move["keys"][0][0] - move["t0"] - GRIP_CLOSE))
            key_positions.append(wp.vec3())
            for t, p in move["keys"]:
                key_times.append(t)
                key_positions.append(wp.vec3(*p))
        self.key_offsets = key_offsets
        self.move_bodies_wp = wp.array(
            [self.cable_bodies[m["segment"]] for m in self.moves], dtype=wp.int32, device=device
        )
        self.move_t0_wp = wp.array([m["t0"] + GRIP_CLOSE for m in self.moves], dtype=wp.float32, device=device)
        self.move_t1_wp = wp.array([m["keys"][-1][0] for m in self.moves], dtype=wp.float32, device=device)
        self.key_offset_wp = wp.array(key_offsets, dtype=wp.int32, device=device)
        self.key_count_wp = wp.array(key_counts, dtype=wp.int32, device=device)
        self.key_times_wp = wp.array(key_times, dtype=wp.float32, device=device)
        self.key_positions_wp = wp.array(key_positions, dtype=wp.vec3, device=device)
        self.start_positions_wp = wp.zeros(len(self.moves), dtype=wp.vec3, device=device)
        self.start_rotations_wp = wp.array([wp.quat_identity()] * len(self.moves), dtype=wp.quat, device=device)
        self.lift_bulge_wp = wp.zeros(len(self.moves), dtype=wp.float32, device=device)
        # The lace's rest shape is a straight, untwisted cord: braided nylon
        # has no knot memory, and the authored knotted curve is only the
        # initial configuration. Collapse every joint's relative rest rotation
        # to identity (SolverVBD reads the bend rest from model.body_q each
        # step; the states above were created from the true build pose, so
        # this touches only the rest reference). From here on the knot holds
        # by contact and friction alone, like a real lace.
        rest = self.model.body_q.numpy()
        rest[np.asarray(self.cable_bodies), 3:7] = rest[self.cable_bodies[0], 3:7]
        self.model.body_q.assign(rest)
        self.elapsed_wp = wp.zeros(1, dtype=wp.float32, device=device)

        self.model.collide(self.state_0, self.contacts)
        self.viewer.set_model(self.model)
        _configure_rtx_scene(self.viewer, len(visual_mesh.indices) // 3, len(eyelet_mesh.indices) // 3)
        self._configure_camera(collider_verts)

        self.graph = None
        self.capture()

    def _build_tighten_moves(self) -> list[dict]:
        """Two fingers grab the bow loops and draw them apart to cinch the knot.

        Each grip takes the middle of its authored grab range and pulls it
        across the shoe (the x axis; the shoe runs along y) with a toeward
        bias and a slight lift so the loops clear the throat. The bias keeps
        the released loops resting on the lacing: a loop that overhangs the
        collar's mouth corner pours into the shoe once let go, and its weight
        then drags lace through the slack wrap.
        """
        mids = 0.5 * (self.centerline[:-1] + self.centerline[1:])
        knot = 0.5 * (mids[self.first_pin] + mids[self.last_pin])
        moves = []
        for lo, hi in (LOOP_GRAB_LEFT, LOOP_GRAB_RIGHT):
            grab = (lo + hi) // 2
            side = 1.0 if mids[grab][0] >= knot[0] else -1.0
            outward = np.array((side, -0.35, 0.0))
            outward /= np.linalg.norm(outward)
            target = mids[grab] + PULL_DISTANCE * outward + np.array((0.0, 0.0, PULL_LIFT))
            moves.append(
                {
                    "segment": int(grab),
                    "t0": SETTLE_END,
                    "keys": [
                        (TIGHTEN_END, tuple(target)),  # draw the loop outward
                        (RELEASE_TIME - LOOP_RELAX, tuple(target)),  # hold the tension
                        (RELEASE_TIME, tuple(target - LOOP_RELAX_DISTANCE * outward)),  # relax, then open
                    ],
                }
            )
        for move in moves:
            move["keys"] = [(float(t), np.asarray(p, dtype=np.float64)) for t, p in move["keys"]]
        return moves

    def _build_untie_moves(self) -> list[dict]:
        """Pull each lace end out sideways to unravel the knot, one at a time.

        The first pull draws its bight back through the wrap (undoing the
        bow), the second slides the remaining half knot apart. Each draw is
        budgeted from arc length: the free end must never come bar-taut
        against the pinned lacing, because a kinematic grip always wins and
        the stored stretch would whip the tail ballistically on release.
        """
        seg_len = np.linalg.norm(np.diff(self.centerline, axis=0), axis=1)
        mids = 0.5 * (self.centerline[:-1] + self.centerline[1:])
        knot = 0.5 * (mids[self.first_pin] + mids[self.last_pin])
        moves = []
        for (lo, hi), (t0, t1), reserve in (
            (TAIL_GRAB_FIRST, (UNTIE_FIRST_START, UNTIE_FIRST_END), UNTIE_RESERVE_FIRST),
            (TAIL_GRAB_SECOND, (UNTIE_SECOND_START, UNTIE_SECOND_END), UNTIE_RESERVE_SECOND),
        ):
            grab = min((lo + hi) // 2, len(mids) - 1)
            if grab > self.last_pin:
                arc = float(seg_len[self.last_pin + 1 : grab].sum())
            else:
                arc = float(seg_len[grab + 1 : self.first_pin].sum())
            reach = max(arc - reserve, 0.05)
            side = 1.0 if mids[grab][0] >= knot[0] else -1.0
            outward = np.array((side, -0.35, 0.15))
            outward /= np.linalg.norm(outward)
            target = knot + reach * outward
            moves.append(
                {
                    "segment": int(grab),
                    "t0": float(t0),
                    "keys": [
                        (float(t1), np.asarray(target, dtype=np.float64)),
                        (float(t1 + UNTIE_HOLD), np.asarray(target, dtype=np.float64)),
                        (
                            float(t1 + UNTIE_HOLD + UNTIE_RELAX),
                            np.asarray(target - UNTIE_RELAX_DISTANCE * outward, dtype=np.float64),
                        ),
                    ],
                }
            )
        return moves

    def _configure_camera(self, collider_verts: np.ndarray) -> None:
        bounds_min = collider_verts.min(axis=0)
        bounds_max = collider_verts.max(axis=0)
        target = 0.5 * (bounds_min + bounds_max) + np.array((0.0, 0.0, CAMERA_TARGET_LIFT))
        diagonal = float(np.linalg.norm(bounds_max - bounds_min))
        pitch, yaw = CAMERA_PITCH, CAMERA_YAW
        front = np.array(
            [
                np.cos(np.deg2rad(yaw)) * np.cos(np.deg2rad(pitch)),
                np.sin(np.deg2rad(yaw)) * np.cos(np.deg2rad(pitch)),
                np.sin(np.deg2rad(pitch)),
            ]
        )
        self.viewer.set_camera(pos=wp.vec3(*(target - CAMERA_DISTANCE * diagonal * front)), pitch=pitch, yaw=yaw)
        camera = getattr(self.viewer, "camera", None)
        if camera is not None:
            camera.set_pivot(tuple(target))
        gui = getattr(self.viewer, "gui", None)
        if gui is not None and hasattr(gui, "_cam_speed"):
            gui._cam_speed = 0.5 * diagonal
            gui._cam_vel.fill(0.0)

    def _set_grabbed(self, body: int, grabbed: bool, closing: float = 1.0) -> None:
        """Set a lace segment's grip; ``closing`` in [0, 1] scales the hold.

        While the fingers close (see ``GRIP_CLOSE``) the segment's inverse
        mass blends toward kinematic and the position drive has not started
        yet, so the joint stiffening around the pinch engages smoothly.
        """
        inv_mass = self.model.body_inv_mass.numpy()
        inv_inertia = self.model.body_inv_inertia.numpy()
        remain = (1.0 - closing) if grabbed else 1.0
        inv_mass[body] = self._orig_inv_mass[body] * remain
        inv_inertia[body] = self._orig_inv_inertia[body] * remain
        self.model.body_inv_mass.assign(inv_mass)
        self.model.body_inv_inertia.assign(inv_inertia)
        self.solver.body_inv_mass_effective.assign(inv_mass)
        self.solver.body_inv_inertia_effective.assign(inv_inertia)

    def _update_drive(self) -> None:
        elapsed = float(np.clip(self.sim_time, 0.0, self.guided_duration))
        self.elapsed_wp.fill_(elapsed)

        body_q = None
        for index, move in enumerate(self.moves):
            body = self.cable_bodies[move["segment"]]
            if self.move_state[index] == 0 and elapsed >= move["t0"]:
                if body_q is None:
                    body_q = self.state_0.body_q.numpy()
                starts = self.start_positions_wp.numpy()
                starts[index] = body_q[body, :3]
                self.start_positions_wp.assign(starts)
                rotations = self.start_rotations_wp.numpy()
                rotations[index] = body_q[body, 3:7]
                self.start_rotations_wp.assign(rotations)
                keys = self.key_positions_wp.numpy()
                base = self.key_offsets[index]
                grab_pos = body_q[body, :3]
                keys[base] = (grab_pos[0], grab_pos[1], max(grab_pos[2] + 0.01, self._collar_top_z + 0.015))
                self.key_positions_wp.assign(keys)
                self._set_grabbed(body, True, closing=0.0)
                self.move_state[index] = 1
            elif self.move_state[index] == 1:
                if elapsed >= move["keys"][-1][0]:
                    self._set_grabbed(body, False)
                    self.move_state[index] = 2
                elif elapsed - move["t0"] <= GRIP_CLOSE + self.frame_dt:
                    u = float(np.clip((elapsed - move["t0"]) / GRIP_CLOSE, 0.0, 1.0))
                    self._set_grabbed(body, True, closing=u * u * (3.0 - 2.0 * u))

    def capture(self) -> None:
        self.graph = None
        if self.solver.device.is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self) -> None:
        for substep in range(SIM_SUBSTEPS):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            wp.launch(
                _drive_moves,
                dim=len(self.moves),
                inputs=[
                    self.move_bodies_wp,
                    self.move_t0_wp,
                    self.move_t1_wp,
                    self.key_offset_wp,
                    self.key_count_wp,
                    self.key_times_wp,
                    self.key_positions_wp,
                    self.start_positions_wp,
                    self.start_rotations_wp,
                    self.lift_bulge_wp,
                    self.elapsed_wp,
                    (substep + 1) * self.sim_dt,
                    self.state_0.body_q,
                    self.state_1.body_q,
                ],
                device=self.model.device,
            )
            self.model.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self) -> None:
        self._update_drive()
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt

    def render(self) -> None:
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    def test_post_step(self) -> None:
        body_q = self.state_0.body_q.numpy()
        if not np.isfinite(body_q).all():
            raise AssertionError(f"non-finite body transform at t={self.sim_time:.3f}")
        lace_q = body_q[self.cable_bodies]
        curve_velocity = self.state_0.body_qd.numpy()[self.cable_bodies, :3]
        speed = np.linalg.norm(curve_velocity, axis=1)
        self.max_free_speed = max(self.max_free_speed, float(speed[self._free_telemetry_mask].max()))
        if self._previous_curve_velocity is not None:
            acceleration = np.linalg.norm((curve_velocity - self._previous_curve_velocity) / self.frame_dt, axis=1)
            for pickup, start in enumerate((UNTIE_FIRST_START, UNTIE_SECOND_START)):
                if start <= self.sim_time <= start + PICKUP_TELEMETRY_DURATION:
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
        axes = _segment_axes(lace_q[:, 3:7])
        left = lace_q[:-1, :3] + axes[:-1] * self._seg_half[:-1, None]
        right = lace_q[1:, :3] - axes[1:] * self._seg_half[1:, None]
        self.max_joint_gap = max(self.max_joint_gap, float(np.linalg.norm(left - right, axis=1).max()))
        if self.sim_time >= UNTIE_FIRST_END + UNTIE_HOLD + UNTIE_RELAX:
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
        # The lace must stay in the scene: nothing through the floor, nothing
        # flung away from the shoe.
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
        if float(self.pickup_remote_peak_speed.max()) > PICKUP_REMOTE_SPEED_LIMIT:
            raise AssertionError(
                "tail pickup popped the remote curve: "
                f"peak speeds={self.pickup_remote_peak_speed.round(3).tolist()} m/s at "
                f"segments={self.pickup_remote_peak_segment.tolist()}"
            )
        if float(self.pickup_remote_peak_accel.max()) > PICKUP_REMOTE_ACCEL_LIMIT:
            raise AssertionError(
                "tail pickup shocked the remote curve: "
                f"peak accelerations={self.pickup_remote_peak_accel.round(1).tolist()} m/s^2"
            )
        # The run must end UNTIED. Two independent signatures, thresholds set
        # from sampled runs: (a) the second bight actually left the wrap --
        # its apex material point (mid of LOOP_GRAB_LEFT) ends 66-74 mm from
        # the knot when extracted but stays at ~37 mm when the pull jams
        # (tip/tail positions are landing luck; the apex is not); (b) the
        # throat is no longer piled with wrapped lace (tied ~94 free segments
        # sit within 25 mm, a jammed bight ~54+, untied 31-50).
        knot = 0.5 * (positions[self.first_pin] + positions[self.last_pin])
        apex = positions[(LOOP_GRAB_LEFT[0] + LOOP_GRAB_LEFT[1]) // 2]
        reach = float(np.linalg.norm(apex - knot))
        if reach < 0.052:
            raise AssertionError(f"second bight never left the wrap: apex {reach * 1000:.0f} mm from knot")
        free_positions = np.r_[positions[: self.first_pin], positions[self.last_pin + 1 :]]
        near = int((np.linalg.norm(free_positions - knot, axis=1) < 0.025).sum())
        if near > 65:
            raise AssertionError(f"knot still tied: {near} free segments within 25 mm of the throat")
        # No free lace poured into the shoe mouth (the collar opening behind
        # the throat): a loop released with heelward overhang slumps in.
        free = np.r_[positions[: self.first_pin], positions[self.last_pin + 1 :]]
        in_mouth = (np.abs(free[:, 0]) < 0.03) & (free[:, 1] > 0.0) & (free[:, 1] < 0.12) & (free[:, 2] < 0.08)
        if in_mouth.any():
            raise AssertionError(f"{int(in_mouth.sum())} lace segments slumped into the shoe mouth")

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument("--contact-buffer", type=int, default=256, help="Per-body VBD rigid-contact capacity.")
        # Cover the whole schedule and the final drape.
        parser.set_defaults(num_frames=690)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
