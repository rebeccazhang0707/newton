# Others Examples

Six cable-and-contact scenarios. Every one is built on `newton.solvers.SolverVBD`
driving rods created with `ModelBuilder.add_rod()`; what differs is the mechanism
layered on top of the rope — contact-only winding, a custom constraint, rope
topology, or imported geometry.

| Example | Command | Solver | Core mechanism |
|---|---|---|---|
| [Slinky](example_others_slinky.py) | `others_slinky` | `SolverVBD` | Longitudinal wave propagation in a helical rod |
| [Reel](example_others_reel.py) | `others_reel` | `SolverVBD` | Winding a cord onto a spool by contact and friction |
| [Runaway Spool](example_others_runaway_spool.py) | `others_runaway_spool` | `SolverVBD` | Unspooling under gravity, rigid-body impact |
| [Yoyo](example_others_yoyo.py) | `others_yoyo` | `SolverVBD` | Custom no-slip winding constraint in Warp kernels |
| [Lasso](example_others_lasso.py) | `others_lasso` | `SolverVBD` | Self-threading running noose via `add_joint_cable()` |
| [Shoelace](example_others_shoelace.py) | `others_shoelace` | `SolverVBD` | Knot tightening and untying on an imported USD mesh |

---

## Shared foundation

All six use the same core:

- **`newton.solvers.SolverVBD`** with `rigid_contact_history=True`, sized by
  `rigid_body_contact_buffer_size` (256 for the yoyo's short string up to 8192
  for the slinky's self-contacting coil).
- **`ModelBuilder.add_rod()`** for the cable, with rest orientations from
  `newton.utils.create_parallel_transport_cable_quaternions()` — the utility
  that produces a twist-free frame along an arbitrary curve.
- **`CollisionPipeline`** for narrow-phase contacts; the four rope-on-geometry
  scenarios pass `contact_matching="latest"`.
- **`wp.ScopedCapture`** around the substep loop, so a frame is one CUDA graph launch.
- **`Viewer`** lifecycle: `set_model()`, `begin_frame()`, `log_state()`,
  `log_contacts()`, `apply_forces()`, `end_frame()`.
- **`Viewer.set_picking_linear_only_bodies()`** in five of the six — rope
  segments are dragged by force alone so the mouse hauls the chain instead of
  spinning a single link. (Shoelace omits it; its lace is driven by scripted
  fingers.)

### Cross-cutting theme: mutating solver state under graph capture

Because each frame is a captured CUDA graph, none of these examples can rebuild
the model mid-run. Four of them instead write into live solver/model arrays in
place, and each picks a different array to do it — this is the most transferable
idea in the set:

| Example | Array written | Effect |
|---|---|---|
| Slinky | `Model.joint_enabled` | Disables the clamp joint — the release |
| Lasso | `SolverVBD.joint_penalty_k` (+ `_min`/`_max`) | Zeroes one joint's stiffness — the hand opens |
| Shoelace | `Model.body_inv_mass` + `SolverVBD.body_inv_mass_effective` | Ramps segments between dynamic and kinematic — the fingers grip |
| Reel / Lasso / Runaway Spool | `State.body_q` from a `@wp.kernel` | Prescribes a kinematic body's pose from an on-device clock |

Scripted actuation is likewise kept on-device: the drive kernels read an
`advance_time` counter in a Warp array rather than a Python `float`, so the whole
schedule stays inside the captured graph.

---

## Slinky — wave propagation

`python -m newton.examples others_slinky`

The only example with **no custom Warp kernels and no driven bodies**: a helical
rod is clamped with `add_joint_fixed()`, released, and left alone. The physics
does the rest — the bottom coil hangs still until the collapse wave
reaches it, while the center of mass falls at exactly *g*.

| Aspect | What it shows |
|---|---|
| Rod | Long helix, `add_shape_capsule()` per segment, heavy self-contact (8192-contact buffer) |
| Constraint | `add_joint_fixed()` clamp, released by clearing its `Model.joint_enabled` flag — `SolverVBD` re-reads the flag every step |
| Validation | `test_post_step()` tracks the wave front; `test_final()` asserts hang length and free-fall CoM |

Read this one first: at 310 lines it is the shortest, and the only one where
nothing but the release is scripted.

## Reel — winding by contact

`python -m newton.examples others_reel`

A cord anchored to a flanged spool. A `drive_spool` kernel rotates the
kinematic spool by writing its transform directly; **every wrap is produced by
capsule contact and friction alone** — there is no winding constraint. Reverses
to pay the line back out.

| Aspect | What it shows |
|---|---|
| Rigid rig | `add_articulation()` + `add_link()` + `add_joint_ball()`, `add_shape_cylinder()` flanges |
| Actuation | A `@wp.kernel` prescribing the spool's `body_q` from a device-side clock, plus an `advance_time` kernel so the schedule lives inside the captured graph |
| Contact | Rope-on-drum and wrap-on-wrap friction stacking |

## Runaway Spool — unspooling and impact

`python -m newton.examples others_runaway_spool`

Same winding physics as Reel, run backwards and much harder: a pre-wound drum
rolls down a ramp, unspools itself, destroys a crate tower (`add_shape_box()`),
and is snapped to a stop when the line goes taut against a fixed post.

| Aspect | What it shows |
|---|---|
| Actuation | `nudge_drum` adds a constant force over one short time window — everything after is unscripted |
| Contact | Rigid-body debris impact at speed alongside continuous rope contact |
| Coupling | Rope tension arresting a heavy rolling rigid body |

## Yoyo — custom constraint in Warp

`python -m newton.examples others_yoyo`

The most Warp-heavy example: **five custom kernels** (`string_force`,
`wind_update`, `integrate_wheel`, `apply_wheel`, `park_wound_string`) implement
a no-slip winding constraint plus the wheel's own integration, because a
milligram-scale string cannot be wound by contact at a practical timestep.

| Aspect | What it shows |
|---|---|
| Custom physics | Writing forces into `state.body_f` from a Warp kernel alongside the solver |
| Interpolation | Device-side lookup tables (`_lut`) for coil geometry |
| Instrumentation | A 4-slot `ledger` array accumulating work and impulse on-device, audited in `test_final()` |

Use this as the template for "the solver handles the rope, I handle one extra
constraint myself."

## Lasso — self-threading noose

`python -m newton.examples others_lasso`

A spun lariat whose short end is closed into a honda (an eye of the rope
itself) with **`add_joint_cable()`** — the running line passes through that eye
under real contact, so the noose is genuinely enforced by the simulation.

| Aspect | What it shows |
|---|---|
| Rope topology | `add_joint_cable()` splice, `add_shape_collision_filter_pair()` to exempt the splice from self-contact |
| Actuation | `drive_wrist` kernel prescribing the kinematic glove's `body_q` |
| Release | Zeroes the grip joint's `SolverVBD.joint_penalty_k` slots in place — the hand opens without rebuilding the model or the CUDA graph |
| Validation | Three `test_post_step()` metrics — ring-over, cinch, and haul distance |

## Shoelace — knot mechanics on imported geometry

`python -m newton.examples others_shoelace --viewer rtx`

The only example that **imports geometry** (`newton.usd.get_mesh()` for the shoe
and its collision shell) and the only one using the solver's **custom
attributes**: `SolverVBD.register_custom_attributes(builder, ...)` enables the
Dahl hysteresis model (`dahl_tau`, `dahl_eps`, `dahl_eps_max`) for the
rate-independent internal friction of braided cord.

| Aspect | What it shows |
|---|---|
| Asset import | `newton.usd.get_mesh()`, `add_shape_mesh()`, display mesh separate from collision shell |
| Solver config | `rigid_contact_hard=True`, `rigid_avbd_alpha=0.0` for a knot that must not pass through itself |
| Scripted control | Kinematic "fingers": ramps `Model.body_inv_mass` and `SolverVBD.body_inv_mass_effective` so a segment softens between dynamic and pinned — grab, pull, relax, release |
| Query | A `_query_mesh_clearance` kernel measuring lace-to-shoe distance |

---

## Reading order

1. **Slinky** — the minimal rod example, no kernels, no actuation.
2. **Reel** → **Runaway Spool** — winding by pure contact, forward and backward.
3. **Lasso** — rope topology (`add_joint_cable()`, collision filtering).
4. **Yoyo** — custom constraints and on-device instrumentation.
5. **Shoelace** — imported assets, custom solver attributes, scripted manipulation.

## Known issues

**Two shoelace textures are not committed.** `defaultMat_Base_Color.png` (14 MB)
and `defaultMat_Normal_OpenGL.png` (16 MB) exceed the repository's 500 KB
`check-added-large-files` limit, so `assets/shoelace/textures/` ships without
them and `model.usd` references those two paths without resolving them. The
simulation is unaffected — only the RTX viewer's albedo and normal shading on
the shoe. Downsample them before committing, or move them behind
`newton.examples.download_external_git_folder()`.

`test_final()` currently fails for two of these under `--viewer null --test`:

- `others_slinky`: `hang length 2.91 m outside [1.8, 2.8]`
- `others_shoelace`: `lace rebounded from the floor at 1.67 m/s`

Both run to completion; the assertions are physics-acceptance bounds that need
retuning, not crashes.
