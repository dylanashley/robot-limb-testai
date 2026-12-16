# limb_control: GUI for the v4 limb

Shows the 8 cameras, drives the motors (single motors and the groups from the commands file), wraps the brain utilities, and keeps the motors inside software position limits.

```bash
pip install pyside6                         # once, in the env that has `brain`
cd robot-limb-testai
python -m limb_control                      # hardware, first limb in limbs/
python -m limb_control --limb v4_limb1
python -m limb_control --fake               # rough simulation for the automated tests only; not this robot
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest limb_control/tests   # (ROS's pytest plugin breaks normal pytest here)
```

## Files
| File | What |
|---|---|
| `brain.yml` | port / brain settings (shared by all limbs) |
| `limb.yml` | speeds, limit margin, slow-down zone, bend limit, current trip, stream rates, per-motor `invert` |
| `limbs/<name>/labels.yml` | MAC → label. Motor labels are `<bottom\|top>_<up\|down\|left\|right>`; a new limb = a new folder with its MACs |
| `limbs/<name>/commands.yml` | motor groups, same format as the brain CLI `commands_file` |
| `limbs/<name>/calibration.json` | saved gap constants (written by *Mark touching*) |
| `limbs/<name>/poses.yml` | saved poses (name → based motor positions), written by the Position tab |

All of these can be edited in the **Files** tab (*Save & reconnect* applies labels/port changes; `limb.yml` and `calibration.json` apply right away). *New limb…* copies the current limb folder.

## Limits
Positions are in encoder units, positive toward the tip.
- `B` = bottom motor position, 0 at the very bottom
- `T` = top motor position, 0 at the very top
- `C` = gap constant per guide

The rules:
- bottom stays at least `margin` above the base
- top stays at least `margin` below the tip
- **`B − T ≤ C − margin`**: the bottom segment's ceiling and the top segment's floor follow each other live
- **bend limit** (a minimum bend radius, see below)

Motors near a limit slow down. A motor at a limit can still move away from it.

### Bend limit
The limb has three sections: base→bottom, bottom→top and top→tip. A section bends when its two opposite guides (up/down or left/right) hold different lengths of guide. Its section lengths are `s1 = B + L_bot`, `s2 = C − B + T`, `s3 = −T + L_top`. `L_bot` / `L_top` (`geometry.bottom_stop_mm` / `top_stop_mm`, also in the Calibrate tab) are the guide lengths still left between the plates when a segment sits on its stop. Measure them: with 0, the end sections count as zero length at the stops, and any bend there shows as hundreds of percent.

```
|s_a − s_b| ≤ (guide_spacing_mm / bend_radius_mm) · (s_a + s_b)/2 + bend_slack
```

- **Units:** the guides are 60 mm apart (from the CAD) and 1 encoder unit is 1 mm of guide, so 1 unit of difference ≈ 0.95° of bend.
- **Longer sections may bend more:** the rule keeps every section's bend radius ≥ `bend_radius_mm` (150 mm to start). The plates touch at the edge at about 43 mm; the guides probably bind before that. Lower the radius step by step while testing.
- **At an end stop:** the section next to it is only `L_bot` / `L_top` long, so it may bend less. With those at 0 it may only bend by `bend_slack` (≈ 1°).
- **A bottom-motor bend is always an S-bend:** moving a bottom motor lengthens one section and shortens the next by the same amount. The guides are fixed at both ends, so the angles of the three sections always add up to `(C_a − C_b) / spacing`: zero when *Mark touching* measured equal gaps.
- **WARN or STOP:** by default the bend limit only **warns** (`bend_stop: false`), through the orange banner, one log line each time a section goes past 100% (repeated only after it drops below 90%), the Shape tab, and the confirm dialog of *Go…*. The toolbar button **Bend limit: WARN / STOP** (also in the Shape and Calibrate tabs) makes it stop the motors like the other limits, for this session. The end-stop and segment-to-segment limits always stop the motors.

## Shape tab
Two side views, one for the up↔down plane and one for the left↔right plane, with the base at the bottom:
- the plates and the two segments, with each segment's position and tilt;
- each section drawn as an arc from its guide lengths, coloured by how much of the bend limit it uses (green < 50%, orange < 90%, red above), with its angle;
- the tip's sideways offset and angle;
- a dashed outline of the target while a position move runs.

The table below the drawing lists every section's length, bend in each plane (% of the limit) and bend radius. *Open in window…* shows the drawing in its own window. Dimensions are in the `geometry:` section of limb.yml.

The drawing uses guide **material** lengths (encoder units × `mm_per_unit`). The guides compress (20 units moved a plate only about 10 mm in place), so real plate distances can be shorter than drawn.

**Basing:** at every power-up, drive each segment against its end stop (allowed while it is not based) and click *Set … = base*. Once per limb, rest the top segment on the bottom one and click *Mark touching*.

**Unsafe mode** turns off all position and bending limits. These stay on: STOP (Esc/Space, latched until *Resume*), the deadman (0.5 s without the GUI refreshing a command), the stale-encoder stop, and the current trip (unless you untick it). If an ESP reboots, its encoder jumps; that segment is un-based automatically.

## Sensor handling (from measurements on the real limb, 2026-12-03)
- About 0.6 s of garbage arrives after connecting (encoder around 1e8, current around 1.1e6). Data is ignored for `sensors.warmup_s`, and impossible values are dropped.
- An encoder jump bigger than `encoder_jump` is accepted only if it persists for `encoder_confirm` readings. It then counts as an ESP reset and un-bases that segment.
- Current sensors idle at about 14 A (an offset). The trip compares against each motor's own idle level (`current_trip_rise_a`). A sensor stuck at a constant value is flagged in the banner (top_right was).
- **Direction check:** if a motor's encoder moves against its command, the motor is blocked until *Clear encoder faults* (or unsafe mode). This caught top_left; bottom_right showed the same fault in a probe.
- **Faulty encoder direction (`unsigned_encoders` in limb.yml):** for listed motors, position = |encoder change| × direction of the last command. top_left and bottom_right are listed: the cameras showed these motors reverse, but their encoders don't report direction. Remove a motor from the list once its encoder wiring is fixed.

## Position commands (Position tab)
These only run when the robot is based: both segments based **and** *Mark touching* done.

Every target is checked against the limits before anything moves, even in unsafe mode. A move may start past a limit (e.g. right after basing, inside the margin) and move back out of it, but never further in. All motors in a move travel at speeds proportional to their distance, so they arrive together and the pose follows a straight line. Because the limits are linear, that line stays inside them. The live limits still apply on top.

| Command | What it does |
|---|---|
| Straighten | the segment's 4 motors go to their average position: no tilt, same place along the limb |
| Spread evenly (middle) | both segments straight, with base→bottom = bottom→top = top→tip (B = C/3, T = −C/3) |
| Bend up/down, left/right | one guide + step, the opposite guide − step (segment stays a rigid plane); *both* = the largest sideways shift of the tip |
| Slide | all 4 motors of the segment by ± step (keeps the shape) |
| step − / + per motor | one motor by the step |
| Targets table → Go… | any pose: fill (from current / a pose / a command), edit, Check, Go (confirmation lists every Δ) |
| Poses | save the current pose by name, load it into the table, go to it, delete |

Moves use the toolbar speed. A move stops on:
- STOP, Abort, or any hold-to-move button;
- un-basing or an encoder fault;
- no progress for `position.stall_s` (the reason is shown);
- the GUI no longer refreshing it.

**Minimum speed (`speed.min`, 0.3):** below about 30% drive the motors stall: they don't move, or they produce encoder errors. So every non-zero drive the app sends is raised to at least `speed.min`. That includes the slider (which can't go lower), position moves, and the slow-down near limits. A motor at a limit still gets exactly 0.

Side effect: a move keeps its exact shape only if the shortest motor move still gets ≥ 30%. With the slider at 60%, a motor going a third as far as the longest one would need 20%. It gets 30%, arrives early, and the pose leaves the straight line on the way (the live limits still guard it). A higher speed keeps the shape. Once a motor is within `position.tolerance` (0.08) of its target it stops for good, so it doesn't hunt back and forth at 30%.

## Currents (Utilities tab)
Every sensor has an offset. Measured idle on 2026-12-13: 14.2–15.0 A per motor, noise about ±0.09 A (std), Σ 115.5 A, while the PSU showed about 0.5 A for the whole arm. The app tracks each sensor's idle reading as its **zero** while the motor is not driven; *Zero current sensors now* sets it immediately.
- **net** = raw − zero. The tiles show net first.
- **Σ net while motors run** is what to compare with the PSU's increase over idle. The PSU idle also includes the ESPs and cameras.
- **Gain:** the scale is whatever the firmware reports. If Σ net disagrees with the PSU, the gain is off too.

## Gamepad (Logitech F710, Controller tab)
The **Controller** tab shows a drawing of the pad with every control labelled, lighting up live as you press it. *Open large guide…* shows it in its own window. The mapping is defined once in `teleop.BINDINGS`, and the guide is built from it.

| Control | Action |
|---|---|
| Left stick | bottom segment bend (stick left = bend left; with **A** held: both segments) |
| Right stick | top segment bend |
| LB / LT | bottom segment slide toward the tip / the base |
| RB / RT | top segment slide toward the tip / the base |
| Stick clicks | straighten bottom / top |
| Y held 1 s | spread evenly (middle) |
| D-pad up / down | speed slider ±10% |
| **Start** | arm (and Resume after STOP); needs the sticks centred and the triggers released |
| **Back** | disarm |
| **B** | **STOP** (works even when disarmed) |

**Arming and feedback:**
- The controller starts **disarmed**, and is disarmed again on STOP, on disconnect, and when the Mode swap is detected.
- **Rumble:** one buzz = armed, two = disarmed, three = arming refused, long = STOP.

**Speed and safety:**
- Stick deflection scales between `speed.min` (30%) and the speed slider.
- Everything goes through the supervisor: limits, the deadman, trips and STOP.

**F710 notes:**
- **The Mode button is invisible to the PC.** It swaps the left stick and the D-pad inside the controller (LED on). Keep the LED off; the app disarms when it notices the swap.
- **The X/D switch** reconnects the controller. On **D** the triggers are on/off; on **X** they are analog.
- **Known gap:** a wireless dropout while a stick is held may keep the last value. Use B, Esc or Space to stop.

**Settings:** `gamepad:` in `limb.yml` (device, deadzone, Y hold time, speed step, per-stick `invert`).
