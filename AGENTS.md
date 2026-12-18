# AGENTS.md: working on robot-hardware as an AI coding agent

This file is the canonical guide for AI agents (Claude Code, Codex, Cursor, …) and is also useful
for humans. `CLAUDE.md` imports it.

## What this repo is

Hardware-as-code for open-source robots. A robot is **Python code (build123d) plus a parameter YAML
file**. Every other artifact is generated, and every design change gets machine-readable feedback:

```
robots/<name>/params.yaml + robot.py + catalog/*.yaml
      │  rhw build <name>
      ▼
build/<name>/  cad/*.step  print/*.stl  meshes/*.stl  <name>.urdf  <name>.xml  scene.xml
               bom.{csv,md,json}  robot.json (viewer)  websim.json  ros2/  isaaclab_cfg.py
               report.json  ← read this
```

## Golden rules

1. **Never hand-edit anything under `build/` or `site/`.** Change `params.yaml`, `robot.py`,
   `catalog/` or `src/rhw/`, then regenerate.
2. **Close the loop.** After a design change, run `rhw build <robot>` (or `rhw check <robot>`) and read
   `build/<robot>/report.json`. A change is not done while a check you affected says `fail`.
3. **Do not weaken a check to make it pass.** You may change the design, or fix a check that is
   demonstrably wrong (and explain why in the commit). Joint limits, clearances and margins come from
   checks. They are not arbitrary.
4. **Never move real hardware on your own.** `rhw hw log` and any command that enables torque on a
   real bus need a human present. Use `--emulate`. Never write emulator results into `catalog/sysid/`
   or `hardware.yaml`. The tools refuse to do this, so do not work around them.
5. **Honesty about verification.** Nothing here has been built yet. Keep `status: UNVERIFIED` and
   `verified: false` unless a human reports a physical measurement. Never invent datasheet values.
   Catalog entries need a `sources` entry and a dated price (`as_of`).
6. **Units.** CAD generators use millimetres. Model poses, URDF and MJCF use SI units (m, kg, rad). Convert
   explicitly (`MM = 1e-3`).
7. **Licensing.** `src/`, `tests/` and `viewer/` are Apache-2.0. `robots/` and `catalog/` are
   CERN-OHL-W-2.0. Docs are CC-BY-4.0. New files are covered by `REUSE.toml` path rules. If you add a
   new top-level directory, add a rule there. `reuse lint` runs in CI.

## Commands

| Goal | Command |
|---|---|
| install | `pip install -e ".[dev]"` |
| full build + checks (~10 s) | `rhw build q1` |
| quick iteration (no STEP, no interference sweep) | `rhw build q1 --fast` |
| strict (exit 1 on fail), as in CI | `rhw check q1` |
| try a parameter without editing files | `rhw build q1 --set leg.shank_length=90` |
| explore a design axis | `rhw sweep q1 leg.thigh_length=80,84,88 --interference` |
| actuator variant | `rhw build q1 --variant xl430` |
| tests | `pytest -q` (`-m "not slow"` skips CAD/sim) |
| lint/format | `ruff check . && ruff format .` |
| browser viewer (+ MuJoCo WASM sim) | `make serve` → http://localhost:8000 |
| RL baseline (CPU, ~1.5 min) | `rhw rl train q1 --iters 80 --directions 24`, `rhw rl eval q1 build/q1/rl/policy.json` |
| PPO (CPU, ~20 min, needs `.[rl]`) | `rhw rl train q1 --algo ppo --steps 3000000 -o build/q1/rl/ppo.json` |
| PPO on a GPU (MuJoCo Warp, needs `.[warp]`) | `rhw rl train q1 --algo ppo --backend warp --nworld 4096 --device cuda:0` |
| policy gate on 10 emulated robots (flat + stress runs) | `rhw run q1 <policy.json> --emulate --seeds 10 --baseline [--record]` |
| turning policy (yaw command) | `rhw rl train q1 --algo ppo --yaw 0.6 ...`, `rhw run q1 <policy.json> --emulate --guided --yaw 0.3` |
| ros2_control plugin on the emulator (ROS 2 Jazzy, workspace built) | `RHW_ROS2=1 pytest -q tests/test_ros2_control.py` (see `integrations/ros2_control/README.md`) |
| tracked robot drive (wheel mode) | `rhw drive c1 --command "spin left" --emulate --guided` |
| rehearse the operator dialogue | `rhw run q1 <policy.json> --emulate --guided [--decline stand]` |
| hardware rehearsal (no hardware) | `rhw sysid demo`, `rhw hw scan q1 --emulate`, `rhw hw imu q1 --emulate` |

## Map

- `src/rhw/model.py` defines the robot description data model (links, joints, printed and purchased parts, collisions). This is the
  single source of truth.
- `src/rhw/build.py` handles CAD → STEP/STL, plus exact B-rep mass properties.
- `src/rhw/export/` holds the URDF, MJCF, BOM, viewer JSON, ROS 2 package, Isaac Lab config and electrical diagram exporters.
  `export/websim.py` writes the tabulated trot and the committed policies for the viewer's in-browser simulation;
  `viewer/sim.js` is the JavaScript port of the controller (keep it in step with `rl/env.py`, `rl/obs.py`, `rl/policy.py`:
  `tests/test_websim.py` compares them).
- `src/rhw/checks.py` holds the design rules: printability, B-rep interference sweep, power budget, BOM, torque, and sim.
- `src/rhw/sim.py` runs the MuJoCo stand and walk tests. `src/rhw/control/` has the analytic leg IK, an open-loop trot and the biped walking pattern.
- `src/rhw/rl/` holds the locomotion RL environment (a residual on the open-loop trot, with domain randomization
  derived from the catalog/sysid), an ARS trainer (linear) and a PPO trainer (MLP, PyTorch for training only).
  `rl/warp_env.py` is the same task batched on MuJoCo Warp (GPU backend; keep it in step with `rl/env.py`,
  `tests/test_warp_env.py` compares them). `rhw.terrain` holds the rough floor and pushes used in training and in
  the gate's stress runs (the push is scaled per robot, `rhw.terrain.standard_push`; milder conditions fail the gate). Policies run with numpy (`rl/policy.py`), are sim-only and UNVERIFIED. A committed policy
  (`robots/<r>/policies/*.json`) must pass the emulator gate; a design change makes `policy.<name>` warn.
- `src/rhw/runtime.py` runs a policy on the servo bus (jig calibration, ramp, 50 Hz loop, tilt stop). It runs on
  the emulator only. On hardware, `rhw.bringup.guided_run` is the only path: an operator confirms each physical
  step (jig, floor, stand, walk; a biped is held on the floor until `release`), and it refuses ungated policies. The same sequence runs on the emulator with
  `EmulatedOperator` (the gate uses it). Never answer its prompts for a person.
- `integrations/ros2_control/rhw_feetech_hardware` is a ros2_control hardware plugin (C++) for the same bus. Its
  `protocol.hpp` is a port of `drivers/feetech.py` (`tests/test_ros2_control.py` compares them byte for byte; keep
  them in step). It is read-only unless launched with `enable_torque:=true i_understand_this_moves_hardware:=true`,
  and it applies the bring-up's limits (joint clamps, rate limit, torque limit, battery). It runs no policy gate:
  on hardware it is for a person driving ros2_control controllers, never for an agent. Never launch it with torque on
  a real port. `rhw hw emulate-bus` serves the emulator on a pty for it; `rhw build` generates the description
  package's `control.launch.py` (`hardware:=mock|feetech`).
- `src/rhw/drivers/bno08x.py` is the IMU driver (BNO085, SHTP over I2C, reads only while H_INTN is low).
  `EmulatedBno08x` speaks the same bytes with hidden IMU errors. The IMU error model lives in `rhw.rl.obs`
  and must match the catalog entry `imu_bno085.performance` (a test checks this). `rhw hw imu` is read-only.
- `src/rhw/drivers/feetech.py` is the servo bus protocol, with safety clamps (unverified on hardware).
  `drivers/emulator.py` is a byte-level bus emulator backed by MuJoCo, with hidden "true" parameters.
- `src/rhw/hw.py` holds the bring-up tools (scan, calibrate, bench logging). `src/rhw/sysid.py` identifies the
  actuator model. Only hardware-sourced results in `catalog/sysid/` change the catalog.
- Fixtures (`model.Fixture`, e.g. Q1's `calib_jig`) are printed tooling generated with the robot. They are
  checked by `checks.check_fixtures` (fit, insertion from above, worst-case joint-angle error) and are listed as
  `tooling` in the BOM. The emulator gate seats the robot on the jig within that error (`bringup.seat_on_jig`),
  so a gated policy has walked mis-calibrated by it; `rhw rl train --calib` trains with the same error.
- `src/rhw/export/assembly.py` writes the assembly guide and SVG part drawings.
- `robots/bench1/` is the 1-DoF actuator test stand (a fixed-base robot: `meta.fixed_base`, `hold` pose).
- `robots/hm1/` is an 18-DoF humanoid. Its servos sit in derived cups (`HM1Geometry`); joint limits come from the
  interference sweep. Its baseline gait is `rhw.control.biped` (periodic LIPM + whole-body IK on the MuJoCo model,
  tabulated per speed; `params.yaml: gait`). `rhw.control.gait.make_gait` picks the trot or the biped gait; a biped
  policy stores the gait table (`spec["gait"]`) so the runtime needs no MuJoCo.
- `robots/s1/` is a 10-DoF snake: one printed module repeated, rolled 90° on even links (joints alternate pitch
  and yaw). Its link bellies (`<link>_belly` geoms) are its floor contacts. Its gaits are `rhw.control.serpenoid`
  (sidewind, roll, vertical; open loop), checked by `sim.crawl.*` (`meta.snake`). No policy, gate or runtime yet.
- `robots/hx1/` is an 18-DoF hexapod: six identical yaw-pitch-knee legs (`rhw.control.leg3.LegYPK`, chosen by
  `meta.legs[<leg>]["type"]`), alternating tripods via each leg's `phase` in `TrotGait`. `meta.sweep_grids` adds
  joint-pair grids to the interference sweep (neighbouring legs' yaws). Its calibration jig is a base plate plus six
  identical bolted arms (`PartError` per arm); `policies/ppo_walk.json` is gated like Q1's (trained with
  `meta.rl_weights`: speed tracking weighted 2x, recorded in the policy's `env.weights`).
- `robots/c1/` is a tracked crawler: two STS3215 in wheel mode drive printed sprockets; idler and road wheels are
  passive continuous joints that mimic the sprocket (`Joint.kind`, `Joint.mimic`; MJCF joint equalities, URDF
  `<mimic>`). The belt is modelled as that coupling plus driven proxy rollers on its sloped runs (`Link.proxy_mass`).
  Skid steering is `rhw.control.skid`, checked by `sim.drive.*` (`meta.tracked`). Wheel mode is in the driver and the emulator
  (`FeetechBus.set_wheel_mode`/`write_speeds`, mode register 33) and in the ros2_control plugin (velocity commands,
  mode readback before torque, tested only on the emulator). `rhw drive c1`
  runs one skid command through `bringup.guided_drive` (no policy, so no gate; hardware needs passing `sim.drive.*`).
- `robots/d1/` is a dragon: its `robot.py` builds Q1 with Q1's own code (`rhw.robots.robot_module("q1")`, same
  parameter keys) and adds a neck and a tail of S1 modules on printed mounts on the lid (`meta.dragon`). Q1's
  rules run as `d1.legs.*`. It trots like Q1 with the neck and tail held, up to `meta.walk_max_vx` (the viewer's
  speeds stop there). No calibration pose, so no policy or runtime.
- `robots/u1/` is an underwater ROV: one rigid body (no joints) with four thrusters (`model.Thruster`, `Robot.thrusters`).
  `rhw.hydro` sums displacement (sealed hull from `meta.underwater.hull`, printed plastic, parts' published
  `mass_in_water`); MJCF adds MuJoCo's ellipsoid fluid drag and a buoyancy actuator. Checks `hydro.*`, `geom.parts`,
  `thruster.flow.*`, `sim.swim.*` (`rhw.control.swim`, ported in `viewer/sim.js`). Surge is capped by `swim.surge_max` and
  `swim.surge_max_back` (pitch is passive; the printed `tail` plate stabilises it going forward). Watertightness cannot be simulated. No tether, PWM driver or runtime yet.
- `robots/f1/` is a 1S indoor quadcopter (whoop): one printed ducted frame, four rotors (`Thruster.spin`, the propeller's
  drag torque in the MJCF gear; `rhw.thrust` turns the motor's one published point into thrust ~ command^2). `meta.aerial`
  sets still air. `rhw.control.fly.RotorPlant` sits between the controller and MuJoCo: thrust ~ battery voltage^2
  (`rhw.battery`, an assumed cell model in the catalog's `sim` block) and ground effect; the controller compensates
  the voltage as Betaflight does. Checks `flight.*` (thrust/weight, hover throttle, 100 g class, endurance, thrust on a low battery), `geom.parts`,
  `thruster.flow.*` (propeller disc clear), `sim.fly.*` (`rhw.control.fly`, ported in `viewer/sim.js`). A person flies the
  real one with Betaflight; rhw has no runtime for it and `rhw run` refuses it. Never arm a drone from an agent.
- `robots/q1/` is the first robot. `robot.py` may define `checks(res)` for robot-specific rules.
- `catalog/` holds purchased parts and materials. `docs/` holds research, architecture, ADRs and the roadmap.

## Recipes

- **Add a catalog part**: add a YAML entry with `category`, `name`, `mass`, `price{usd,as_of}`,
  `sources` and `verified: false`. Actuators also need `geometry`, `performance`, `electrical` and `sim` blocks
  (see `tests/test_catalog.py`).
- **Swap an actuator**: add `robots/<r>/variants/<v>.yaml` with `actuator: <id>`, build, then fix
  any failed clearances by changing parameters (see `variants/xl430.yaml`).
- **New robot**: copy `robots/q1` as a template. `build(params, catalog) -> Robot` is the only required
  entry point. Add the robot to the `Makefile` and `.github/workflows/ci.yml`.
- **New check**: add a function to `checks.py` returning `CheckResult`s, call it from `pipeline.py`, and add a test.
