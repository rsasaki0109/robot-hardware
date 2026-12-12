# HM1: 18-DoF small humanoid

> **Status: UNVERIFIED (L1 Sim).** Not printed or assembled. It stands and walks only in simulation.
> Manufacturability and safety are not guaranteed. See [SAFETY.md](../../SAFETY.md).

![HM1 in the browser viewer](../../docs/images/hm1-viewer.png)

| | |
|---|---|
| Height | ~0.45 m (model) |
| DoF | 18: per leg hip yaw / roll / pitch, knee, ankle pitch / roll; per arm shoulder pitch / roll, elbow |
| Actuators | Feetech STS3215 (12 V), serial bus, the same as Q1 |
| Structure | FDM PLA brackets and trunk, TPU sole pads. Every part fits a 220 mm build volume |
| Compute / sensors | Raspberry Pi 5, BNO085 IMU (in the trunk) |
| Power | 3S LiPo 1300 mAh, 15 A fuse, main switch |

Run `rhw build hm1` and open `build/hm1/report.md` for the current mass, cost, filament and checks. Do not
copy those numbers here: they are regenerated on every build.

## Construction

One pattern everywhere: a servo sits in a printed **cup** that is screwed to its case-bottom holes, and the next
part is bolted to its horn. The cup positions follow from the servo dimensions, the clearance, the plate
thickness and the swing gap (`robot.py`, `HM1Geometry`), so other parameters or another actuator give a
consistent robot. Joint axes are +x / +y / +z on both sides; `hardware.yaml` maps them to the servos
(`sign` is a placeholder: CHECK on the robot).

## Design rules (in `rhw check hm1`)

- `hm1.servo_mount_screws.*`: every servo has at least 4 case screws through solid material.
- `hm1.ankle_roll_drop`: the ankle-roll cup stays outside the shank cup's corner radius at any ankle-pitch angle.
- `hm1.static_stability`: in the stand pose the CoM is at least 10 mm inside the support polygon of the soles.
- The generic checks also apply: B-rep interference over a joint sweep, printability, power, torque margin while
  standing, and the MuJoCo standing test (no contacts other than the soles).

Joint limits come from the interference sweep. Single-leg hip adduction is limited to 0.05 rad by the other leg.
Lateral sway tilts both legs the same way, so it is not affected by this limit.

## Known gaps

- **Walking is simulation only.** The open-loop gait (`rhw.control.biped`, `gait:` in params.yaml) walks in MuJoCo
  with the nominal model but falls often once the actuator model is randomized: it has no feedback. The RL residual
  policy is there to fix that and must pass the emulator gate before any hardware run. A PPO residual trained in
  simulation removes the falls on a flat floor but not yet under the gate's stress disturbances, and it is not
  committed: the gate runs the guided bring-up, which starts on a calibration jig, and HM1 has no jig yet.
- The arms are simple (3 DoF, no hand). The trunk layout (Pi, battery, adapter, buck) is a placement study:
  the cable routing and the cover fastening are not designed.
- The 15 A fuse, the 1300 mAh battery and the 0.2 duty load estimate are copied from Q1. Measure before trusting
  the runtime estimate.
- The servo hole positions and the horn come from the vendor STEP, not from a measured servo.
