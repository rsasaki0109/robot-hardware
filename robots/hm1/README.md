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

## Calibration jig

The robot **sits** on a two-part printed jig in pose `calib` (hips -1.3, knees 1.6, ankles -0.3 rad, soles level;
upper arms back, elbows at a right angle): two pins in the pelvis floor (a round hole and a slot, diagonal in the
strip between the legs), the soles in pockets, the hand blocks in cups. The pedestal behind the heels is split for
a 220 mm bed and bolted along the side walls (4 x M3). Sitting keeps the knees well bent: in a stand-like crouch
a 1 mm foot-height error costs about 1 deg of knee angle, and the narrow column to the pelvis would allow 4-6 deg.

The estimated worst-case error is 2.7 deg (ankle pitch), against a requirement of 3 deg: coarser than Q1's
1 deg, because the pelvis floor that seats the robot is only ~50 mm wide. The emulator gate seats every
emulated robot with errors up to this bound, so a gated policy has walked with that calibration error.
UNVERIFIED: an estimate from assumed tolerances (0.2 mm print error, 0.2 mm fit), not a measurement.

Bring-up of a humanoid differs from Q1: a limp humanoid cannot stand, so the operator holds the trunk while it
is put on the floor and through the stand ramp, then lets go (`release`); it must then stand on its own.

## Design rules (in `rhw check hm1`)

- `hm1.servo_mount_screws.*`: every servo has at least 4 case screws through solid material.
- `hm1.ankle_roll_drop`: the ankle-roll cup stays outside the shank cup's corner radius at any ankle-pitch angle.
- `hm1.static_stability`: in the stand pose the CoM is at least 10 mm inside the support polygon of the soles.
- `fixture.calib_jig.*`: the calibration jig (below) holds the robot without interference, the robot can be
  lowered onto it from above, and the worst-case joint error from its print/fit tolerances is within 3 deg.
- The generic checks also apply: B-rep interference over a joint sweep, printability, power, torque margin while
  standing, and the MuJoCo standing test (no contacts other than the soles).

Joint limits come from the interference sweep. Single-leg hip adduction is limited to 0.05 rad by the other leg.
Lateral sway tilts both legs the same way, so it is not affected by this limit.

## Known gaps

- **Walking is simulation only.** The open-loop gait (`rhw.control.biped`, `gait:` in params.yaml) walks in MuJoCo
  with the nominal model but falls often once the actuator model is randomized: it has no feedback. The RL residual
  policy is there to fix that and must pass the emulator gate before any hardware run. A PPO residual trained in
  simulation walks all 10 emulated robots of the gate on a flat floor (seated on the jig with its error), but
  none under the gate's stress disturbances (25 mm rough floor, 0.5 m/s pushes), so it fails the gate and is not
  committed. Training on those disturbances from scratch did worse. A curriculum (fine-tuning from the flat
  policy with disturbances raised in three steps) cut falls in the training environment at gate strength from
  100% to 56%, but still finished 0/10 stress runs in the emulator.
- **Balance feedback, no stepping.** The gait adds IMU feedback at the ankles and hips (`gait.balance`): in
  simulation with randomized actuators it cuts flat-floor falls from 65% to 23%, and a PPO residual on top of it
  (`ppo_d`) passes every flat-floor check of the emulator gate. 0.5 m/s pushes still tip it over in every stress
  run (they move the capture point beyond the foot; recovering needs a step), so the gate fails and no policy is
  committed. A prototype of capture-point stepping (not in the code) lowered stress-run falls
  only from 96% to 85% with velocity estimated from leg kinematics, and to 62% even with the true velocity: see
  docs/architecture.md §22.
- **Rough floor.** The gate's stress push is now scaled to the robot (0.332 m/s for HM1, see
  `rhw.terrain.standard_push`), but the floor relief stays the same 25 mm for every robot, and HM1 falls on it:
  0/10 stress runs for every policy so far. Raising the step height did not help; the long rigid sole tilting
  on the bumps tilts the stance foot beyond what the +-0.3 rad ankle roll can absorb. Corner pads or a shorter sole
  did not help in simulation, and a deeper crouch for a higher step exceeds the +-1.0 rad ankle pitch. Crossing
  this floor needs a leg redesign with more ankle range (docs/architecture.md §22).
- The calibration jig is coarse (2.7 deg worst case, see above).
- The arms are simple (3 DoF, no hand). The trunk layout (Pi, battery, adapter, buck) is a placement study:
  the cable routing and the cover fastening are not designed.
- The 15 A fuse, the 1300 mAh battery and the 0.2 duty load estimate are copied from Q1. Measure before trusting
  the runtime estimate.
- The servo hole positions and the horn come from the vendor STEP, not from a measured servo.
