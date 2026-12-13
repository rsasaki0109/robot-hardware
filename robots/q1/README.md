# Q1: 12-DoF mini quadruped

> **Status: UNVERIFIED (L1 Sim).** Not yet printed or assembled. See [SAFETY.md](../../SAFETY.md).

| | |
|---|---|
| DoF | 12 (hip roll, hip pitch, knee × 4) |
| Actuators | Feetech STS3215 (12 V), serial bus. Variant: Dynamixel XL430 (`--variant xl430`) |
| Structure | FDM PLA (legs and body), TPU feet. Every part fits a 220 mm build volume |
| Compute / sensors | Raspberry Pi 5, BNO085 IMU |
| Power | 3S LiPo 1300 mAh, 15 A fuse, main switch / XT30 kill key |
| Mass (model) | ~1.29 kg |
| Parts cost (estimate) | ~$360, excluding shipping, tax and tools |
| Filament / print time | ~380 g / ~11 h (estimate) |

Run `rhw build q1` and open `build/q1/report.md` for the current numbers. Do not copy them into this
file: they are regenerated on every build.

## Kinematics

- Hip roll (axis x): servo inside the chassis, horn on the front/rear wall.
- Hip pitch (axis y): servo in a printed bracket on the roll horn.
- Knee (axis y): servo at the distal end of the thigh, horn facing inward.
- Knees point outward (front knees forward, rear knees backward). This avoids leg-body collisions.
- The standing pose splays the feet 20 mm outward for lateral stability.

Joint limits come from the interference sweep (`geom.interference`). Do not widen them without
re-running `rhw check q1`.

## Known gaps (must be resolved before printing)

- [ ] Servo **mounting hole patterns** are not modelled. Servos sit in clearance pockets and sleeves.
      Measure a real STS3215, then add screw bosses.
- [ ] Horn bolt circle and shaft offset are nominal. Verify them against the supplied horn.
- [ ] Battery retention, cable routing and connector access are not designed.
- [ ] Printed-part strength has not been evaluated (no FEA). Print orientation is not specified for every part.
- [ ] The chassis STL has a few tessellation T-junctions. Slicers repair these automatically.
- [ ] The actuator model (kp, damping, armature) is a guess. A system-identification bench is on the roadmap.

## Calibration jig

`rhw build q1` also generates a two-piece calibration jig (`print/calib_jig_half.stl`, print 2×), which
holds the robot in pose `calib` (roll 0, thigh ±0.65 rad, knee ∓1.3 rad). The jig is tooling, so it is
listed under *Tooling* in `bom.md` and excluded from the robot's cost and mass. Its design rules are
`fixture.calib_jig.{clearance,insertion,angle_error}`. The worst-case calibration error comes from the assumed
print tolerance and clearances (params `calib.*`). It is an UNVERIFIED estimate. See `docs/bringup.md` §5.

![Q1 on the calibration jig (viewer)](../../docs/images/q1-calib-jig.png)

## Walking policy

`policies/ppo_walk.json` is a PPO policy (MLP, numpy inference). It is a residual on the open-loop trot and
observes the IMU's relative heading. Training randomizes the IMU errors (yaw drift ±2°/min, tilt error up to 3.5°). On 10 emulated robots
(hidden servo parameters, delay, mounting offsets, torque limit 0.6), read through the real BNO08x driver on a
byte-level IMU emulator (hidden mount and tilt error, heading drift, gyro noise, latency), it passed the gate
recorded in the file. The gate runs the same guided bring-up as hardware (jig, floor, stand-up from a folded
pose, walk): 10/10 completed, speed-tracking RMSE 0.016 (trot 0.072), sideways drift 0.10 m RMS
(trot 0.42 m; 8/10 completed). Simulation and emulation only, UNVERIFIED. If you change
`params.yaml`, the report shows `policy.ppo_walk` as warn: retrain, then re-run the gate.

`policies/ppo_turn.json` was trained the same way with a yaw-rate command (±0.6 rad/s): it observes the command
and follows a turning heading reference. Its gate adds turn runs at ±0.45 rad/s (75 % of the trained range):
10/10 completed, yaw-rate RMSE 0.012 rad/s (trot 0.06; 9/10 completed). Its straight-walking gate: 10/10, speed RMSE
0.024 (trot 0.076), drift 0.20 m RMS (trot 0.37 m); stress 10/10 (trot 5/10). `rhw run --yaw` on hardware is
refused above the turn rate the gate tested. Simulation and emulation only, UNVERIFIED.

## Files

- `params.yaml`: all design parameters.
- `robot.py`: geometry, kinematics, parts and robot-specific checks.
- `electrical.yaml`: power rails and buses. The power checks and `build/q1/electrical.mmd` use it.
- `hardware.yaml`: servo IDs and calibration (sign/offset), used by `rhw.drivers.feetech`.
- `variants/xl430.yaml`: actuator swap example.
