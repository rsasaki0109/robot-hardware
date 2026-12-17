# HX1: 18-DoF hexapod

> **Status: UNVERIFIED (L1 Sim).** Not printed or assembled. It stands and walks only in simulation.
> Manufacturability and safety are not guaranteed. See [SAFETY.md](../../SAFETY.md).

![HX1 walking in the browser viewer](../../docs/images/hx1-viewer.png)

| | |
|---|---|
| Size | 0.22 × 0.15 m chassis; standing, the feet span ~0.40 × 0.33 m (model) |
| DoF | 18: per leg yaw (coxa), pitch (femur), knee (tibia) |
| Actuators | Feetech STS3215 (12 V), serial bus, the same as Q1, HM1 and S1 |
| Structure | FDM PLA chassis tray + top deck, TPU feet. Every part fits a 220 mm build volume |
| Compute / sensors | Raspberry Pi 5 and BNO085 IMU on the deck, battery and bus adapter in the tray |
| Power | 3S LiPo 1300 mAh, 15 A fuse, main switch |

Run `rhw build hx1` and open `build/hx1/report.md` for the current mass, cost, filament and checks.

## Construction

The six yaw servos stand in the chassis tray, screwed through its floor and through the top deck, horns up.
Each leg is the same three printed parts on any of the six mounts (no left/right mirror versions):

- **coxa**: a plate on the yaw horn and a wall holding the pitch servo, case towards the body;
- **femur**: a bar on the pitch horn carrying the knee servo on its outer face;
- **tibia**: a bar on the knee horn, with a TPU ball foot.

So the femur/tibia plane of every leg sits 41 mm to the leg's own left of its yaw axis
(`LegYPK.lateral`); the controller's IK accounts for it.

Joint limits come from the interference sweep. One leg is swept through its pitch × knee range (at
pitch −1.0 rad with the knee at −2.2 rad the foot hits the chassis, so pitch stops at −0.8). Each pair of neighbouring
legs is swept with both yaws swinging towards each other (`meta.sweep_grids`). At ±0.9 rad a knee servo
hits the neighbouring coxa; ±0.5 rad is clear.

## Gait (simulation only)

Alternating tripods (L1 R2 L3 / R1 L2 R3) with the same open-loop trot generator as Q1, given each leg's
phase (`rhw.control.gait.TrotGait`). It walks and turns in MuJoCo (`sim.walk`) and in the browser viewer
(`make serve`, robot "HX1 · hexapod").

## Calibration jig

`rhw build hx1` also generates a calibration jig that holds the robot in pose `calib` (yaw 0, femur 0.35 rad up,
tibia vertical: the stand pose). With the feet spread over ~0.40 × 0.33 m, no one-piece jig fits a 220 mm bed, so
it is a 216 mm square base plate (`print/calib_jig_plate.stl`) and six identical arms (`print/calib_jig_arm.stl`,
print 6×). Two pedestals on the plate carry the chassis; their pins enter a round hole and a slot in the chassis
floor. Each arm lies on the plate, keyed by a tongue in a groove and held by two M3 × 12 bolts, and ends in a
socket tower that stands on the table and holds one foot. All legs are the same parts in the same pose, so one
arm part serves every leg.

The jig is tooling: it is listed under *Tooling* in `bom.md` and excluded from the robot's cost and mass. Its design
rules are `fixture.calib_jig.{clearance,insertion,angle_error}`. The worst-case calibration error, from the assumed
print tolerance and clearances (params `calib.*`), is 3.4° per joint (requirement 3.5°). That is coarser than Q1's
1°: every arm adds its own fit error over a ~0.13 m lever to its foot. The emulator gate seats each emulated robot
with errors up to this bound. It is an UNVERIFIED estimate. See `docs/bringup.md` §8.

![HX1 on the calibration jig (viewer)](../../docs/images/hx1-calib-jig.png)

## Walking policy

`policies/ppo_walk.json` is a PPO policy (MLP, numpy inference), a residual on the open-loop tripod gait, trained
for 3 M steps on the CPU with each joint's zero off by up to the jig's worst-case error (`--calib 1`) and the
speed-tracking reward weighted 2× (`meta.rl_weights`). On 10 emulated robots (hidden servo parameters, delay,
mounting offsets, torque limit 0.6, the BNO08x driver on an emulated IMU), seated on the jig within its error, it
passed the gate recorded in the file. The gate runs the same guided bring-up as hardware (jig, floor, stand-up,
walk): 10/10 completed, speed-tracking RMSE 0.012 m/s (tripod 0.021), sideways drift 0.17 m RMS (tripod 0.30 m);
under the stress runs (25 mm rough floor, 1.7 m/s shoves) 10/10 completed, like the tripod. Rehearse with
`rhw run hx1 policies/ppo_walk.json --emulate --guided`. Simulation and emulation only, UNVERIFIED. If you change
`params.yaml`, the report shows `policy.ppo_walk` as warn: retrain, then re-run the gate.

## Not done

- Cable routing from the tray to the 18 servos and a cover over the deck electronics are not designed.
