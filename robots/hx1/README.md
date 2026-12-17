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

## Not done

- No calibration pose or jig yet, so no RL policy, emulator gate or `rhw run` (it refuses).
- Cable routing from the tray to the 18 servos and a cover over the deck electronics are not designed.
