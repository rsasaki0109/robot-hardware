# S1: 10-DoF snake

> **Status: UNVERIFIED (L1 Sim).** Not printed or assembled. It crawls only in simulation.
> Manufacturability and safety are not guaranteed. See [SAFETY.md](../../SAFETY.md).

![S1 sidewinding in the browser viewer](../../docs/images/s1-viewer.png)

| | |
|---|---|
| Length | ~0.78 m (head, 9 modules, tail) |
| DoF | 10: joints alternate pitch (j01, j03, …) and yaw (j02, j04, …) |
| Actuators | Feetech STS3215 (12 V), serial bus, the same as Q1 and HM1 |
| Structure | One printed module repeated 9 times (FDM PETG), a head and a tail. Every part fits a 220 mm build volume |
| Compute / sensors | Raspberry Pi 5, BNO085 IMU, bus adapter and 5 V buck in the head |
| Power | 3S LiPo 1300 mAh in the tail, 15 A fuse, main switch |

Run `rhw build s1` and open `build/s1/report.md` for the current mass, cost, filament and checks.

## Construction

Every module is the same part: a **yoke** at the front grips the horn of the servo housed in the module ahead
(horn screws on one arm, an M3 axle into that module's bottom plate on the other), a crossbar, and a
**housing** at the rear that holds the next servo between two plates and two side walls. The yoke arms carry
the horn bolt pattern on both sides, so one print works whichever side the horn ends up. Even modules are the
same print rolled by 90° about the body axis, which makes the joints alternate between pitch and yaw. The
dimensions follow from the servo, the clearance and the plate thickness (`robot.py`, `S1Geometry`). The joint
limits (±1.5 rad) come from the interference sweep: at ±1.8 rad neighbouring modules collide.

The head (base link) is an open-top bay with a lid: the computer on standoffs, the bus adapter and buck above it,
the IMU beside it. The tail is a module without a housing plus a battery bay.

## Gaits (simulation only)

`rhw.control.serpenoid` drives travelling waves along the body (open loop, no policy):

| Gait | Menu in the viewer | What moves |
|---|---|---|
| `sidewind` | sidewind left / right | yaw wave + pitch wave a quarter period ahead; travels sideways |
| `roll` | roll left / right | the body bends into an arc whose plane turns; rolls sideways |
| `vertical` | inch forward / back | pitch-only wave; slowly inches along the body |

`rhw build s1` checks that each gait moves the body at least 5 cm its intended way in 8 s (`sim.crawl.*`),
under the runtime's limits (torque-limit register, per-command rate clamp from `hardware.yaml`), and that no
joint reaches the stall torque. The browser viewer runs the same gaits (`make serve`, robot "S1 · snake").

## What is not modelled or not done

- The skin is a box per link with isotropic friction (0.5, assumed). Real snakes and snake robots rely on
  friction that differs along and across the body; S1 uses only gaits that work without it. A printed
  surface, wheels or scales could change which gait is best. None of this is measured.
- The yoke's second bearing is a plain M3 axle in a printed hole. Its wear and play are unknown.
- Cable routing through the modules, a cover for the open-top bays, and a calibration jig are not designed.
  There is no policy and no emulator gate for the snake, and `rhw run` (the legged runtime) does not support it.
