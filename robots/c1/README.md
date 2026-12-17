# C1: tracked crawler

> **Status: UNVERIFIED (L1 Sim).** Not printed or assembled. It drives only in simulation.
> Manufacturability and safety are not guaranteed. See [SAFETY.md](../../SAFETY.md).

![C1 driving in the browser viewer](../../docs/images/c1-viewer.png)

| | |
|---|---|
| Size | 0.22 × 0.14 × 0.055 m over the tracks (model); chassis 190 × 100 × 55 mm |
| DoF | 2 driven: one sprocket per side (wheel mode). Idler and road wheels are passive |
| Actuators | Feetech STS3215 (12 V), serial bus, the same servo as Q1, HM1, S1 and HX1 |
| Structure | FDM PLA chassis tray, lid, track frames and wheels; TPU 95A belts. Every part fits a 220 mm build volume |
| Compute / sensors | Raspberry Pi 5 and BNO085 IMU on the lid; battery, 5 V buck and bus adapter in the tray |
| Power | 3S LiPo 1300 mAh, fuse, main switch |

Run `rhw build c1` and open `build/c1/report.md` for the current mass, cost, filament and checks.

## Construction

The two drive servos lie in the chassis tray with their shafts across the body. Each horn comes out
through a side wall and carries a printed sprocket at the rear of the track. A frame plate is screwed to each
side wall and holds a raised front idler and three road wheels on plain M3 axles. A printed TPU belt runs around
all five wheels.

The idler is raised so that the front of the belt slopes up and meets an obstacle before the chassis does.

## Drive (simulation only)

Skid steering (`rhw.control.skid`): both tracks run at the same speed to go straight, and in opposite
directions to turn on the spot. The design rules drive the MuJoCo model under the runtime's torque limit and speed
ramp:

- `sim.drive.straight` needs at least 50 % of the commanded 0.1 m/s with < 5° heading drift (it reaches about
  0.076 m/s);
- `sim.drive.spin` needs at least 50 % of the no-slip yaw rate (about 1.0 of 1.6 rad/s);
- `sim.drive.step` drives onto a 15 mm step.

In the browser viewer (`make serve`, robot "C1 · crawler") it drives forward and back, spins and turns in an arc.

### How the belt is modelled

MuJoCo does not simulate the belt itself. The model approximates it in two ways:

- every wheel on a side turns at the belt's speed (passive joints that mimic the sprocket: a joint equality
  in MJCF, `<mimic>` in URDF);
- small driven rollers sit along the belt's sloped front and rear runs, where the belt pushes against a step edge.

The flat bottom and top runs are not modelled. The robot touches the floor through the wheels' tread
cylinders. A step edge that falls between two road wheels stops it, so steps of 25 mm and more fail in the model,
whatever the ground clearance. How a real printed belt grips, stretches and sheds is not known (friction 0.9 is
assumed).

## Not done

- Wheel (velocity) mode is not implemented in the servo driver, the bus emulator or the ros2_control plugin. They
  command positions only. So there is no runtime: `rhw run c1` refuses, and the generated `control.launch.py`
  offers only `hardware:=mock`.
- Belt tensioning, a belt shape that grips the sprocket (teeth), and the axle retention are not designed.
- No RL policy or emulator gate.
