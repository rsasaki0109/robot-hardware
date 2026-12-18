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

## Driving it (emulator; the hardware path is unexecuted)

`rhw drive c1 --command <forward|back|spin left|spin right|arc left|arc right> --emulate [--guided] [--seeds N]` runs
one skid-steering command through the driver stack: the driver puts the two sprocket servos (and only those) in wheel
mode (register 33 = 1, read back), writes goal speeds (register 46, sign-magnitude steps/s, clamped to the catalog's
no-load speed and rate limited) and reads present speed (register 58), on the byte-level emulator with hidden servo
gains, delay and IMU errors. The guided sequence is: preflight (servos, IMU, battery, wheel mode) -> on the floor,
torque off (level, still) -> drive for at most 10 s (stops above 30 deg of tilt) -> wheels to 0, torque off.

On the emulator (seed 0, 5 s, torque limit 0.6), forward makes 0.08 m/s of the commanded 0.10 m/s, and a spin makes
1.07 rad/s of the commanded 1.58 rad/s (the tracks slip). This is not evidence about hardware. There is no learned
policy, so no gate: on hardware, `rhw drive c1 --i-understand-this-moves-hardware` refuses unless this design's
`report.json` passes `sim.drive.*`, and a person confirms each step. The mode register is in EEPROM. The driver does not
touch the lock register (55), and it sets the mode on every run, so it does not rely on the mode being saved; what
a real servo keeps after a power cycle is not checked.
Never run the hardware path from an agent.

## ROS 2

The generated `control.launch.py` defaults to `hardware:=mock` and offers `hardware:=feetech` (read-only by
default). The [ros2_control plugin](../../integrations/ros2_control/README.md) takes wheel speeds in rad/s
for `drive_L` and `drive_R` through `wheel_velocity_controller`. The plugin bypasses the guided drive
sequence. Tested only on the bus emulator. Hardware remains UNVERIFIED.

## Not done

- Belt tensioning, a belt shape that grips the sprocket (teeth), and the axle retention are not designed.
- No RL policy or emulator gate.
