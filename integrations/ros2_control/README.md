# ros2_control for rhw robots

> **UNVERIFIED on hardware.** This plugin has only run against the rhw bus emulator. Nothing here guarantees safe
> behaviour on a real robot.

`rhw_feetech_hardware` is a `hardware_interface::SystemInterface` plugin (ROS 2 Jazzy, ros2_control 4.x) for the
Feetech STS serial bus that the rhw robots use. `rhw build <robot>` generates `<robot>_description` with a
ros2_control block, `config/controllers.yaml` and `launch/control.launch.py`.

## Build

```bash
# From the repository root
repo=$PWD
rhw build q1
rhw build c1
mkdir -p ~/rhw_ws/src && cd ~/rhw_ws/src
ln -s "$repo"/integrations/ros2_control/rhw_feetech_hardware "$repo"/build/{q1,c1}/ros2/*_description .
cd ~/rhw_ws && source /opt/ros/jazzy/setup.bash && colcon build && source install/setup.bash
```

## Run

| What | Command |
|---|---|
| mock hardware | `ros2 launch q1_description control.launch.py` |
| emulated robot | `rhw hw emulate-bus q1 --emulate --link /tmp/rhw_bus`, then `ros2 launch q1_description control.launch.py hardware:=feetech port:=/tmp/rhw_bus enable_torque:=true i_understand_this_moves_hardware:=true` |
| real bus, read-only | `ros2 launch q1_description control.launch.py hardware:=feetech` (torque never enabled, commands ignored) |
| tests | `RHW_ROS2=1 pytest -q tests/test_ros2_control.py` from a sourced workspace |

## C1 on the emulator

Use the emulated robot commands above with `c1` and `c1_description` in place of `q1` and `q1_description`.
The generated `wheel_velocity_controller` uses `forward_command_controller`. Its topic
`/wheel_velocity_controller/commands` accepts a `std_msgs/msg/Float64MultiArray` in rad/s ordered
`[drive_L, drive_R]`. Equal positive speeds drive forward. Send both speeds as zero to stop.
The controller holds the last command if the publisher disappears. The ROS tests deactivate C1 under a
forward command and check the emulator's goal registers when torque turns off.

## What the plugin enforces

- It is read-only unless both `enable_torque:=true` and `i_understand_this_moves_hardware:=true` are given. With
  only the first, it refuses to start.
- On activation it checks that every servo answers, that each position-controlled angle is within its joint range ±0.1 rad (a wrong
  offset), and that the servo voltages agree and the battery is charged (the limits `rhw run` uses). Torque is
  enabled holding the current pose for position joints. For wheels the plugin first writes zero speed,
  selects mode 1 if needed and checks the mode by reading it back. Read-only activation skips these writes.
- Wheel velocity feedback comes from the present speed register. The encoder position wraps each revolution.
  Speed goals are limited to the catalog no-load speed and ±3400 steps/s. The speed change per 20 ms comes
  from `max_goal_step` (rad/s). Deactivation, shutdown, battery stops and errors bypass the ramp and request
  zero speed on all wheels before torque off.
- While running it clamps goals to the joint limits and their rate to `max_goal_step` × 50 Hz, writes the torque
  limit from `hardware.yaml`, and stops (torque off, error) on a low battery or a bus error.
- It does **not** run the guided bring-up of `rhw run` or `rhw drive` (jig, floor, stand-up checks) or the policy gate. On
  hardware, a person must be present with the power loop key in reach. Recalibrate with `rhw hw calibrate --write`,
  then rebuild: the servo offsets are baked into the URDF.
