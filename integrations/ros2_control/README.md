# ros2_control for rhw robots

> **UNVERIFIED on hardware.** This plugin has only run against the rhw bus emulator. Nothing here guarantees safe
> behaviour on a real robot.

`rhw_feetech_hardware` is a `hardware_interface::SystemInterface` plugin (ROS 2 Jazzy, ros2_control 4.x) for the
Feetech STS serial bus that the rhw robots use. `rhw build <robot>` generates `<robot>_description` with a
ros2_control block, `config/controllers.yaml` and `launch/control.launch.py`.

## Build

```bash
mkdir -p ~/rhw_ws/src && cd ~/rhw_ws/src
ln -s <repo>/integrations/ros2_control/rhw_feetech_hardware <repo>/build/q1/ros2/q1_description .
cd ~/rhw_ws && source /opt/ros/jazzy/setup.bash && colcon build && source install/setup.bash
```

## Run

| What | Command |
|---|---|
| mock hardware | `ros2 launch q1_description control.launch.py` |
| emulated robot | `rhw hw emulate-bus q1 --emulate --link /tmp/rhw_bus`, then `ros2 launch q1_description control.launch.py hardware:=feetech port:=/tmp/rhw_bus enable_torque:=true i_understand_this_moves_hardware:=true` |
| real bus, read-only | `ros2 launch q1_description control.launch.py hardware:=feetech` (torque never enabled, commands ignored) |
| tests | `RHW_ROS2=1 pytest -q tests/test_ros2_control.py` from a sourced workspace |

## What the plugin enforces

- It is read-only unless both `enable_torque:=true` and `i_understand_this_moves_hardware:=true` are given. With
  only the first, it refuses to start.
- On activation it checks that every servo answers, that each angle is within its joint range ±0.1 rad (a wrong
  offset), and that the servo voltages agree and the battery is charged (the limits `rhw run` uses). Torque is
  enabled holding the current pose.
- While running it clamps goals to the joint limits and their rate to `max_goal_step` × 50 Hz, writes the torque
  limit from `hardware.yaml`, and stops (torque off, error) on a low battery or a bus error.
- It does **not** run the guided bring-up of `rhw run` (jig, floor, stand-up checks) or the policy gate. On
  hardware, a person must be present with the power loop key in reach. Recalibrate with `rhw hw calibrate --write`,
  then rebuild: the servo offsets are baked into the URDF.
