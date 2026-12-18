# SPDX-License-Identifier: Apache-2.0
"""End-to-end check of the rhw_feetech_hardware plugin against the rhw bus emulator. Run with ROS's Python
from a sourced workspace that has rhw_feetech_hardware and <robot>_description built:

    python3 emulator_stand.py --robot q1 --pose '{"FL_roll": 0.0, ...}' --rhw rhw [--read-only]

1. ``rhw hw emulate-bus`` serves the emulated robot (MuJoCo, hidden servo parameters) on a pseudo-terminal.
   It starts in its stand keyframe with torque off, so it sinks to the floor while ROS starts.
2. ``control.launch.py hardware:=feetech`` runs ros2_control with the plugin on that pty.
3. C1 receives equal wheel speeds through forward_command_controller. Q1 receives a stand trajectory
   through joint_trajectory_controller.
Prints a JSON summary (joint error from /joint_states, emulator ground truth); exit 0 if it meets the checks.
EMULATOR ONLY: not evidence about hardware.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import SetHardwareComponentState
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectoryPoint


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="q1")
    ap.add_argument("--pose", required=True, help="JSON {joint: rad}: stand angles or wheel speeds")
    ap.add_argument("--rhw", default="rhw", help="rhw executable (the Python that has rhw installed)")
    ap.add_argument("--out", default="build", help="rhw build root")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--read-only", action="store_true", help="do not enable torque; expect no motion")
    mode.add_argument(
        "--no-ack", action="store_true", help="enable_torque without the acknowledgement: refused"
    )
    mode.add_argument("--soc", type=float, help="emulated battery charge (e.g. 0.05): activation must refuse")
    ap.add_argument("--move-s", type=float, default=3.0)
    ap.add_argument("--hold-s", type=float, default=3.0)
    a = ap.parse_args()
    pose = json.loads(a.pose)
    tmp = Path(tempfile.mkdtemp(prefix="rhw_ros2_"))
    link, report = tmp / "bus", tmp / "truth.json"
    duration = 30.0 + a.move_s + a.hold_s
    emu = subprocess.Popen(
        [a.rhw, "--out", a.out, "hw", "emulate-bus", a.robot, "--emulate", "--link", str(link),
         "--duration", str(duration), "--report", str(report)] + (["--soc", str(a.soc)] if a.soc is not None else []),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )  # fmt: skip
    t0 = time.monotonic()
    while not link.exists():
        if emu.poll() is not None or time.monotonic() - t0 > 60:
            print(emu.stdout.read() if emu.stdout else "", file=sys.stderr)
            raise SystemExit("emulator did not start")
        time.sleep(0.1)
    torque = "false" if a.read_only else "true"
    ack = "false" if a.no_ack else torque
    expect_motion = not (a.read_only or a.no_ack or a.soc is not None)
    # ROS can log more than a pipe buffer before shutdown, especially during discovery.
    launch_log = tempfile.TemporaryFile(mode="w+")
    launch = subprocess.Popen(
        ["ros2", "launch", f"{a.robot}_description", "control.launch.py", "hardware:=feetech", f"port:={link}",
         f"enable_torque:={torque}", f"i_understand_this_moves_hardware:={ack}"],
        stdout=launch_log, stderr=subprocess.STDOUT, text=True, start_new_session=True,
    )  # fmt: skip

    rclpy.init()
    node = Node("rhw_emulator_stand")
    latest: dict[str, float] = {}

    velocity = {}

    def on_js(msg: JointState) -> None:
        velocity.update(zip(msg.name, msg.velocity))
        latest.update(zip(msg.name, msg.position))

    node.create_subscription(JointState, "/joint_states", on_js, 10)
    wheels = a.robot == "c1"
    if wheels:
        publisher = node.create_publisher(Float64MultiArray, "/wheel_velocity_controller/commands", 10)
        ready = publisher.get_subscription_count
    else:
        client = ActionClient(
            node, FollowJointTrajectory, "/joint_trajectory_controller/follow_joint_trajectory"
        )
        ready = client.server_is_ready
    out: dict = {
        "robot": a.robot,
        "read_only": a.read_only,
        "no_ack": a.no_ack,
        "soc": a.soc,
        "emulated": True,
    }
    ok = True
    try:
        deadline = time.monotonic() + 30
        while (not latest or not ready()) and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        if (a.no_ack or a.soc is not None) and not (latest and ready()):
            raise TimeoutError("controllers did not come up")  # expected: the plugin refused
        if not latest or not ready():
            raise RuntimeError("controllers did not come up")
        t_ready = time.monotonic() + 1.0  # the action server can appear just before the controller activates
        while time.monotonic() < t_ready:
            rclpy.spin_once(node, timeout_sec=0.05)
        if wheels:
            end = time.monotonic() + a.move_s
            while time.monotonic() < end:
                publisher.publish(Float64MultiArray(data=list(pose.values())))
                rclpy.spin_once(node, timeout_sec=0.05)
            out["velocity"] = {name: velocity[name] for name in pose}
            # Deactivate under a nonzero command so shutdown cannot mask a missing stop.
            service = node.create_client(
                SetHardwareComponentState, "/controller_manager/set_hardware_component_state"
            )
            request = SetHardwareComponentState.Request(name=f"{a.robot}_system")
            request.target_state.label = "inactive"
            fut = service.call_async(request)
            rclpy.spin_until_future_complete(node, fut, timeout_sec=5)
            out["deactivated"] = bool(fut.result() and fut.result().ok)
        else:
            before = dict(latest)
            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = list(pose)
            pt = JointTrajectoryPoint(positions=[float(pose[n]) for n in pose])
            pt.time_from_start = Duration(sec=int(a.move_s), nanosec=int((a.move_s % 1) * 1e9))
            goal.trajectory.points = [pt]
            fut = client.send_goal_async(goal)
            rclpy.spin_until_future_complete(node, fut, timeout_sec=5)
            out["goal_accepted"] = bool(fut.result() and fut.result().accepted)
            end = time.monotonic() + a.move_s + a.hold_s
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.05)
            err = {n: abs(latest[n] - pose[n]) for n in pose}
            out["max_joint_error_rad"] = round(max(err.values()), 4)
            out["max_motion_rad"] = round(max(abs(latest[n] - before[n]) for n in pose), 4)
    except TimeoutError as e:
        out["refused"] = str(e)
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)
        ok = False
    finally:
        node.destroy_node()
        rclpy.shutdown()
        os.killpg(launch.pid, signal.SIGINT)
        try:
            launch.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(launch.pid, signal.SIGKILL)
            launch.wait()
        launch_log.seek(0)
        log = launch_log.read()
        launch_log.close()
        emu.send_signal(signal.SIGINT)
        emu.communicate(timeout=30)
    truth = json.loads(report.read_text()) if report.exists() else {}
    out["truth_base_z_m"] = {
        "start": (truth.get("base_z_m") or [0])[0],
        "min": min(truth.get("base_z_m") or [0]),
        "max_with_torque": max(truth.get("base_z_with_torque_m") or [0]),
    }
    out["truth_torque_on_at_end"] = truth.get("torque_on")
    out["truth_torque_ever_on"] = truth.get("torque_ever_on")
    out["truth_goal_writes"] = truth.get("goal_writes")
    for key in ("forward_m", "goal_steps", "goal_steps_at_disable"):
        out[key] = truth.get(key)
    zs = truth.get("base_z_m") or [0.0]
    if "error" not in out:
        if (
            not expect_motion
        ):  # torque never enabled and no goal ever written (the robot only settles under gravity)
            ok &= out["truth_torque_ever_on"] is False and out["truth_goal_writes"] == 0
        elif wheels:
            ok &= out["deactivated"] and all(v > 0.5 for v in out["velocity"].values())
            ok &= out["forward_m"] > 0.1 and out["truth_torque_on_at_end"] is False
        else:  # stood back up to (nearly) its start height, joints at the target, torque off after shutdown
            ok &= out["goal_accepted"] and out["max_joint_error_rad"] < 0.15
            ok &= (
                out["truth_base_z_m"]["max_with_torque"] > 0.9 * zs[0]
                and out["truth_torque_on_at_end"] is False
            )
    if a.no_ack:
        ok &= "refusing" in log
    if a.soc is not None:
        ok &= "battery" in log and "charge it" in log
    out["plugin_log"] = [ln for ln in log.splitlines() if "FeetechSystem" in ln or "rhw Feetech" in ln
                         or "torque" in ln.lower() or ("ERROR" in ln and "pal_statistics" not in ln)][:20]  # fmt: skip
    out["pass"] = bool(ok)
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
