# SPDX-License-Identifier: Apache-2.0
"""Data for the static three.js viewer (viewer/): kinematic tree + mesh references."""

from __future__ import annotations

from ..build import BuildResult
from .websim import has_websim


def robot_kind(robot) -> str:
    """What the robot is, in one word, for people choosing it in the viewer."""
    if robot.meta.get("fixed_base"):
        return "test stand"
    if robot.meta.get("biped"):
        return "humanoid"
    if robot.meta.get("snake"):
        return "snake"
    if robot.meta.get("tracked"):
        return "crawler"
    if robot.meta.get("dragon"):
        return "dragon"
    if robot.meta.get("underwater"):
        return "ROV"
    if robot.meta.get("aerial"):
        return "drone"
    n = len(robot.meta.get("legs") or {})
    return {4: "quadruped", 6: "hexapod"}.get(n, "robot")


KIND_ICON = {
    "quadruped": "🐕",
    "humanoid": "🤖",
    "test stand": "🔧",
    "hexapod": "🐜",
    "snake": "🐍",
    "crawler": "🚜",
    "dragon": "🐉",
    "ROV": "🤿",
    "drone": "🚁",
}


def robot_label(robot) -> str:
    """Viewer menu label, e.g. "🐕 Q1 · quadruped" or "🐕 Q1 · quadruped · xl430 servos"."""
    kind = robot_kind(robot)
    name = robot.meta.get("design", robot.name)
    label = f"{KIND_ICON.get(kind, '')} {name.upper() if kind != 'test stand' else name} · {kind}".strip()
    variant = robot.meta.get("variant")
    return f"{label} · {variant} servos" if variant else label


def _visual(v) -> dict:
    return {
        "name": v.name,
        "mesh": v.mesh,
        "xyz": v.pose.xyz.tolist(),
        "quat_wxyz": v.pose.quat.tolist(),
        "rgba": list(v.rgba),
        "kind": v.kind,
    }


def viewer_json(res: BuildResult) -> dict:
    robot = res.robot
    links = {}
    for lk in robot.links:
        links[lk.name] = {
            "visuals": [_visual(v) for v in res.visuals[lk.name]],
            "mass": res.props[lk.name].mass,
        }
    joints = [
        {
            "name": j.name,
            "parent": j.parent,
            "child": j.child,
            "xyz": j.origin.xyz.tolist(),
            "quat_wxyz": j.origin.quat.tolist(),
            "axis": list(j.axis),
            "lower": j.lower,
            "upper": j.upper,
            "actuator": j.actuator,
        }
        for j in robot.topo_joints()
    ]
    return {
        "name": robot.name,
        "title": robot.meta.get("title", robot.name),
        "kind": robot_kind(robot),
        "label": robot_label(robot),
        "status": robot.meta.get("status", "UNVERIFIED"),
        "root": robot.root,
        "links": links,
        "joints": joints,
        "poses": robot.poses,
        "simulate": has_websim(robot),  # websim.json exists (the viewer does not ask for it otherwise)
        # fixtures are drawn in the root link frame, with the robot in the fixture's pose
        "fixtures": [
            {
                "name": fx.name,
                "title": fx.title or fx.name,
                "pose": fx.pose,
                "visuals": [_visual(v) for v in res.fixture_visuals.get(fx.name, [])],
            }
            for fx in robot.fixtures
        ],
    }
