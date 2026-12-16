# SPDX-License-Identifier: Apache-2.0
"""Data for the static three.js viewer (viewer/): kinematic tree + mesh references."""

from __future__ import annotations

from ..build import BuildResult
from .websim import has_websim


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
