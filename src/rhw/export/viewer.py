# SPDX-License-Identifier: Apache-2.0
"""Data for the static three.js viewer (viewer/): kinematic tree + mesh references."""

from __future__ import annotations

from ..build import BuildResult


def viewer_json(res: BuildResult) -> dict:
    robot = res.robot
    links = {}
    for lk in robot.links:
        links[lk.name] = {
            "visuals": [
                {
                    "name": v.name,
                    "mesh": v.mesh,
                    "xyz": v.pose.xyz.tolist(),
                    "quat_wxyz": v.pose.quat.tolist(),
                    "rgba": list(v.rgba),
                    "kind": v.kind,
                }
                for v in res.visuals[lk.name]
            ],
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
    }
