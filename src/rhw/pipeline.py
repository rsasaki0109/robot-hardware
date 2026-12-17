# SPDX-License-Identifier: Apache-2.0
"""End-to-end pipeline: params -> CAD -> exports -> simulation -> checks -> report.

The report (build/<robot>/report.json) is the primary feedback signal for humans, CI and AI agents.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from . import checks as C
from .build import build_robot
from .catalog import REPO_ROOT, load_catalog
from .export.assembly import write_assembly
from .export.bom import bom_csv, bom_markdown, make_bom
from .export.electrical import mermaid
from .export.isaaclab import isaaclab_cfg
from .export.mjcf import scene_xml, to_mjcf
from .export.ros2 import write_ros2_package
from .export.urdf import to_urdf
from .export.viewer import viewer_json
from .export.websim import websim_json
from .robots import load_robot, robot_module

DEFAULT_OUT = REPO_ROOT / "build"


def run(
    name: str,
    variant: str | None = None,
    overrides: dict[str, Any] | None = None,
    out_root: Path | str = DEFAULT_OUT,
    step: bool = True,
    sim: bool = True,
    interference: bool = True,
    ros2: bool = True,
) -> dict:
    t0 = time.perf_counter()
    cat = load_catalog()
    robot = load_robot(name, variant, overrides, cat)
    out = Path(out_root) / robot.name
    res = build_robot(robot, out, cat, step=step, assembly_step=step)

    (out / f"{robot.name}.urdf").write_text(to_urdf(res, mesh_prefix=""))
    (out / f"{robot.name}.xml").write_text(to_mjcf(res))
    surface = robot.meta["underwater"]["surface_z"] if robot.meta.get("underwater") else None
    (out / "scene.xml").write_text(scene_xml(f"{robot.name}.xml", robot.name, water_surface=surface))
    (out / "scene_rough.xml").write_text(
        scene_xml(f"{robot.name}.xml", robot.name, rough=True, water_surface=surface)
    )
    (out / "isaaclab_cfg.py").write_text(isaaclab_cfg(res))
    if ros2:
        write_ros2_package(res, out / "ros2")
    bom = make_bom(res)
    (out / "bom.json").write_text(json.dumps(bom, indent=2))
    (out / "bom.csv").write_text(bom_csv(bom))
    (out / "bom.md").write_text(bom_markdown(bom))
    (out / "robot.json").write_text(json.dumps(viewer_json(res), indent=1))
    websim_json(robot, out, res)
    if robot.electrical:
        (out / "electrical.mmd").write_text(mermaid(robot.electrical, cat))
    write_assembly(res, out, drawings=step)

    results: list[C.CheckResult] = []
    results += C.check_printability(res)
    results += C.check_bom(bom)
    results += C.check_power(res)
    results += C.check_actuator_models(res)
    results += C.check_policies(res)
    underwater = bool(robot.meta.get("underwater"))
    aerial = bool(robot.meta.get("aerial"))
    if underwater:
        results += C.check_hydrostatics(res)
    if aerial:
        results += C.check_flight(res)
    if interference:
        if (
            underwater or aerial
        ):  # a rigid vehicle: no joints to sweep; parts against parts and the propellers
            results += C.check_parts_overlap(res)
            results += C.check_thruster_flow(res)
        else:
            results += C.check_interference(res)
            results += C.check_fixtures(res)
    custom = getattr(robot_module(robot.meta["design"]), "checks", None)
    if custom:
        results += custom(res)
    stand = walk = None
    if sim:
        from .sim import hold_test, load_scene, stand_test, walk_test

        model = load_scene(out)
        if underwater:
            from .control.swim import MODES, swim_test

            swims = [swim_test(out / "scene.xml", res, mode) for mode in MODES]
            results += C.check_swim(swims, robot)
            walk = {"swim": swims}
        elif aerial:
            from .control.fly import MODES as FLY_MODES
            from .control.fly import fly_test

            flights = [fly_test(out / "scene.xml", res, mode) for mode in FLY_MODES]
            results += C.check_fly(flights, robot)
            walk = {"fly": flights}
        elif robot.meta.get("fixed_base"):
            if "hold" in robot.poses:
                stand = hold_test(model, robot, "hold")
                results += C.check_hold(stand)
                results += C.check_torque(res, stand)
        else:
            stand = stand_test(model, robot)
            if robot.meta.get("legs") or robot.meta.get("biped"):
                walk = walk_test(model, robot, vx=float(robot.meta.get("walk_test_vx", 0.15)))
            results += C.check_sim(stand, walk)
            if robot.meta.get("snake"):
                from .control.serpenoid import MODES, crawl_test

                crawls = [crawl_test(model, robot, mode) for mode in MODES]
                results += C.check_crawl(crawls)
                # the gaits' peak torques take the place of the walk's in the saturation check
                peak = {
                    j: max(c["joint_torque_max"][j] for c in crawls) for j in crawls[0]["joint_torque_max"]
                }
                walk = {"joint_torque_max": peak, "crawl": crawls}
            if robot.meta.get("tracked"):
                from .control.skid import drive_test

                drives = [drive_test(out / "scene.xml", robot, mode) for mode in ("straight", "spin", "step")]
                results += C.check_drive(drives, robot)
                peak = {
                    j: max(d["joint_torque_max"][j] for d in drives) for j in drives[0]["joint_torque_max"]
                }
                walk = {"joint_torque_max": peak, "drive": drives}
            results += C.check_torque(res, stand, walk)

    report = {
        "robot": robot.name,
        "design": robot.meta.get("design"),
        "variant": variant,
        "overrides": overrides or {},
        "status": robot.meta.get("status"),
        "summary": C.summarize(results),
        "metrics": {
            "total_mass_kg": round(res.total_mass, 4),
            "cost_usd": bom["summary"]["total_usd"],
            "filament_g": bom["summary"]["filament_g"],
            "print_hours_est": bom["summary"]["print_hours_est"],
            "dof": sum(
                1 for j in robot.joints if j.actuator
            ),  # actuated; passive wheels and rollers excluded
            "body_size_mm": robot.meta.get("body_size_mm"),
            "stand_height_m": round(stand["z_final"], 4) if stand and "z_final" in stand else None,
            "stand_torque_max_nm": round(max(stand["joint_torque_max"].values()), 3) if stand else None,
            "walk_mean_vx": round(walk["mean_vx"], 3) if walk and "mean_vx" in walk else None,
            **(
                {"crawl_speed_mps": {c["mode"]: round(c["speed_mps"], 3) for c in walk["crawl"]}}
                if walk and "crawl" in walk
                else {}
            ),
            **(
                {
                    "swim_speed_mps": round(walk["swim"][0]["speed_mps"], 3),
                    "turn_rate_rad_s": round(walk["swim"][2]["yaw_rate"], 3),
                }
                if walk and "swim" in walk
                else {}
            ),
            **(
                {
                    "fly_speed_mps": round(walk["fly"][1]["speed_mps"], 3),
                    "turn_rate_rad_s": round(walk["fly"][3]["yaw_rate"], 3),
                }
                if walk and "fly" in walk
                else {}
            ),
            **(
                {
                    "drive_speed_mps": round(walk["drive"][0]["speed_mps"], 3),
                    "spin_rate_rad_s": round(walk["drive"][1]["yaw_rate"], 3),
                }
                if walk and "drive" in walk
                else {}
            ),
        },
        "links": {
            k: {"mass_kg": round(v.mass, 5), "com_m": [round(x, 5) for x in v.com]}
            for k, v in res.props.items()
        },
        "checks": [r.to_dict() for r in results],
        "timings_s": {
            **{k: round(v, 2) for k, v in res.timings.items()},
            "pipeline": round(time.perf_counter() - t0, 2),
        },
        "disclaimer": "Generated from an UNVERIFIED design. Simulation and checks validate the model only; they do "
        "not establish manufacturability or safety of the physical robot.",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    (out / "report.md").write_text(report_markdown(report))
    return report


def report_markdown(rep: dict) -> str:
    s, m = rep["summary"], rep["metrics"]
    icon = {"pass": "✅", "warn": "⚠️", "fail": "❌"}
    out = [
        f"# Design report: {rep['robot']}",
        "",
        f"> **Status: {rep['status']}.** {rep['disclaimer']}",
        "",
        f"Checks: {s['pass']} pass · {s['warn']} warn · {s['fail']} fail",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    out += [f"| {k} | {v} |" for k, v in m.items()]
    out += ["", "| | Check | Result |", "|---|---|---|"]
    for c in rep["checks"]:
        out.append(f"| {icon[c['status']]} | `{c['id']}` | {c['message']} |")
    return "\n".join(out) + "\n"
