# SPDX-License-Identifier: Apache-2.0
"""Command line: `rhw build|check|sweep|list|site|view`."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .catalog import REPO_ROOT


def _overrides(pairs: list[str] | None) -> dict:
    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        if not _:
            raise SystemExit(f"--set expects key=value, got {p!r}")
        out[k] = v
    return out


def cmd_build(a) -> int:
    from .pipeline import run

    rep = run(
        a.robot,
        a.variant,
        _overrides(a.set),
        a.out,
        step=not a.fast,
        sim=not a.no_sim,
        interference=not a.fast,
        ros2=not a.fast,
    )
    s = rep["summary"]
    print(json.dumps({"robot": rep["robot"], "summary": s, "metrics": rep["metrics"]}, indent=2))
    for c in rep["checks"]:
        if c["status"] != "pass":
            print(f"[{c['status'].upper()}] {c['id']}: {c['message']}")
    print(f"-> {Path(a.out) / rep['robot']}/report.md")
    return 0 if (s["ok"] or not a.strict) else 1


def cmd_sweep(a) -> int:
    """Evaluate the design across parameter values (one parameter, comma-separated values)."""
    from .pipeline import run

    key, _, values = a.param.partition("=")
    rows = []
    for v in values.split(","):
        ov = _overrides(a.set)
        ov[key] = v
        rep = run(
            a.robot,
            a.variant,
            ov,
            Path(a.out) / "sweep" / f"{key}={v}",
            step=False,
            sim=not a.no_sim,
            interference=a.interference,
            ros2=False,
        )
        rows.append(
            {"value": v, **rep["metrics"], "fails": rep["summary"]["fail"], "warns": rep["summary"]["warn"]}
        )
    cols = list(rows[0].keys())
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))
    return 0


def cmd_list(a) -> int:
    from .robots import list_robots, list_variants

    for r in list_robots():
        print(r, *(f"(variant: {v})" for v in list_variants(r)))
    return 0


def cmd_site(a) -> int:
    """Assemble a static site: viewer + build outputs of every robot in build/."""
    site = Path(a.site)
    if site.exists():
        shutil.rmtree(site)
    shutil.copytree(REPO_ROOT / "viewer", site)
    robots = []
    for d in sorted(Path(a.out).iterdir()):
        if (d / "robot.json").exists():
            shutil.copytree(
                d, site / "robots" / d.name, ignore=shutil.ignore_patterns("*.step", "ros2", "sweep")
            )
            robots.append(d.name)
    (site / "robots" / "index.json").write_text(json.dumps(robots))
    print(f"site with {robots} -> {site}")
    return 0


def cmd_view(a) -> int:
    import mujoco
    import mujoco.viewer

    m = mujoco.MjModel.from_xml_path(str(Path(a.out) / a.robot / "scene.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    mujoco.viewer.launch(m, d)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="rhw", description="robot-hardware toolkit")
    p.add_argument("--out", default=str(REPO_ROOT / "build"))
    sub = p.add_subparsers(dest="cmd", required=True)

    def robot_args(sp):
        sp.add_argument("robot")
        sp.add_argument("--variant")
        sp.add_argument(
            "--set", action="append", metavar="KEY=VALUE", help="override a parameter (dotted path)"
        )
        sp.add_argument("--no-sim", action="store_true")

    b = sub.add_parser("build", help="generate everything + run checks")
    robot_args(b)
    b.add_argument("--fast", action="store_true", help="skip STEP, interference sweep and ROS 2 package")
    b.add_argument("--strict", action="store_true", help="exit 1 if any check fails")
    b.set_defaults(fn=cmd_build)
    c = sub.add_parser("check", help="= build --strict")
    robot_args(c)
    c.add_argument("--fast", action="store_true")
    c.set_defaults(fn=cmd_build, strict=True)
    s = sub.add_parser("sweep", help="evaluate a parameter sweep, e.g. leg.thigh_length=60,80,100")
    robot_args(s)
    s.add_argument("param")
    s.add_argument("--interference", action="store_true")
    s.add_argument("--json")
    s.set_defaults(fn=cmd_sweep)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    st = sub.add_parser("site", help="assemble static viewer site from build outputs")
    st.add_argument("--site", default=str(REPO_ROOT / "site"))
    st.set_defaults(fn=cmd_site)
    v = sub.add_parser("view", help="open the MuJoCo viewer (needs a display)")
    v.add_argument("robot")
    v.set_defaults(fn=cmd_view)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
