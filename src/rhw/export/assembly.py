# SPDX-License-Identifier: Apache-2.0
"""Generated assembly guide: print list with drawings, servo ID plan, assembly order derived from the
kinematic tree, wiring and first power-on checklist. Regenerated on every build, so it can never
drift from the CAD."""

from __future__ import annotations

import warnings
from collections import Counter
from pathlib import Path

from build123d import Compound, ExportSVG, LineType

from ..build import BuildResult
from .bom import PRINT_RATE_MM3_S


def part_drawing(shape, path: Path, view=(150.0, -200.0, 120.0)) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        visible, hidden = shape.project_to_viewport(view, viewport_up=(0, 0, 1))
    max_dim = max(*Compound(children=visible + hidden).bounding_box().size)
    ex = ExportSVG(scale=100 / max_dim)
    ex.add_layer("Visible")
    ex.add_layer("Hidden", line_color=(0.67, 0.67, 0.67), line_type=LineType.ISO_DOT)
    ex.add_shape(visible, layer="Visible")
    ex.add_shape(hidden, layer="Hidden")
    ex.write(str(path))


def write_assembly(res: BuildResult, out: Path, drawings: bool = True) -> Path:
    robot, cat = res.robot, res.catalog
    out = Path(out)
    (out / "drawings").mkdir(exist_ok=True)
    hw = robot.meta.get("hardware", {})
    ids = {n: c["id"] for n, c in hw.get("joints", {}).items()}
    L = [
        f"# Assembly guide: {robot.meta.get('title', robot.name)}",
        "",
        f"> **Status: {robot.meta.get('status')}.** This guide is GENERATED from the CAD model and has not "
        "been followed on a real build yet. Expect fit problems; please report them (build report issue).",
        "",
        "## 0. Tools",
        "",
        "- FDM printer (bed >= the `printer.bed` in params.yaml), slicer",
        "- Hex keys, small Phillips screwdriver (servo horn screws)",
        "- Soldering iron with heat-set insert tip (if the design uses inserts)",
        "- Multimeter; a current-limited bench supply for the first power-on",
        "",
        "## 1. Print list",
        "",
        "| Part | Qty | Material | Est. time/pc | Notes | Drawing |",
        "|---|---:|---|---:|---|---|",
    ]
    qty = Counter(p.geometry_key for p in res.printed)
    seen = set()
    for lk in robot.links:
        for pp in lk.printed:
            if pp.geometry_key in seen:
                continue
            seen.add(pp.geometry_key)
            info = next(p for p in res.printed if p.geometry_key == pp.geometry_key)
            mat = cat.material(pp.material)
            hours = info.volume_cm3 * mat.effective_fill * 1000 / PRINT_RATE_MM3_S / 3600
            svg = f"drawings/{pp.geometry_key}.svg"
            if drawings:
                part_drawing(pp.make(), out / svg)
            L.append(
                f"| `print/{pp.geometry_key}.stl` | {qty[pp.geometry_key]} | {mat.name} | {hours:.1f} h | "
                f"{pp.notes or ''} | [view]({svg}) |"
            )
    if robot.fixtures:
        L += [
            "",
            "**Tooling** (not part of the robot; checked by `fixture.*` in report.json):",
            "",
            "| Part | Qty | Material | Est. time/pc | Notes | Drawing |",
            "|---|---:|---|---:|---|---|",
        ]
        fq = Counter(p.geometry_key for p in res.fixture_printed)
        done = set()
        for fx in robot.fixtures:
            for pp, _ in fx.parts:
                if pp.geometry_key in done:
                    continue
                done.add(pp.geometry_key)
                info = next(p for p in res.fixture_printed if p.geometry_key == pp.geometry_key)
                mat = cat.material(pp.material)
                hours = info.volume_cm3 * mat.effective_fill * 1000 / PRINT_RATE_MM3_S / 3600
                svg = f"drawings/{pp.geometry_key}.svg"
                if drawings:
                    part_drawing(res.fixture_shapes[pp.geometry_key], out / svg)
                L.append(
                    f"| `print/{pp.geometry_key}.stl` | {fq[pp.geometry_key]} | {mat.name} | {hours:.1f} h | "
                    f"{fx.title}. {pp.notes or ''} | [view]({svg}) |"
                )
    L += [
        "",
        "## 2. Prepare the servos (before mounting anything)",
        "",
        "1. Connect **one servo at a time** to the bus adapter and assign its ID with the vendor tool.",
        "2. Command it to the **centre position (tick 2048)**. Mount horns only at the centre position, "
        "with the joint in the pose below. Calibration then only has to remove small offsets.",
        "3. Label each servo with its ID.",
        "",
        "| Joint | Servo ID | Actuator | Mount the horn with the joint at |",
        "|---|---:|---|---|",
    ]
    zero = robot.poses.get("zero", {})
    for j in robot.topo_joints():
        L.append(
            f"| `{j.name}` | {ids.get(j.name, '?')} | {j.actuator} | {zero.get(j.name, 0.0):+.2f} rad (zero pose) |"
        )
    L += ["", "## 3. Assembly order", ""]
    step = 1
    for name in robot.topo_links():
        lk = robot.link(name)
        parts = [f"`{p.geometry_key}`" for p in lk.printed]
        bought = Counter(p.label or p.item for p in lk.purchased)
        hwc = Counter()
        for p in lk.printed:
            hwc.update(p.hardware)
        L.append(f"**Step {step}: link `{name}`**")
        step += 1
        if parts:
            L.append(f"- Printed: {', '.join(parts)}")
        if bought:
            L.append(
                "- Install: " + ", ".join(f"{k}" + (f" ×{v}" if v > 1 else "") for k, v in bought.items())
            )
        if hwc:
            L.append("- Fasteners: " + ", ".join(f"{cat[k].name} ×{v}" for k, v in hwc.items()))
        for j in robot.children(name):
            L.append(
                f"- Then attach link `{j.child}` to the horn of joint `{j.name}` (servo ID {ids.get(j.name, '?')}), "
                f"range {j.lower:+.2f} … {j.upper:+.2f} rad"
            )
        for p in lk.printed:
            if p.notes:
                L.append(f"- Note ({p.geometry_key}): {p.notes}")
        L.append("")
    if robot.electrical:
        mmd = (out / "electrical.mmd").read_text() if (out / "electrical.mmd").exists() else ""
        L += [
            "## 4. Wiring",
            "",
            "```mermaid",
            mmd.strip(),
            "```",
            "",
            "- The fuse and the main switch / kill key sit directly after the battery. Never bypass them.",
            "- Check the polarity with a multimeter before connecting any servo.",
            "",
        ]
    L += [
        "## 5. Bring-up checklist",
        "",
        f"1. Rehearse every command on the emulator first: `rhw hw scan {robot.name} --emulate`.",
        "2. First power-on from a **current-limited bench supply** (e.g. 12 V, 1 A limit), with the robot lifted or "
        "the bench clamped.",
        f"3. `rhw hw scan {robot.name}`: every expected ID must answer.",
        *(
            [f"4. **{fx.title}**: {fx.usage}" for fx in robot.fixtures[:1]]
            or [
                "4. Hold the mechanism in the zero pose (torque off), then run "
                f"`rhw hw calibrate {robot.name} --pose zero --write`."
            ]
        ),
        f"5. `rhw hw read {robot.name}`: move each joint by hand and confirm the sign matches the viewer sliders.",
        "6. Only then enable torque, using the low `torque_limit` from hardware.yaml.",
        "",
        "See SAFETY.md for verification levels and known risks.",
    ]
    path = out / "assembly.md"
    path.write_text("\n".join(L) + "\n")
    return path
