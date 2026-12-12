# SPDX-License-Identifier: Apache-2.0
"""Bill of materials generated from the model: every placed part, declared fastener and extra item."""

from __future__ import annotations

import csv
import io
from collections import Counter, defaultdict

from ..build import BuildResult

PRINT_RATE_MM3_S = 8.0  # effective volumetric rate incl. travel; rough estimate for a modern FDM printer


def make_bom(res: BuildResult) -> dict:
    counts: Counter = Counter()
    for _, pp in res.purchased:
        counts[pp.item] += 1
    for item_id, n in res.hardware.items():
        counts[item_id] += n
    for item_id, n in res.robot.extra_items.items():
        counts[item_id] += n
    lines = _lines(res, counts, res.printed)
    tooling = _lines(res, res.fixture_hardware, res.fixture_printed)
    for ln in tooling:
        ln["kind"] = "tool:" + ln["kind"]
    return _finish(res, lines, tooling)


def _lines(res: BuildResult, counts: Counter, printed_infos: list) -> list[dict]:
    cat = res.catalog
    lines = []
    for item_id, n in sorted(counts.items(), key=lambda kv: (cat[kv[0]].category, kv[0])):
        it = cat[item_id]
        lines.append(
            {
                "id": item_id,
                "kind": "purchased",
                "category": it.category,
                "name": it.name,
                "qty": n,
                "unit_usd": it.price_usd,
                "total_usd": round(it.price_usd * n, 2),
                "unit_mass_g": round(it.mass * 1000, 2),
                "source": "; ".join(it.sources),
                "price_as_of": it.price_as_of,
                "verified": it.verified,
                "material": "",
                "notes": it.get("notes", "") or "",
            }
        )
    printed = defaultdict(lambda: {"qty": 0, "mass": 0.0, "vol": 0.0, "keys": set()})
    for info in printed_infos:
        g = printed[(info.name, info.material)]
        g["qty"] += 1
        g["mass"] = info.mass_kg  # per piece (variants are mirrors)
        mat = cat.material(info.material)
        g["vol"] = info.volume_cm3 * mat.effective_fill
        g["keys"].add(info.geometry_key)
    for (name, mat_id), g in sorted(printed.items()):
        mat = cat.material(mat_id)
        unit = g["mass"] * mat.price_per_kg_usd
        lines.append(
            {
                "id": name,
                "kind": "printed",
                "category": "printed",
                "name": f"{name} ({mat.name})",
                "qty": g["qty"],
                "unit_usd": round(unit, 2),
                "total_usd": round(unit * g["qty"], 2),
                "unit_mass_g": round(g["mass"] * 1000, 1),
                "source": "print yourself: " + ", ".join(f"print/{k}.stl" for k in sorted(g["keys"])),
                "price_as_of": "material only",
                "verified": False,
                "material": mat_id,
                "print_h": round(g["vol"] * 1000 / PRINT_RATE_MM3_S / 3600, 2),
                "notes": f"est. {g['vol'] * 1000 / PRINT_RATE_MM3_S / 3600:.1f} h/pc",
            }
        )
    return lines


def _summary(lines: list[dict]) -> tuple[float, float, float]:
    total = sum(ln["total_usd"] for ln in lines)
    hours = sum(ln["print_h"] * ln["qty"] for ln in lines if ln["kind"].endswith("printed"))
    grams = sum(ln["unit_mass_g"] * ln["qty"] for ln in lines if ln["kind"].endswith("printed"))
    return total, hours, grams


def _finish(res: BuildResult, lines: list[dict], tooling: list[dict]) -> dict:
    by_cat: dict[str, float] = defaultdict(float)
    for ln in lines:
        by_cat[ln["category"]] += ln["total_usd"]
    total, print_hours, filament_g = _summary(lines)
    t_usd, t_h, t_g = _summary(tooling)
    return {
        "robot": res.robot.name,
        "currency": "USD",
        "lines": lines,
        "tooling": tooling,
        "summary": {
            "total_usd": round(total, 2),
            "by_category_usd": {k: round(v, 2) for k, v in sorted(by_cat.items(), key=lambda kv: -kv[1])},
            "filament_g": round(filament_g, 1),
            "print_hours_est": round(print_hours, 1),
            "total_mass_kg": round(res.total_mass, 4),
            "tooling_usd": round(t_usd, 2),
            "tooling_filament_g": round(t_g, 1),
            "tooling_print_hours_est": round(t_h, 1),
            "disclaimer": "Prices are approximate snapshots (see price_as_of) and exclude shipping, tax, tools and "
            "failed prints. Catalog data is unverified unless marked.",
        },
    }


def _table(lines: list[dict]) -> list[str]:
    out = [
        "| Kind | Item | Qty | Unit $ | Total $ | Unit g | Source | Verified |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for ln in lines:
        out.append(
            f"| {ln['kind']} | {ln['name']} | {ln['qty']} | {ln['unit_usd']:.2f} | {ln['total_usd']:.2f} | "
            f"{ln['unit_mass_g']} | {ln['source']} | {'yes' if ln['verified'] else 'no'} |"
        )
    return out


def bom_csv(bom: dict) -> str:
    buf = io.StringIO()
    cols = [
        "kind",
        "category",
        "id",
        "name",
        "qty",
        "unit_usd",
        "total_usd",
        "unit_mass_g",
        "material",
        "source",
        "price_as_of",
        "verified",
        "notes",
    ]
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for ln in bom["lines"] + bom.get("tooling", []):
        w.writerow(ln)
    return buf.getvalue()


def bom_markdown(bom: dict) -> str:
    s = bom["summary"]
    out = [
        f"# BOM: {bom['robot']}",
        "",
        f"> {s['disclaimer']}",
        "",
        f"**Total ≈ ${s['total_usd']:.0f}** · mass {s['total_mass_kg'] * 1000:.0f} g · "
        f"filament {s['filament_g']:.0f} g · print ≈ {s['print_hours_est']:.0f} h",
        "",
        "| Category | USD |",
        "|---|---:|",
    ]
    out += [f"| {k} | {v:.2f} |" for k, v in s["by_category_usd"].items()]
    out += ["", *_table(bom["lines"])]
    if bom.get("tooling"):
        out += [
            "",
            "## Tooling (not part of the robot, not in the total above)",
            "",
            f"≈ ${s['tooling_usd']:.0f} · filament {s['tooling_filament_g']:.0f} g · "
            f"print ≈ {s['tooling_print_hours_est']:.0f} h",
            "",
            *_table(bom["tooling"]),
        ]
    return "\n".join(out) + "\n"
