# SPDX-License-Identifier: Apache-2.0
"""Design-rule checks. Each check returns machine-readable results so humans, CI and AI agents get
the same feedback. Status: pass | warn | fail. A `fail` breaks CI."""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import trimesh

from .build import BuildResult
from .cadlib import place
from .geometry import Pose
from .model import Fixture, Robot, forward_kinematics, site_positions


@dataclass
class CheckResult:
    id: str
    status: str
    message: str
    value: Any = None
    limit: Any = None
    details: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------------- manufacturing
def check_printability(res: BuildResult) -> list[CheckResult]:
    p = res.robot.params.get("printer", {})
    bed = sorted(p.get("bed", [220, 220, 220]))
    out = []
    seen = set()
    for info in res.printed + res.fixture_printed:
        if info.geometry_key in seen:
            continue
        seen.add(info.geometry_key)
        dims = sorted(info.bbox_mm)
        fits = all(d <= b for d, b in zip(dims, bed))
        if not info.valid_solid:
            out.append(CheckResult(f"print.{info.geometry_key}.solid", "fail", "B-rep is not a valid solid"))
        out.append(
            CheckResult(
                f"print.{info.geometry_key}.bed",
                "pass" if fits else "fail",
                f"bbox {info.bbox_mm} mm {'fits' if fits else 'does NOT fit'} printer bed {p.get('bed')}",
                value=list(info.bbox_mm),
                limit=p.get("bed"),
            )
        )
        if not info.watertight:
            out.append(
                CheckResult(
                    f"print.{info.geometry_key}.mesh",
                    "warn",
                    "exported STL is not watertight at the current tessellation (slicers usually "
                    "repair this; mass properties come from the exact B-rep)",
                )
            )
    return out


# ------------------------------------------------------------------------------- interference
def _link_shapes(res: BuildResult) -> dict[str, list]:
    """mm shapes per link, in the link frame, rebuilt from the model (cheap: cached by build)."""
    shapes: dict[str, list] = {}
    cache: dict[str, Any] = {}
    cat = res.catalog
    for lk in res.robot.links:
        lst = []
        for pp in lk.printed:
            if pp.geometry_key not in cache:
                cache[pp.geometry_key] = pp.make()
            lst.append((pp.geometry_key, cache[pp.geometry_key]))
        for pp in lk.purchased:
            item = cat[pp.item]
            if pp.visual is None and not item.dims:
                continue
            key = f"item_{pp.item}"
            if key not in cache:
                from .cadlib import box_visual

                cache[key] = pp.visual() if pp.visual is not None else box_visual(item)
            lst.append((f"{pp.label or key}", place(cache[key], pp.pose)))
        shapes[lk.name] = lst
    return shapes


def sweep_joints(robot) -> list:
    names = robot.meta.get("sweep_joints")
    joints = robot.topo_joints()
    if names:
        return [robot.joint(n) for n in names]
    return joints[:3]


def sweep_poses(robot, n: int = 4) -> list[tuple[str, dict[str, float]]]:
    """Named poses + each sweep joint at its bounds + a grid over the last two sweep joints, or over each
    pair in ``meta.sweep_grids`` (e.g. neighbouring legs' yaw joints, which can swing into each other)."""
    poses = [(name, dict(q)) for name, q in robot.poses.items()]
    base = robot.poses.get("stand") or next(iter(robot.poses.values()), {})
    sj = sweep_joints(robot)
    for j in sj:
        for bound in ("lower", "upper"):
            q = dict(base)
            q[j.name] = getattr(j, bound)
            poses.append((f"sweep {j.name}={bound}", q))
    grids = [[robot.joint(a), robot.joint(b)] for a, b in robot.meta.get("sweep_grids", [])]
    if not grids and len(sj) >= 2:
        grids = [sj[-2:]]
    for ja, jb in grids:
        for a, b in itertools.product(np.linspace(ja.lower, ja.upper, n), np.linspace(jb.lower, jb.upper, n)):
            q = dict(base)
            q[ja.name], q[jb.name] = float(a), float(b)
            poses.append((f"sweep {ja.name}={a:.2f} {jb.name}={b:.2f}", q))
    if len(sj) == 1:
        j = sj[0]
        for a in np.linspace(j.lower, j.upper, 3 * n):
            q = dict(base)
            q[j.name] = float(a)
            poses.append((f"sweep {j.name}={a:.2f}", q))
    return poses


def _moved_links(robot, joints) -> set[str]:
    moved, stack = set(), [j.child for j in joints]
    while stack:
        ln = stack.pop()
        moved.add(ln)
        stack.extend(c.child for c in robot.children(ln))
    return moved


def check_interference(res: BuildResult, min_volume_mm3: float = 5.0) -> list[CheckResult]:
    """Exact (B-rep boolean) interference between links over a joint-space sweep (see ``sweep_poses``) plus
    all named poses. FCL on tessellated meshes is the broad phase. Mating faces (zero-volume contact) pass."""
    robot = res.robot
    link_shapes = _link_shapes(res)
    meshes = {}
    for ln, lst in link_shapes.items():
        parts = []
        for _, s in lst:
            v, f = s.tessellate(0.5, 0.5)
            parts.append(
                trimesh.Trimesh(np.array([[p.X, p.Y, p.Z] for p in v]) * 1e-3, np.array(f), process=False)
            )
        meshes[ln] = trimesh.util.concatenate(parts) if parts else None
    moved = _moved_links(robot, sweep_joints(robot))
    hits: dict[tuple[str, str], dict] = {}
    checked = 0
    for pose_name, q in sweep_poses(robot):
        frames = forward_kinematics(robot, q)
        cm = trimesh.collision.CollisionManager()
        for ln, mesh in meshes.items():
            if mesh is not None:
                cm.add_object(ln, mesh, transform=frames[ln].matrix())
        _, names = cm.in_collision_internal(return_names=True)
        for a, b in sorted(names):
            if pose_name.startswith("sweep") and not (a in moved or b in moved):
                continue
            key = tuple(sorted((a, b)))
            if key in hits:
                continue
            checked += 1
            vol, worst = _brep_overlap(link_shapes[a], frames[a], link_shapes[b], frames[b])
            if vol > min_volume_mm3:
                hits[key] = {"pose": pose_name, "volume_mm3": round(vol, 1), "parts": worst}
    return [
        CheckResult(
            "geom.interference",
            "fail" if hits else "pass",
            f"{len(hits)} interfering link pairs (broad-phase candidates checked exactly: {checked})",
            value=len(hits),
            limit=0,
            details={f"{a}|{b}": v for (a, b), v in hits.items()},
        )
    ]


def _bbox_overlap(a, b) -> bool:
    return (
        a.min.X <= b.max.X
        and b.min.X <= a.max.X
        and a.min.Y <= b.max.Y
        and b.min.Y <= a.max.Y
        and a.min.Z <= b.max.Z
        and b.min.Z <= a.max.Z
    )


def _brep_overlap(shapes_a, pose_a: Pose, shapes_b, pose_b: Pose):
    total, worst, worst_v = 0.0, None, 0.0
    for na, sa in shapes_a:
        wa = place(sa, pose_a)
        bba = wa.bounding_box()
        for nb, sb in shapes_b:
            wb = place(sb, pose_b)
            if not _bbox_overlap(bba, wb.bounding_box()):
                continue
            try:
                inter = wa & wb
                v = float(inter.volume) if inter is not None else 0.0
            except Exception:  # noqa: BLE001 - OCCT booleans can fail on degenerate input
                v = 0.0
            total += v
            if v > worst_v:
                worst, worst_v = (na, nb), v
    return total, worst


# ----------------------------------------------------------------------------- actuators/power
def check_torque(
    res: BuildResult, stand: dict, walk: dict | None = None, margin_required: float = 2.0
) -> list[CheckResult]:
    """Static holding torque (standing robot, or a fixed-base robot holding its "hold" pose) must be
    <= continuous torque / margin_required."""
    out = []
    worst_ratio, worst_joint = 0.0, None
    holding = [j for j in res.robot.joints if j.actuator and not j.wheel]  # a wheel holds no pose
    for j in holding:
        cont = res.catalog[j.actuator].get("performance.continuous_torque")
        tau = stand["joint_torque_max"].get(j.name, 0.0)
        r = tau / cont
        if r > worst_ratio:
            worst_ratio, worst_joint = r, j.name
    margin = 1.0 / worst_ratio if worst_ratio > 0 else float("inf")
    status = "pass" if margin >= margin_required else ("warn" if margin >= 1.0 else "fail")
    msg = (
        f"{stand.get('pose', 'standing')}: continuous-torque margin {margin:.1f}x (worst joint {worst_joint})"
    )
    if not holding:
        msg = "no actuated joint holds a pose (wheels only; their load is in act.walk_saturation)"
    out.append(
        CheckResult(
            "act.stand_torque_margin",
            status,
            msg,
            value=round(margin, 2) if holding else None,
            limit=margin_required,
        )
    )
    if walk is not None:
        sat = []
        for j in res.robot.joints:
            if not j.actuator:
                continue
            stall = res.catalog[j.actuator].get("performance.stall_torque")
            if walk["joint_torque_max"].get(j.name, 0.0) >= 0.98 * stall:
                sat.append(j.name)
        out.append(
            CheckResult(
                "act.walk_saturation",
                "warn" if sat else "pass",
                f"baseline gait: {len(sat)} joints touched the stall-torque limit (transients)",
                value=len(sat),
                details={"joints": sat},
            )
        )
    return out


def check_power(res: BuildResult) -> list[CheckResult]:
    e = res.robot.electrical
    if not e:
        return [CheckResult("elec.power", "warn", "no electrical.yaml")]
    cat = res.catalog
    out = []
    bat = cat[e.get("battery") or e["supply"]]  # battery, or a bench supply (rails then use source: battery)
    vmax = bat.get("electrical.voltage_max")
    ah, c = bat.get("electrical.capacity_ah"), bat.get("electrical.c_rating")
    i_bat_max = ah * c if ah and c else bat.get("electrical.current_max")
    c_burst = bat.get("electrical.c_burst")
    i_bat_burst = ah * c_burst if ah and c_burst else i_bat_max  # short bursts (e.g. a drone's full throttle)
    rail_currents: dict[str, tuple[float, float]] = {}
    # downstream (regulated) rails first, so their load can be reflected onto the battery rail
    order = sorted(e["rails"].items(), key=lambda kv: kv[1]["source"] == "battery")
    for rail_name, rail in order:
        if rail["source"] == "battery":
            v_rail_max = vmax
        else:
            v_rail_max = cat[rail["source"]].get("electrical.voltage_out")
        i_total, i_peak = 0.0, 0.0
        for load in rail["loads"]:
            it = cat[load["item"]]
            qty = load.get("qty", 1)
            vlim = it.get("electrical.voltage_max") or it.get("electrical.voltage_in_max")
            if vlim is not None:
                headroom = (vlim - v_rail_max) / vlim
                status = "fail" if headroom < 0 else ("warn" if headroom < 0.05 else "pass")
                out.append(
                    CheckResult(
                        f"elec.{rail_name}.{load['item']}.voltage",
                        status,
                        f"rail max {v_rail_max} V vs {load['item']} max {vlim} V "
                        f"(headroom {headroom * 100:.0f}%, catalog value, unverified)",
                        value=v_rail_max,
                        limit=vlim,
                    )
                )
            fed = [rn for rn, r in e["rails"].items() if r["source"] == load["item"]]
            if fed:  # regulator: reflect output power to the input side
                eff = it.get("electrical.efficiency", 0.85)
                vout = it.get("electrical.voltage_out")
                vin = bat.get("electrical.voltage_nominal")
                t, pk = rail_currents[fed[0]]
                i_total += qty * t * vout / (vin * eff)
                i_peak += qty * pk * vout / (vin * eff)
            elif it.category == "thruster":
                # current at the thrust the runtime may command (hardware.yaml safety.thrust_limit times full
                # throttle, the larger of forward and reverse) as the peak; ``duty`` of that thrust as typical
                from .thrust import current_at, max_thrust

                lim = float(res.robot.meta.get("hardware", {}).get("safety", {}).get("thrust_limit", 1.0))
                fwd, rev = max_thrust(it)
                pk = max(current_at(it, lim * fwd), current_at(it, -lim * rev))
                duty = load.get("duty", 0.3)
                typ = max(current_at(it, duty * lim * fwd), current_at(it, -duty * lim * rev))
                i_total += qty * typ
                i_peak += qty * pk
                esc = load.get("esc")
                if esc:
                    e_it = cat[esc]
                    evl = e_it.get("electrical.voltage_in_max")
                    out.append(
                        CheckResult(
                            f"elec.{rail_name}.{esc}.voltage",
                            "pass" if evl >= v_rail_max else "fail",
                            f"rail max {v_rail_max} V vs ESC {esc} max {evl} V (catalog value, unverified)",
                            value=v_rail_max,
                            limit=evl,
                        )
                    )
                    full = it.get("electrical.current_max") or round(current_at(it, fwd), 2)
                    e_cont = e_it.get("electrical.current_max_continuous")
                    e_peak = e_it.get("electrical.current_peak")
                    # above continuous but within the ESC's published peak: only bursts of its peak_s are allowed
                    burst = e_peak is not None and e_cont < full <= e_peak
                    out.append(
                        CheckResult(
                            f"elec.{rail_name}.{esc}.current",
                            "pass" if full <= e_cont else ("warn" if burst else "fail"),
                            f"thruster full throttle {full} A vs ESC continuous {e_cont} A"
                            + (
                                f", peak {e_peak} A for {e_it.get('electrical.peak_s')} s: full throttle "
                                "only in short bursts"
                                if burst
                                else ""
                            )
                            + " (catalog values)",
                            value=full,
                            limit=e_cont,
                        )
                    )
            elif it.category == "actuator":
                stall = it.get("electrical.stall_current")
                i_total += qty * stall * load.get("duty", 0.3)
                i_peak += qty * stall
            else:
                typ = it.get("electrical.current_typical", it.get("electrical.current_max", 0.0))
                i_total += qty * typ
                i_peak += qty * it.get("electrical.current_max", typ)
        rail_currents[rail_name] = (i_total, i_peak)
        if rail["source"] == "battery":
            fuse = min((cat[p].get("electrical.rating") for p in rail.get("protection", [])), default=None)
            # thrusters: every one at the commanded thrust limit is ordinary use (full stick), so the peak must hold
            thr = any(cat[ld["item"]].category == "thruster" for ld in rail["loads"])
            # (the peak within the battery's published burst rating, the typical load within its continuous one)
            if thr:
                ok = i_peak <= min(i_bat_burst, fuse or i_bat_burst) and i_total <= i_bat_max
            else:
                ok = i_total <= min(i_bat_max, fuse or i_bat_max)
            status = "pass" if ok else "fail"
            burst_txt = f" ({i_bat_burst:.0f} A burst)" if thr and i_bat_burst != i_bat_max else ""
            out.append(
                CheckResult(
                    f"elec.{rail_name}.current",
                    status,
                    f"typical {i_total:.1f} A, {'all thrusters at the limit' if thr else 'all-stall'} peak "
                    f"{i_peak:.1f} A; battery {i_bat_max:.0f} A{burst_txt}, "
                    f"fuse {fuse} A",
                    value=round(i_total, 2),
                    limit=fuse,
                    details={"peak_all_stall_A": round(i_peak, 1)},
                )
            )
            if fuse and i_peak > fuse and not thr:
                out.append(
                    CheckResult(
                        f"elec.{rail_name}.stall_vs_fuse",
                        "warn",
                        "simultaneous stall of all actuators would blow the fuse (intended: "
                        "the fuse is the last line of defence)",
                        value=round(i_peak, 1),
                        limit=fuse,
                    )
                )
            hours = (ah or 0.0) / max(i_total, 1e-6)
            if ah:
                out.append(
                    CheckResult(
                        "elec.runtime",
                        "pass",
                        f"estimated runtime {hours * 60:.0f} min at typical load",
                        value=round(hours * 60, 1),
                    )
                )
        else:
            imax = cat[rail["source"]].get("electrical.current_max")
            out.append(
                CheckResult(
                    f"elec.{rail_name}.current",
                    "pass" if i_peak <= imax else "fail",
                    f"peak {i_peak:.2f} A vs regulator {imax} A",
                    value=round(i_peak, 2),
                    limit=imax,
                )
            )
    vbat = e["rails"].get("vbat", {})
    if not any(cat[p].category == "power" for p in vbat.get("protection", [])):
        waiver = vbat.get("protection_waiver")
        # an explicit, written reason (electrical.yaml) turns the failure into a warning that stays in the report
        out.append(
            CheckResult(
                "elec.protection",
                "warn" if waiver else "fail",
                f"battery rail has no fuse/switch (waived: {waiver})"
                if waiver
                else "battery rail has no fuse/switch",
            )
        )
    return out


def check_bom(bom: dict) -> list[CheckResult]:
    missing = [r["id"] for r in bom["lines"] if r["unit_usd"] is None or not r["source"]]
    unverified = [r["id"] for r in bom["lines"] if r["kind"] == "purchased" and not r["verified"]]
    return [
        CheckResult(
            "bom.complete",
            "fail" if missing else "pass",
            f"{len(missing)} BOM lines without price/source",
            value=len(missing),
            details={"ids": missing},
        ),
        CheckResult(
            "bom.verified",
            "warn" if unverified else "pass",
            f"{len(unverified)} purchased items have unverified catalog data",
            value=len(unverified),
        ),
    ]


def check_crawl(crawls: list[dict], min_progress: float = 0.05) -> list[CheckResult]:
    """Snakes (``meta.snake``): each open-loop serpenoid gait must move the body at least ``min_progress`` m in
    its intended direction (left for sidewind/roll, head first for vertical) on the flat floor."""
    out = []
    for c in crawls:
        ok = c["progress_m"] > min_progress
        out.append(
            CheckResult(
                f"sim.crawl.{c['mode']}",
                "pass" if ok else "fail",
                f"{c['mode']}: moved {c['progress_m']:.2f} m in its direction in {c['duration']} s "
                f"({c['speed_mps'] * 100:.1f} cm/s; forward {c['forward_m']:+.2f} m, lateral {c['lateral_m']:+.2f} m)",
                value=round(c["progress_m"], 4),
                limit=min_progress,
            )
        )
    return out


# --------------------------------------------------------------------------------- underwater
def _overlap_mm3(a, b) -> float:
    if not _bbox_overlap(a.bounding_box(), b.bounding_box()):
        return 0.0
    inter = a & b
    return float(inter.volume) if inter is not None else 0.0


def check_parts_overlap(res: BuildResult, min_volume_mm3: float = 5.0) -> list[CheckResult]:
    """Rigid robots (no joints to sweep): every pair of parts of the root link, printed and purchased (catalog
    visuals), must not overlap. Mating faces (zero-volume contact) pass."""
    shapes = _link_shapes(res)[res.robot.root]
    hits = {}
    for (na, sa), (nb, sb) in itertools.combinations(shapes, 2):
        v = _overlap_mm3(sa, sb)
        if v > min_volume_mm3:
            hits[f"{na}|{nb}"] = round(v, 1)
    return [
        CheckResult(
            "geom.parts",
            "fail" if hits else "pass",
            f"{len(hits)} overlapping part pairs among {len(shapes)} parts",
            value=len(hits),
            limit=0,
            details=hits,
        )
    ]


def check_thruster_flow(
    res: BuildResult, min_volume_mm3: float = 1.0, tip_mm: float = 0.5
) -> list[CheckResult]:
    """Propeller clearance. A thruster's propeller disc, swept one thruster length beyond both ends (inflow and
    jet), must be clear of every other part (frame, hull, other thrusters). A rotor (an item with
    ``performance.propeller``) must turn freely: its swept disc (propeller diameter + ``tip_mm`` radially, hub
    height) clear of everything but its own motor and propeller (``Thruster.own``)."""
    from build123d import Cylinder

    robot, cat = res.robot, res.catalog
    shapes = _link_shapes(res)
    out = []
    for t in robot.thrusters:
        it = cat[t.item]
        prop = it.get("performance.propeller")
        if prop:
            pg = cat[prop].get("geometry")
            col = place(Cylinder(pg["diameter"] / 2 + tip_mm, pg["hub_height"]), t.pose)
            what = f"propeller disc ({pg['diameter']:.0f} mm + {tip_mm} mm tip clearance)"
        else:
            g = it.get("geometry")
            col = place(Cylinder(g["propeller_diameter"] / 2, 3 * g["length"]), t.pose)
            what = f"propeller column ({g['propeller_diameter']:.0f} mm, 3 thruster lengths)"
        own = set(t.own) or {t.name}
        hits = {}
        for n, s in shapes[t.link]:
            if n in own:
                continue
            v = _overlap_mm3(col, s)
            if v > min_volume_mm3:
                hits[n] = round(v, 1)
        out.append(
            CheckResult(
                f"thruster.flow.{t.name}",
                "fail" if hits else "pass",
                f"{t.name}: {what} " + ("blocked by " + ", ".join(hits) if hits else "clear"),
                value=len(hits),
                limit=0,
                details=hits,
            )
        )
    return out


def check_flight(res: BuildResult) -> list[CheckResult]:
    """Multirotors (``meta.aerial``): thrust-to-weight at the allowed thrust, the busiest rotor's hover thrust
    (the mixer also balances an off-centre centre of gravity), the mass class (``meta.fly.mass_class_kg``) and the
    hover endurance on one battery. Thrust and current are the catalog's published points through ``rhw.thrust``
    (UNVERIFIED)."""
    from .control.fly import G, make_controller

    robot, cat = res.robot, res.catalog
    f = robot.meta["fly"]
    ctl = make_controller(res)
    w = ctl.mass * G
    tw = float(np.sum(ctl.hi)) / w
    out = [
        CheckResult(
            "flight.thrust_to_weight",
            "pass" if tw >= f["thrust_to_weight_min"] else "fail",
            f"thrust {np.sum(ctl.hi):.2f} N at the allowed limit vs weight {w:.3f} N ({ctl.mass * 1e3:.1f} g): "
            f"{tw:.2f} (want >= {f['thrust_to_weight_min']})",
            value=round(tw, 3),
            limit=f["thrust_to_weight_min"],
        )
    ]
    hover = ctl.P @ np.array([w, 0, 0, 0])
    frac = hover / ctl.hi
    worst = float(np.max(frac))
    lim = f["hover_throttle_max"]
    out.append(
        CheckResult(
            "flight.hover_throttle",
            "pass" if worst <= lim and np.min(hover) > 0 else ("warn" if worst <= 0.75 else "fail"),
            f"hover thrust per rotor {', '.join(f'{n} {h:.3f} N' for n, h in zip(ctl.names, hover, strict=True))}; "
            f"busiest at {100 * worst:.0f} % of its allowed thrust (want <= {100 * lim:.0f} %; the rest is "
            "for control and climbing)",
            value=round(worst, 3),
            limit=lim,
        )
    )
    mc = f["mass_class_kg"]
    out.append(
        CheckResult(
            "flight.mass_class",
            "pass" if ctl.mass < mc else "fail",
            f"take-off mass {ctl.mass * 1e3:.1f} g vs the {mc * 1e3:.0f} g design class (CAD and catalog masses; "
            "weigh the real one: the legal threshold applies to the real aircraft)",
            value=round(ctl.mass, 4),
            limit=mc,
        )
    )
    # endurance: hover on the battery model (rhw.battery: open-circuit voltage curve and internal resistance,
    # ASSUMPTIONS) until 80 % depth of discharge or the cell's minimum voltage under load
    from .battery import Battery
    from .control.fly import other_current
    from .thrust import KGF

    e = robot.electrical or {}
    bat_item = cat[e.get("battery") or robot.params.get("battery")]
    bat = Battery(bat_item)
    ah = bat_item.get("electrical.capacity_ah")
    mot = cat[robot.thrusters[0].item]
    eff, v_ref = mot.get("performance.efficiency_g_per_w"), mot.get("performance.voltage")
    i_other = other_current(robot, cat)
    p_hover = float(np.sum(hover)) / KGF * 1e3 / eff
    t, dt, reason = 0.0, 1.0, "80 % of the capacity"
    v0, i0 = bat.terminal(p_hover, i_other)
    while bat.soc > 0.2:
        v, i = bat.terminal(p_hover, i_other)
        if v < bat.v_min:
            reason = f"the cell's {bat.v_min:.2f} V minimum under load"
            break
        bat.soc -= i * dt / bat.capacity_c
        t += dt
    minutes = t / 60
    v_end, i_end = bat.terminal(p_hover, i_other)
    out.append(
        CheckResult(
            "flight.endurance",
            "pass" if minutes >= f["endurance_min"] else "fail",
            f"hover {p_hover:.1f} W of rotor power (published efficiency; it over-estimates part-throttle power): "
            f"{i0:.1f} A at {v0:.2f} V on a full battery, {i_end:.1f} A at {v_end:.2f} V at the end; {minutes:.1f} min "
            f"to {reason} of {ah * 1e3:.0f} mAh (want >= {f['endurance_min']} min; battery model ASSUMED)",
            value=round(minutes, 2),
            limit=f["endurance_min"],
            details={"soc_end": round(bat.soc, 3)},
        )
    )
    # full throttle at the end of that hover: thrust ~ V^2 at the sagging terminal voltage
    t_ref = float(np.sum(ctl.hi))
    v = bat.ocv()
    for _ in range(50):
        thrust = t_ref * (v / v_ref) ** 2
        v, _ = bat.terminal(thrust / KGF * 1e3 / eff, i_other)
    thrust = t_ref * (v / v_ref) ** 2
    tw_low = thrust / w
    lim = f["thrust_to_weight_low_min"]
    out.append(
        CheckResult(
            "flight.thrust_low_battery",
            "pass" if tw_low >= lim else "fail",
            f"full throttle at the end of the hover: the battery sags to {v:.2f} V, thrust {thrust:.2f} N, "
            f"thrust/weight {tw_low:.2f} (want >= {lim}; {tw:.2f} at the reference {v_ref} V)",
            value=round(tw_low, 3),
            limit=lim,
        )
    )
    return out


def check_fly(flights: list[dict], robot) -> list[CheckResult]:
    """Multirotors: the simulated flights (``rhw.control.fly.fly_test``) reach and hold the commands."""
    f = robot.meta["fly"]
    out = []
    by = {r["mode"]: r for r in flights}
    if "takeoff" in by:
        r = by["takeoff"]
        ok = abs(r["z_error"]) < 0.05 and r["xy_drift_m"] < 0.15 and r["max_tilt_late_deg"] < 5
        out.append(
            CheckResult(
                "sim.fly.takeoff",
                "pass" if ok else "fail",
                f"take-off to {r['z_target']:.2f} m: at {r['z_final']:.3f} m after {r['duration']} s, drift "
                f"{r['xy_drift_m'] * 100:.1f} cm, tilt {r['max_tilt_late_deg']:.1f} deg in the second half",
                value=round(r["z_error"], 4),
                limit=0.05,
            )
        )
    for mode, key, want in (("forward", "speed_mps", f["speed"]), ("side", "side_mps", f["speed"])):
        if mode in by:
            r = by[mode]
            v = r[key]
            ok = v >= 0.8 * want and r["z_dev_max"] < 0.15 and not r["touched_floor"]
            out.append(
                CheckResult(
                    f"sim.fly.{mode}",
                    "pass" if ok else "fail",
                    f"{mode}: {v:.2f} m/s for a {want} m/s command (want >= 80 %), altitude within "
                    f"{r['z_dev_max'] * 100:.1f} cm, max tilt {r['max_tilt_deg']:.1f} deg",
                    value=round(v, 3),
                    limit=0.8 * want,
                )
            )
    if "turn" in by:
        r = by["turn"]
        ok = abs(r["yaw_rate"] - f["yaw_rate"]) <= 0.15 * f["yaw_rate"] and r["xy_drift_m"] < 0.2
        out.append(
            CheckResult(
                "sim.fly.turn",
                "pass" if ok else "fail",
                f"turn: {r['yaw_rate']:.2f} rad/s for {f['yaw_rate']} rad/s (want within 15 %), drift "
                f"{r['xy_drift_m'] * 100:.1f} cm",
                value=round(r["yaw_rate"], 3),
                limit=f["yaw_rate"],
            )
        )
    for mode in ("up", "down"):
        if mode in by:
            r = by[mode]
            ok = abs(r["z_error"]) < 0.05 and not r["touched_floor"]
            out.append(
                CheckResult(
                    f"sim.fly.{mode}",
                    "pass" if ok else "fail",
                    f"{mode} {f['climb']} m: {r['z_error'] * 100:+.1f} cm from the target after {r['duration']} s",
                    value=round(r["z_error"], 4),
                    limit=0.05,
                )
            )
    if "land" in by:
        r = by["land"]
        vz = r["touchdown_vz"]
        vmax = f["touchdown_vz_max"]
        ok = r["touched_floor"] and vz is not None and abs(vz) <= vmax and r["tilt_final_deg"] < 10
        out.append(
            CheckResult(
                "sim.fly.land",
                "pass" if ok else "fail",
                (
                    f"land from {r['z0']:.2f} m through the ground effect: touched down at {abs(vz):.2f} m/s "
                    f"(want <= {vmax}), {r['tilt_final_deg']:.1f} deg after {r['duration']} s"
                )
                if vz is not None
                else f"land: did not reach the floor in {r['duration']} s",
                value=None if vz is None else round(abs(vz), 3),
                limit=vmax,
            )
        )
    if "low_battery" in by:
        r = by["low_battery"]
        ok = abs(r["z_error"]) < 0.05 and not r["touched_floor"]
        out.append(
            CheckResult(
                "sim.fly.low_battery",
                "pass" if ok else "fail",
                f"up {f['climb']} m from a battery at {100 * f['low_soc']:.0f} %: {r['z_error'] * 100:+.1f} cm from the "
                f"target after {r['duration']} s, the battery down to {r['voltage_min']:.2f} V",
                value=round(r["z_error"], 4),
                limit=0.05,
            )
        )
    if "recover" in by:
        r = by["recover"]
        drop = r["z0"] - r["z_min"]
        ok = r["tilt_final_deg"] < 5 and drop < 0.3 and not r["touched_floor"]
        out.append(
            CheckResult(
                "sim.fly.recover",
                "pass" if ok else "fail",
                f"kicked to 8 rad/s roll rate at hover: max tilt {r['max_tilt_deg']:.0f} deg, level again "
                f"({r['tilt_final_deg']:.1f} deg) after {r['duration']} s, lost {drop * 100:.1f} cm of altitude",
                value=round(drop, 4),
                limit=0.3,
            )
        )
    return out


def check_hydrostatics(res: BuildResult) -> list[CheckResult]:
    """Underwater robots (``meta.underwater``): trimmed slightly positive (it surfaces if power fails), the centre
    of buoyancy above the centre of gravity (self-righting), level at rest, small pitch from the commanded
    thrust, and the depth the parts allow. Displacement and masses are catalog and CAD values (UNVERIFIED): a real
    vehicle is trimmed in water with the ballast and floats."""
    from .control.swim import make_controller
    from .hydro import hydrostatics

    hs = hydrostatics(res)
    out = []
    w, net, bg = hs["weight_n"], hs["net_buoyancy_n"], hs["bg_m"]
    f = net / w
    status = "fail" if (f < 0 or f > 0.10) else ("warn" if not 0.005 <= f <= 0.05 else "pass")
    out.append(
        CheckResult(
            "hydro.trim",
            status,
            f"net buoyancy {net:+.2f} N ({100 * f:+.1f} % of the weight {w:.1f} N; want +0.5..+5 %): "
            f"displacement {hs['volume_m3'] * 1e3:.2f} L, mass {hs['mass_kg']:.3f} kg",
            value=round(f, 4),
            limit=[0.005, 0.05],
            details={"parts_displacement_L": {n: round(v * 1e3, 4) for n, v, _ in hs["parts"]}},
        )
    )
    out.append(
        CheckResult(
            "hydro.stability",
            "pass" if bg >= 0.010 else ("warn" if bg > 0 else "fail"),
            f"centre of buoyancy {bg * 1000:.1f} mm above the centre of gravity (want >= 10 mm); righting moment "
            f"{w * bg:.2f} N m/rad",
            value=round(bg, 5),
            limit=0.010,
        )
    )
    dx, dy = hs["cob"][0] - hs["cog"][0], hs["cob"][1] - hs["cog"][1]
    pitch = float(np.degrees(np.arctan2(dx, max(bg, 1e-9))))
    roll = float(np.degrees(np.arctan2(dy, max(bg, 1e-9))))
    worst = max(abs(pitch), abs(roll))
    out.append(
        CheckResult(
            "hydro.trim_angle",
            "pass" if worst <= 5.0 else "fail",
            f"at rest: pitch {pitch:+.1f} deg, roll {roll:+.1f} deg (want <= 5)",
            value=round(worst, 2),
            limit=5.0,
        )
    )
    # static pitch/roll from the largest commanded wrench on each axis, against the righting moment
    ctl = make_controller(res)
    tilt = {}
    cog = hs["cog"]
    fz_max = float(np.sum(ctl.hi[ctl.P[:, 1] > 1e-9]))  # every vertical thruster at its limit
    for axis, wrench in (
        ("surge", np.array([ctl.surge_max * ctl.fx_max[1], 0, 0, 0])),
        ("back", np.array([-ctl.back_max * ctl.fx_max[0], 0, 0, 0])),
        ("heave", np.array([0, fz_max, 0, 0])),
    ):
        fth = np.clip(ctl.P @ wrench, ctl.lo, ctl.hi)
        m = np.zeros(3)
        for t, fi in zip(res.robot.thrusters, fth, strict=True):
            m += np.cross(np.asarray(t.pose.xyz) - cog, t.pose.R[:, 2] * fi)
        tilt[axis] = float(np.degrees(np.arcsin(min(1.0, np.hypot(m[0], m[1]) / max(w * bg, 1e-9)))))
    worst = max(tilt.values())
    out.append(
        CheckResult(
            "hydro.thrust_tilt",
            "pass" if worst <= 10.0 else "fail",
            f"static tilt from thrust: surge {tilt['surge']:.1f} deg, back {tilt['back']:.1f} deg, full heave {tilt['heave']:.1f} deg (want <= 10)",
            value=round(worst, 2),
            limit=10.0,
        )
    )
    depths = {}
    for _, pp in res.purchased:
        it = res.catalog[pp.item]
        dmax = it.get("geometry.depth_rating_m") or it.get("performance.max_depth_m")
        if dmax:
            depths[pp.item] = float(dmax)
    if depths:
        lim = min(depths, key=depths.get)
        out.append(
            CheckResult(
                "hydro.depth",
                "pass",
                f"deepest dive the parts allow: {depths[lim]:.0f} m ({lim}; published ratings, UNVERIFIED: "
                "the assembled hull must be vacuum-tested before every dive)",
                value=depths[lim],
                details=depths,
            )
        )
    return out


def check_swim(swims: list[dict], robot) -> list[CheckResult]:
    """Underwater robots: the MuJoCo swim runs (``rhw.control.swim.swim_test``)."""
    s = robot.meta["swim"]
    by = {d["mode"]: d for d in swims}
    out = []
    for mode, sign in (("forward", 1), ("back", -1)):
        r = by[mode]
        want = s["speed"] if sign > 0 else s.get("speed_back", 0.7 * s["speed"])
        drift = abs(np.degrees(r["yaw_rad"]))
        ok = (
            sign * r["speed_mps"] >= want and drift < 10 and r["max_tilt_deg"] <= 15 and r["z_dev_max"] <= 0.1
        )
        out.append(
            CheckResult(
                f"sim.swim.{mode}",
                "pass" if ok else "fail",
                f"{mode}: {r['speed_mps']:+.2f} m/s (want {sign * want:+.2f}), heading drift {drift:.1f} deg, "
                f"max tilt {r['max_tilt_deg']:.1f} deg (<= 15), depth held to {r['z_dev_max'] * 100:.1f} cm (<= 10)",
                value=round(r["speed_mps"], 4),
                limit=round(sign * want, 4),
            )
        )
    r = by["turn"]
    want = r["command"]["yaw_rate"]
    ok = r["yaw_rate"] >= 0.8 * want and r["z_dev_max"] <= 0.1
    out.append(
        CheckResult(
            "sim.swim.turn",
            "pass" if ok else "fail",
            f"turn: {r['yaw_rate']:.2f} rad/s of {want:.2f} commanded, depth held to {r['z_dev_max'] * 100:.1f} cm",
            value=round(r["yaw_rate"], 4),
            limit=round(0.8 * want, 4),
        )
    )
    for mode in ("up", "down"):
        r = by[mode]
        ok = abs(r["z_error"]) <= 0.03 and r["max_tilt_deg"] <= 15
        out.append(
            CheckResult(
                f"sim.swim.{mode}",
                "pass" if ok else "fail",
                f"{mode} {s['depth_step']} m: final error {r['z_error'] * 100:+.1f} cm (<= 3) after "
                f"{r['duration']:.0f} s, max tilt {r['max_tilt_deg']:.1f} deg",
                value=round(r["z_error"], 4),
                limit=0.03,
            )
        )
    r = by["hold"]
    ok = r["z_dev_max"] <= 0.03 and r["max_tilt_deg"] <= 5
    out.append(
        CheckResult(
            "sim.swim.hold",
            "pass" if ok else "fail",
            f"hover {r['duration']:.0f} s: depth within {r['z_dev_max'] * 100:.1f} cm (<= 3), max tilt "
            f"{r['max_tilt_deg']:.1f} deg (<= 5), drifted {abs(r['forward_m']) * 100:.0f} cm",
            value=round(r["z_dev_max"], 4),
            limit=0.03,
        )
    )
    r = by["righting"]
    ok = r["tilt_final_deg"] <= 10
    out.append(
        CheckResult(
            "sim.swim.righting",
            "pass" if ok else "fail",
            f"released on its side with the thrusters off: {r['tilt_final_deg']:.1f} deg after {r['duration']:.0f} s "
            "(<= 10; hydrostatics alone)",
            value=round(r["tilt_final_deg"], 2),
            limit=10.0,
        )
    )
    return out


def check_drive(drives: list[dict], robot, min_fraction: float = 0.5) -> list[CheckResult]:
    """Tracked robots (``meta.tracked``): driving straight must reach ``min_fraction`` of the commanded speed with
    little drift, turning on the spot ``min_fraction`` of the kinematic yaw rate (tracks slip when they turn),
    and the robot must drive onto a step of ``meta.tracked.step_height`` and on past its edge."""
    from .control.skid import spin_rate

    t = robot.meta["tracked"]
    by = {d["mode"]: d for d in drives}
    out = []
    s = by["straight"]
    drift = abs(np.degrees(s["yaw_rad"]))
    ok = s["speed_mps"] >= min_fraction * t["speed"] and drift < 5.0
    out.append(
        CheckResult(
            "sim.drive.straight",
            "pass" if ok else "fail",
            f"straight: {s['speed_mps']:.3f} m/s of {t['speed']} commanded, heading drift {drift:.1f} deg",
            value=round(s["speed_mps"], 4),
            limit=min_fraction * t["speed"],
        )
    )
    w, want = by["spin"], spin_rate(robot)
    out.append(
        CheckResult(
            "sim.drive.spin",
            "pass" if w["yaw_rate"] >= min_fraction * want else "fail",
            f"turn on the spot: {w['yaw_rate']:.2f} rad/s (tracks at the test speed: {want:.2f} rad/s without slip), "
            f"centre moved {np.hypot(w['forward_m'], w['lateral_m']) * 100:.1f} cm",
            value=round(w["yaw_rate"], 4),
            limit=round(min_fraction * want, 4),
        )
    )
    st, h = by["step"], t["step_height"]
    ok = st["rise_m"] >= 0.8 * h and st["forward_m"] >= t["front_x"] + 0.15
    out.append(
        CheckResult(
            "sim.drive.step",
            "pass" if ok else "fail",
            f"step {h * 1000:.0f} mm: body rose {st['rise_m'] * 1000:.0f} mm, drove {st['forward_m']:.2f} m "
            f"(max pitch/roll {st['max_tilt_deg']:.0f} deg)",
            value=round(st["rise_m"], 4),
            limit=round(0.8 * h, 4),
        )
    )
    return out


def check_sim(stand: dict, walk: dict | None) -> list[CheckResult]:
    out = [
        CheckResult(
            "sim.stand.height_drop",
            "pass" if stand["height_drop"] < 0.01 else "fail",
            f"base sank {stand['height_drop'] * 1000:.1f} mm while standing",
            value=stand["height_drop"],
            limit=0.01,
        ),
        CheckResult(
            "sim.stand.tilt",
            "pass" if stand["max_tilt_deg"] < 3 else "fail",
            f"max tilt {stand['max_tilt_deg']:.2f} deg while standing",
            value=stand["max_tilt_deg"],
            limit=3,
        ),
        CheckResult(
            "sim.stand.contacts",
            "pass" if not stand["non_foot_contacts"] else "fail",
            f"{len(stand['non_foot_contacts'])} non-foot contacts while standing",
            details={"pairs": stand["non_foot_contacts"]},
        ),
    ]
    if walk is not None:
        ok = not walk["fallen"] and walk["distance_x"] > 0.05
        out.append(
            CheckResult(
                "sim.walk",
                "pass" if ok else "fail",
                f"baseline gait vx={walk['command_vx']}: moved {walk['distance_x']:.2f} m in "
                f"{walk['duration']} s, max tilt {walk['max_tilt_deg']:.1f} deg",
                value=walk["distance_x"],
                details={"fallen": walk["fallen"]},
            )
        )
    return out


def check_actuator_models(res: BuildResult) -> list[CheckResult]:
    out = []
    for a in sorted({j.actuator for j in res.robot.joints if j.actuator}):
        ident = res.catalog[a].get("sim_identified")
        out.append(
            CheckResult(
                f"act.{a}.model",
                "pass" if ident else "warn",
                f"sim gains identified on hardware ({ident['bench']}, {ident['date']})"
                if ident
                else "sim gains are guesses: run the bench1 sysid procedure (docs/bringup.md)",
            )
        )
    return out


def check_hold(hold: dict, max_err: float = 0.05) -> list[CheckResult]:
    e = hold["max_tracking_error_rad"]
    return [
        CheckResult(
            "sim.hold.tracking",
            "pass" if e <= max_err else "fail",
            f"holding pose '{hold['pose']}': steady-state error {e:.3f} rad (estimated servo model)",
            value=round(e, 4),
            limit=max_err,
        )
    ]


# ----------------------------------------------------------------------------------- fixtures
TICKS_PER_RAD = 4096 / (2 * np.pi)


def fixture_angle_errors(robot: Robot, fx: Fixture, eps: float = 1e-6) -> dict:
    """Worst-case joint-angle error of a fixture that holds sites to a tolerance (linearised).

    Linearises the located site positions s(q) around the fixture pose (numeric Jacobian J), so dq = pinv(J) ds.
    Each locator moves its site independently by up to its tolerance per axis; the base sits in the fixture
    with ONE rigid error (x, y: base_tol_mm, z: base_z_tol_mm, roll/pitch: base_tilt_tol, yaw: base_yaw_tol)
    that moves all sites together (G maps it to site displacements); a part with its own rigid error
    (Fixture.part_errors, e.g. across a bolted joint) moves the sites it holds. The bound
    |dq| <= |pinv(J)| @ loc_tol + sum |pinv(J) G| @ rigid_tol is the exact worst case over these boxes.
    Joints whose column is not determined (rank deficit) are reported as unconstrained.
    """
    q0 = dict(robot.poses[fx.pose])
    by_child = {j.child: j for j in robot.joints}
    names: list[str] = []
    for loc in fx.locators:
        chain, ln = [], loc.link
        while ln in by_child:
            chain.append(by_child[ln].name)
            ln = by_child[ln].parent
        names += [n for n in reversed(chain) if n not in names]
    keys = [f"{loc.link}/{loc.site}" for loc in fx.locators]

    def f(q):
        sp = site_positions(robot, q)
        return np.concatenate([sp[k] for k in keys])

    p0 = f(q0)
    J = np.zeros((len(p0), len(names)))
    for i, n in enumerate(names):
        qa, qb = dict(q0), dict(q0)
        qa[n] = q0.get(n, 0.0) + eps
        qb[n] = q0.get(n, 0.0) - eps
        J[:, i] = (f(qa) - f(qb)) / (2 * eps)
    # locators: independent per site axis. Base: ONE rigid motion of the robot base in the fixture (translation
    # v, rotation w about the base origin), which moves every located site by v + w x p (in base axes).
    loc_tol = np.concatenate(
        [np.broadcast_to(np.asarray(loc.tol_mm, float), 3).clip(0.0) * 1e-3 for loc in fx.locators]
    )

    def rigid(rows, pivot):
        """Site displacements per unit rigid motion (v, w about ``pivot``) of the sites in ``rows``."""
        G = np.zeros((len(p0), 6))
        for k in rows:
            px, py, pz = p0[3 * k : 3 * k + 3] - pivot
            G[3 * k : 3 * k + 3, :3] = np.eye(3)
            G[3 * k : 3 * k + 3, 3:] = [[0.0, pz, -py], [-pz, 0.0, px], [py, -px, 0.0]]  # w x p
        return G

    def bound(t, tz, tilt, yaw):
        return np.array([t * 1e-3, t * 1e-3, tz * 1e-3, tilt, tilt, yaw]).clip(0.0)

    rigid_errors = [
        (
            rigid(range(len(fx.locators)), np.zeros(3)),
            bound(fx.base_tol_mm, fx.base_z_tol_mm, abs(fx.base_tilt_tol), abs(fx.base_yaw_tol)),
        )
    ]
    for part, pe in fx.part_errors.items():
        rows = [k for k, loc in enumerate(fx.locators) if loc.part == part]
        rigid_errors.append(
            (
                rigid(rows, np.asarray(pe.pivot_mm, float) * 1e-3),
                bound(pe.tol_mm, pe.z_tol_mm, pe.tilt, pe.yaw),
            )
        )
    sv = np.linalg.svd(J, compute_uv=False)
    rank = int(np.sum(sv > 1e-6 * max(sv.max(), 1e-12)))
    P = np.linalg.pinv(J)
    err = np.abs(P) @ loc_tol + sum(np.abs(P @ G) @ tol for G, tol in rigid_errors)
    unconstrained = []
    if rank < len(names):
        # columns not in the row space of J cannot be recovered from the located sites
        _, _, vt = np.linalg.svd(J)
        null = vt[rank:]
        unconstrained = [n for i, n in enumerate(names) if np.abs(null[:, i]).max() > 1e-6]
    return {
        "joints": {n: float(e) for n, e in zip(names, err)},
        "unconstrained": unconstrained,
        "cond": float(sv.max() / max(sv.min(), 1e-12)),
    }


INSERTION_STEP_MM = 10.0


def check_fixtures(res: BuildResult, min_volume_mm3: float = 1.0) -> list[CheckResult]:
    """Fixture rules: (1) holds the robot without interference, (2) the robot can be lowered into it
    (no interference along +z), (3) the worst-case joint-angle error it allows is within its requirement."""
    robot = res.robot
    if not robot.fixtures:
        return []
    out = []
    link_shapes = _link_shapes(res)
    for fx in robot.fixtures:
        jig = [(pp.name, place(res.fixture_shapes[pp.geometry_key], pose)) for pp, pose in fx.parts]
        q = robot.poses[fx.pose]
        # Lower the robot from above until it clears the fixture: steps of INSERTION_STEP_MM catch any robot
        # part above a fixture part whose heights add up to at least the step (a short sweep misses a bar
        # over a foot, for example).
        frames0 = forward_kinematics(robot, q)
        robot_bottom = min(
            place(s, frames0[ln]).bounding_box().min.Z
            for ln, shapes in link_shapes.items()
            for _, s in shapes
        )
        jig_top = max(s.bounding_box().max.Z for _, s in jig)
        lifts = [0.0, 0.002, 0.010]
        lifts += list(
            np.arange(
                0.02, (jig_top - robot_bottom) * 1e-3 + INSERTION_STEP_MM * 1e-3, INSERTION_STEP_MM * 1e-3
            )
        )
        hits = {}
        for dz in lifts:
            frames = forward_kinematics(robot, q, Pose(np.array([0.0, 0.0, dz])))
            for ln, shapes in link_shapes.items():
                vol, worst = _brep_overlap(jig, Pose(), shapes, frames[ln])
                if vol > min_volume_mm3:
                    hits.setdefault(f"+{dz * 1000:.0f}mm", {})[ln] = {
                        "volume_mm3": round(vol, 1),
                        "parts": worst,
                    }
        held = "+0mm" not in hits
        out.append(
            CheckResult(
                f"fixture.{fx.name}.clearance",
                "pass" if held else "fail",
                f"robot in pose '{fx.pose}' {'sits in' if held else 'INTERFERES with'} the fixture",
                details=hits.get("+0mm", {}),
            )
        )
        lift_hits = {k: v for k, v in hits.items() if k != "+0mm"}
        out.append(
            CheckResult(
                f"fixture.{fx.name}.insertion",
                "pass" if not lift_hits else "fail",
                "robot can be lowered vertically into the fixture from above it"
                if not lift_hits
                else "parts collide while lowering the robot into the fixture",
                details=lift_hits,
            )
        )
        e = fixture_angle_errors(robot, fx)
        worst = max(e["joints"].values())
        ok = worst <= fx.max_angle_error and not e["unconstrained"]
        out.append(
            CheckResult(
                f"fixture.{fx.name}.angle_error",
                "pass" if ok else "fail",
                (
                    f"joints not determined by the fixture: {e['unconstrained']}; "
                    if e["unconstrained"]
                    else ""
                )
                + f"worst-case joint error {np.degrees(worst):.2f} deg ({worst * TICKS_PER_RAD:.0f} ticks) "
                f"from print/fit tolerances (need <= {np.degrees(fx.max_angle_error):.2f} deg)",
                value=round(worst, 5),
                limit=fx.max_angle_error,
                details={
                    "per_joint_deg": {k: round(float(np.degrees(v)), 3) for k, v in e["joints"].items()},
                    "jacobian_condition": round(e["cond"], 1),
                },
            )
        )
    return out


def check_policies(res: BuildResult) -> list[CheckResult]:
    """Committed policies (robots/<design>/policies/*.json) must have been trained on the current parameters."""
    import json

    from .rl.policy import design_digest
    from .robots import ROBOTS_DIR

    robot = res.robot
    out = []
    cur = design_digest(robot)
    for path in sorted((ROBOTS_DIR / robot.meta.get("design", robot.name) / "policies").glob("*.json")):
        spec = json.loads(path.read_text())
        if spec.get("variant") != robot.meta.get("variant"):
            continue
        ok = spec.get("design_digest") == cur
        gate = spec.get("gate", {})
        out.append(
            CheckResult(
                f"policy.{path.stem}",
                "pass" if ok else "warn",
                (
                    f"trained on the current design; emulator gate {'PASS' if gate.get('pass') else 'not passed'}"
                    if ok
                    else "trained on DIFFERENT parameters: retrain (`rhw rl train`) and re-run the gate"
                ),
                details={"trained_on": spec.get("design_digest"), "current": cur},
            )
        )
    return out


def summarize(results: list[CheckResult]) -> dict:
    counts = {s: sum(r.status == s for r in results) for s in ("pass", "warn", "fail")}
    return {"ok": counts["fail"] == 0, **counts}
