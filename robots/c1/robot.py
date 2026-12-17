# SPDX-License-Identifier: CERN-OHL-W-2.0
"""C1: a tracked crawler. Two serial bus servos in wheel mode drive one track each (skid steering).

Layout (base frame: x forward, y left, z up, origin at the chassis centre):

    chassis   open-top tray + lid. The two drive servos lie inside, shafts across the body (y), horns through
              the side walls; electronics between them, computer on the lid
    track     per side: a frame plate on the side wall, a driven sprocket on the servo horn (rear), a raised idler
              (front) and road wheels on M3 axles, and a printed TPU belt around them

In the model the belt is a coupling, not a body: the idler and road wheels are passive joints that turn with
the sprocket at the ratio of their contact radii (URDF ``mimic``, MuJoCo joint equality), and only the wheels
touch the floor (``<link>_tread`` geoms, radius + belt). The belt's straight runs between wheels are NOT
modelled, so the step-climbing check is conservative about what a real track bridges but optimistic about slip.

STATUS: UNVERIFIED. Not printed or assembled. Wheel mode of the servo is not implemented in rhw's driver or
ros2_control plugin; the plain M3 axles and the printed belt's grip are assumptions.
"""

from __future__ import annotations

from functools import partial

import numpy as np
from build123d import Axis, Box, Cylinder, Plane, Polygon, Pos, extrude

from rhw.cadlib import box_visual, horn_bolt_holes, place, servo_mount_holes, servo_visual
from rhw.catalog import Catalog
from rhw.geometry import Pose, frame_from_xz
from rhw.model import Collision, Joint, Link, PrintedPart, PurchasedPart, Robot

MM = 1e-3
EX, EY, EZ = np.eye(3)
SIDES = {"L": 1, "R": -1}


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _hull(points: np.ndarray) -> np.ndarray:
    """Convex hull (Andrew's monotone chain) of 2D points, counter-clockwise."""
    pts = sorted(map(tuple, points))

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and _cross(out[-2], out[-1], p) <= 0:
                out.pop()
            out.append(p)
        return out

    lower, upper = half(pts), half(reversed(pts))
    return np.array(lower[:-1] + upper[:-1])


class C1Geometry:
    def __init__(self, p: dict, cat: Catalog):
        self.p = p
        self.act = cat[p["actuator"]]
        g = self.act.get("geometry")
        self.L, self.W, self.H, self.off = g["length"], g["width"], g["height"], g["shaft_offset"]
        self.ht, self.hd = g["horn_thickness"], g["horn_diameter"]
        self.c = p["clearance"]
        self.screw_d = p["mount_screw_clearance"]
        ch, tr = p["chassis"], p["track"]
        self.cl, self.cw, self.chh = ch["length"], ch["width"], ch["height"]
        self.wall, self.floor, self.lid = ch["wall"], ch["floor"], ch["lid"]
        self.belt, self.ww, self.frame = tr["belt"], tr["wheel_width"], tr["frame"]
        self.z_ground = -self.chh / 2 - tr["ground_clearance"]
        # wheels in the track plane (x, z, radius): axle height from each wheel's lift above the floor
        s, i, r = tr["sprocket"], tr["idler"], tr["road"]
        self.sprocket = (s["x"], self.z_ground + s["lift"] + s["radius"] + self.belt, s["radius"])
        self.idler = (i["x"], self.z_ground + i["lift"] + i["radius"] + self.belt, i["radius"])
        zr = self.z_ground + r["radius"] + self.belt
        self.road = [(x, zr, r["radius"]) for x in r["x"]]
        # y (left side; mirrored for the right): side wall outer face, horn face, frame, wheel discs
        self.y_wall = self.cw / 2
        self.y_horn = (
            self.y_wall - self.wall - self.c + self.ht
        )  # servo top just inside the wall; horn through it
        self.y_frame = self.y_wall + self.frame
        self.y_disc = self.y_frame + 1.3  # wheel discs start outboard of the frame (hub spacer 1.3)
        self.wheels = [("sprocket", self.sprocket), ("idler", self.idler)] + [
            (f"road{k + 1}", w) for k, w in enumerate(self.road)
        ]

    def belt_runs(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Sloped straight runs of the belt's outer surface (x, z endpoints, mm): hull edges between two different
        wheels facing forwards or backwards. They meet an obstacle first; the wheels carry the flat runs."""
        pts, owner = [], []
        for k, (_, (x, z, r)) in enumerate(self.wheels):
            for a in np.linspace(0, 2 * np.pi, 720, endpoint=False):
                pts.append((x + (r + self.belt) * np.cos(a), z + (r + self.belt) * np.sin(a)))
                owner.append(k)
        hull = _hull(np.array(pts))
        who = {p: o for p, o in zip(map(tuple, pts), owner)}
        runs = []
        for a, b in zip(hull, np.roll(hull, -1, axis=0)):
            if who[tuple(a)] == who[tuple(b)]:
                continue
            d = b - a
            normal = np.array([d[1], -d[0]]) / np.linalg.norm(d)  # outward for a counter-clockwise hull
            if abs(normal[1]) < 0.9:  # the sloped runs (front and rear), not the top or bottom ones
                runs.append((np.asarray(a), np.asarray(b)))
        return runs

    def belt_rollers(self, radius: float, gap: float = 2.0) -> list[tuple[float, float]]:
        """Centres (x, z, mm) of contact proxies of ``radius`` whose surfaces lie on the belt's sloped runs."""
        out = []
        for a, b in self.belt_runs():
            d = b - a
            length = float(np.linalg.norm(d))
            n = int((length - 2 * radius) // (2 * radius + gap))
            if n < 1:
                continue
            inward = -np.array([d[1], -d[0]]) / length
            for s in np.linspace(0, 1, n + 2)[1:-1]:
                c = a + s * d + inward * radius
                out.append((float(c[0]), float(c[1])))
        return out

    def drive_servo_pose(self, sy: int) -> Pose:
        """Drive servo (base frame, m): shaft along +-y through the side wall, case forwards."""
        x, z, _ = self.sprocket
        return Pose(np.array([x, sy * (self.y_horn - self.ht), z]) * MM, frame_from_xz(-EX, sy * EY))

    # ---- chassis (base frame)
    def chassis(self):
        z0, z1 = -self.chh / 2, self.chh / 2 - self.lid
        tray = Pos(0, 0, (z0 + z1) / 2) * Box(self.cl, self.cw, z1 - z0)
        tray -= Pos(0, 0, (z0 + self.floor + z1 + 1) / 2) * Box(
            self.cl - 2 * self.wall, self.cw - 2 * self.wall, z1 - z0 - self.floor + 1
        )
        x, z, _ = self.sprocket
        for sy in SIDES.values():
            tray -= Pos(x, sy * (self.y_wall - self.wall / 2), z) * Cylinder(
                self.hd / 2 + 1.0, self.wall + 1
            ).rotate(Axis.X, 90)
            tray -= place(
                servo_mount_holes(self.act, "top", self.wall + self.c, self.screw_d),
                self.drive_servo_pose(sy),
            )
        return tray

    def lid_plate(self):
        return Pos(0, 0, self.chh / 2 - self.lid / 2) * Box(self.cl, self.cw, self.lid)

    def track_frame(self, sy: int):
        """Frame plate on the side wall (y in [wall, wall + frame]) holding the idler and road-wheel axles."""
        x0 = self.sprocket[0] - 15.0
        x1 = self.idler[0] + 8.0
        z0 = self.road[0][1] - 8.0
        z1 = self.idler[1] + 8.0
        yc = sy * (self.y_wall + self.frame / 2)
        plate = Pos((x0 + x1) / 2, yc, (z0 + z1) / 2) * Box(x1 - x0, self.frame, z1 - z0)
        # keep it inside the belt loop seen from the side (anything reaching it meets the belt first)
        plate &= Pos(0, yc + self.frame, 0) * extrude(
            Plane.XZ * Polygon(*self._ring(-2.0), align=None), amount=2 * self.frame
        )
        x, z, _ = self.sprocket
        plate -= Pos(x, yc, z) * Cylinder(14.0, self.frame + 1).rotate(Axis.X, 90)  # sprocket hub
        for _, (x, z, _) in self.wheels[1:]:
            plate -= Pos(x, yc, z) * Cylinder(1.6, self.frame + 1).rotate(Axis.X, 90)  # M3 axle
        return plate

    def _ring(self, r_add: float) -> list[tuple[float, float]]:
        """Convex hull (x, z) of all wheels grown by ``r_add`` (the belt loop's outline seen from the side)."""
        pts = []
        for _, (x, z, r) in self.wheels:
            for a in np.linspace(0, 2 * np.pi, 48, endpoint=False):
                pts.append((x + (r + r_add) * np.cos(a), z + (r + r_add) * np.sin(a)))
        return [tuple(p) for p in _hull(np.array(pts))]

    def belt_loop(self, sy: int):
        """Printed TPU belt around all wheels, in the wheel plane (static in the model)."""

        y0 = self.y_disc
        outer = extrude(Plane.XZ * Polygon(*self._ring(self.belt), align=None), amount=self.ww)
        inner = extrude(Plane.XZ * Polygon(*self._ring(0.3), align=None), amount=self.ww)
        loop = outer - inner  # Plane.XZ extrudes towards -y from y = 0
        return Pos(0, y0 + self.ww, 0) * loop if sy > 0 else Pos(0, -y0, 0) * loop

    # ---- wheels (in their link frames: origin on the axle at the frame's outer face, wheel towards +-y)
    def wheel(self, sy: int, radius: float, hub_from: float):
        disc0 = self.y_disc - self.y_frame
        disc = Pos(0, sy * (disc0 + self.ww / 2), 0) * Cylinder(radius, self.ww).rotate(Axis.X, 90)
        hub_len = disc0 - hub_from
        hub = Pos(0, sy * (hub_from + hub_len / 2), 0) * Cylinder(
            12.0 if hub_from < 0 else 6.0, hub_len
        ).rotate(Axis.X, 90)
        return disc + hub - Cylinder(1.6, 200).rotate(Axis.X, 90)

    def sprocket_wheel(self, sy: int):
        """Sprocket on the servo horn: its frame is on the horn face, so the hub crosses the frame plate."""
        r = self.sprocket[2]
        off = self.y_frame - self.y_horn  # horn face -> frame outer face
        w = Pos(0, sy * off, 0) * self.wheel(sy, r, -off)
        holes = horn_bolt_holes(self.act, 4.0, 0).rotate(Axis.X, -90 if sy > 0 else 90)
        return w - holes


def build(params: dict, cat: Catalog) -> Robot:
    g = C1Geometry(params, cat)
    act = params["actuator"]
    mat, tmat = params["material"], params["track_material"]
    fr = params["track"]["friction"]
    servo_vis = partial(servo_visual, g.act)
    links, joints = [], []

    base = Link("base")
    base.printed += [
        PrintedPart(
            "chassis", "chassis", g.chassis, mat, hardware={"m2_self_tapping_6": 8, "m3_heat_set_insert": 4}
        ),
        PrintedPart(
            "lid",
            "lid",
            g.lid_plate,
            mat,
            hardware={"m3x8_screw": 4, "m2_5_standoff_10": 4, "m2_5x6_screw": 4},
        ),
    ]
    for side, sy in SIDES.items():
        base.printed.append(
            PrintedPart(
                "track_frame",
                f"track_frame_{side}",
                partial(g.track_frame, sy),
                mat,
                hardware={"m3x8_screw": 4, "m3_heat_set_insert": 4},
            )
        )
        base.printed.append(
            PrintedPart(
                "track_belt",
                f"track_belt_{side}",
                partial(g.belt_loop, sy),
                tmat,
                notes="TPU 95A, print flat as a loop; tension by the idler position (not designed yet)",
            )
        )
        base.purchased.append(PurchasedPart(act, g.drive_servo_pose(sy), f"{side} drive servo", servo_vis))
    floor = (-g.chh / 2 + g.floor) * MM
    lid_top = g.chh / 2 * MM
    items = {
        "lipo_3s_1300": ((0.006, 0.0), "battery", (0.85, 0.6, 0.1, 1)),
        "bus_servo_adapter": ((0.068, 0.020), "servo bus adapter", (0.1, 0.3, 0.7, 1)),
        "buck_5v_5a": ((0.068, -0.020), "5V regulator", (0.6, 0.1, 0.1, 1)),
    }
    for item, ((x, y), label, rgba) in items.items():
        it = cat[item]
        base.purchased.append(
            PurchasedPart(
                item,
                Pose(np.array([x, y, floor + it.dims[2] / 2 * MM])),
                label,
                partial(box_visual, it),
                rgba,
            )
        )
    pi = cat["raspberry_pi_5_4gb"]
    base.purchased += [
        PurchasedPart(
            "raspberry_pi_5_4gb",
            Pose(np.array([-0.020, 0, lid_top + 0.010 + pi.dims[2] / 2 * MM])),
            "compute",
            partial(box_visual, pi),
            (0.1, 0.45, 0.2, 1),
        ),
        PurchasedPart("raspberry_pi_active_cooler", Pose(np.array([-0.020, 0, lid_top + 0.030])), "cooler"),
        PurchasedPart(
            "imu_bno085",
            Pose(np.array([0.060, 0, lid_top + 0.002])),
            "imu",
            partial(box_visual, cat["imu_bno085"]),
            (0.1, 0.2, 0.6, 1),
        ),
        PurchasedPart("blade_fuse_15a", Pose(np.array([0.070, 0.03, lid_top + 0.005])), "main fuse"),
        PurchasedPart("power_switch_xt30", Pose(np.array([0.070, -0.03, lid_top + 0.005])), "main switch"),
    ]
    base.collisions.append(Collision("box", Pose(), (g.cl * MM, g.cw * MM, g.chh * MM), "body"))
    base.sites["imu"] = np.array([0.060, 0, lid_top + 0.002])
    links.append(base)

    r_eff = {name: (w[2] + g.belt) for name, w in g.wheels}
    ratio = {name: r_eff["sprocket"] / r for name, r in r_eff.items()}
    lo, hi = -np.pi, np.pi  # continuous joints: unused bounds
    wheel_axis_R = frame_from_xz(EX, EY)  # cylinder axis (local z) along y
    for side, sy in SIDES.items():
        drive = f"drive_{side}"
        for name, (x, z, r) in g.wheels:
            lk = Link(f"{name}_{side}")
            if name == "sprocket":
                origin_y = sy * g.y_horn
                lk.printed.append(
                    PrintedPart(
                        "sprocket",
                        f"sprocket_{side}",
                        partial(g.sprocket_wheel, sy),
                        mat,
                        hardware={"m2_self_tapping_6": 4},
                    )
                )
                y_c = sy * (g.y_disc - g.y_horn + g.ww / 2)
            else:
                origin_y = sy * g.y_frame
                pn = "idler" if name == "idler" else "road_wheel"
                lk.printed.append(
                    PrintedPart(
                        pn,
                        f"{pn}_{side}",
                        partial(g.wheel, sy, r, 0.3),
                        mat,
                        hardware={"m3x16_screw": 1, "m3_hex_nut": 1},
                        notes="plain bearing on the M3 axle (ASSUMPTION: no ball bearing)",
                    )
                )
                y_c = sy * (g.y_disc - g.y_frame + g.ww / 2)
            lk.collisions.append(
                Collision(
                    "cylinder",
                    Pose(np.array([0, y_c * MM, 0]), wheel_axis_R),
                    ((r + g.belt) * MM, g.ww * MM),
                    "tread",
                    friction=fr,
                )
            )
            lk.sites["foot"] = np.array([0, y_c * MM, -(r + g.belt) * MM])
            links.append(lk)
            jname = drive if name == "sprocket" else f"{name}_{side}"
            joints.append(
                Joint(
                    jname,
                    "base",
                    lk.name,
                    Pose(np.array([x, origin_y, z]) * MM),
                    (0, 1, 0),
                    lo,
                    hi,
                    act if name == "sprocket" else None,
                    kind="continuous",
                    mimic=None if name == "sprocket" else (drive, float(ratio[name])),
                )
            )

    # the belt's sloped runs (front and rear) as massless-in-practice rollers turning at belt
    # speed: a modelling proxy for the belt's contact, not a part (no BOM line)
    rp = params["track"]["proxy_roller_radius"]
    rollers = g.belt_rollers(rp)
    for side, sy in SIDES.items():
        for k, (x, z) in enumerate(rollers):
            lk = Link(f"belt{k + 1}_{side}", proxy_mass=params["track"]["proxy_roller_mass"])
            y_c = sy * (g.y_disc + g.ww / 2)
            lk.collisions.append(
                Collision(
                    "cylinder", Pose(np.zeros(3), wheel_axis_R), (rp * MM, g.ww * MM), "tread", friction=fr
                )
            )
            links.append(lk)
            joints.append(
                Joint(
                    f"belt{k + 1}_{side}",
                    "base",
                    lk.name,
                    Pose(np.array([x, y_c, z]) * MM),
                    (0, 1, 0),
                    lo,
                    hi,
                    None,
                    kind="continuous",
                    mimic=(f"drive_{side}", float(r_eff["sprocket"] / rp)),
                )
            )
    track_links = {side: [j.child for j in joints if j.name.endswith(f"_{side}")] for side in SIDES}

    zero = {j.name: 0.0 for j in joints}
    width = 2 * (g.y_disc + g.ww)
    length = (g.idler[0] + g.idler[2] + g.belt) - (g.sprocket[0] - g.sprocket[2] - g.belt)
    return Robot(
        name=params["name"],
        root="base",
        links=links,
        joints=joints,
        params=params,
        poses={"stand": dict(zero), "zero": dict(zero)},
        meta={
            "sweep_joints": ["drive_L"],
            "title": params["title"],
            "status": params["status"],
            "foot_radius": 0.0,
            "tracked": {
                "left": "drive_L",
                "right": "drive_R",
                "radius": r_eff["sprocket"] * MM,  # belt speed = radius * sprocket speed
                "track_width": (g.y_disc + g.ww / 2) * 2 * MM,  # between the belt centre lines
                "speed": params["drive_test"]["speed"],
                "max_speed": float(g.act.get("performance.no_load_speed")),  # rad/s, catalog (wheel mode)
                "front_x": (g.idler[0] + g.idler[2] + g.belt) * MM,
                "step_height": params["drive_test"]["step_height"] * MM,
            },
            # the treads (wheel radius + belt) of neighbouring wheels overlap where the belt wraps both
            "contact_exclude": [
                [a, b]
                for side in SIDES
                for i, a in enumerate(track_links[side])
                for b in track_links[side][i + 1 :]
            ],
            "fall_tilt_deg": 60.0,
            "body_size_mm": [round(length, 1), round(width, 1), g.chh],
        },
    )


def checks(res) -> list:
    """C1-specific design rules: neighbouring wheels must not touch in the track plane, and the electronics
    in the chassis must fit between the walls and the drive servos."""
    from rhw.checks import CheckResult

    g = C1Geometry(res.robot.params, res.catalog)
    gap_need = res.robot.params["track"]["wheel_gap"]
    worst, pair = np.inf, None
    for i, (na, (xa, za, ra)) in enumerate(g.wheels):
        for nb, (xb, zb, rb) in g.wheels[i + 1 :]:
            gap = float(np.hypot(xa - xb, za - zb) - ra - rb)
            if gap < worst:
                worst, pair = gap, f"{na}/{nb}"
    out = [
        CheckResult(
            "c1.wheel_gap",
            "pass" if worst >= gap_need else "fail",
            f"smallest gap between wheels {worst:.1f} mm ({pair}; need >= {gap_need} mm)",
            value=round(worst, 2),
            limit=gap_need,
        )
    ]
    # inside the tray: walls, floor, lid underside; and clear of the drive servo cases
    lo = np.array([-g.cl / 2 + g.wall, -g.cw / 2 + g.wall, -g.chh / 2 + g.floor])
    hi = np.array([g.cl / 2 - g.wall, g.cw / 2 - g.wall, g.chh / 2 - g.lid])
    servo_boxes = []
    for sy in SIDES.values():
        p = g.drive_servo_pose(sy)
        c = p.R @ np.array([-g.off, 0, -g.H / 2]) * MM + p.xyz
        half = np.abs(p.R) @ np.array([g.L, g.W, g.H]) / 2 * MM
        servo_boxes.append((c - half, c + half))
    worst_fit, worst_item = np.inf, None
    for pp in res.robot.link("base").purchased:
        item = res.catalog[pp.item]
        if item.category == "actuator" or not item.dims or pp.pose.xyz[2] > hi[2] * MM:
            continue
        half = np.abs(pp.pose.R) @ np.array(item.dims) / 2 * MM
        a, b = pp.pose.xyz - half, pp.pose.xyz + half
        gap = min((a - lo * MM)[:2].min(), (hi * MM - b)[:2].min()) / MM
        if (a - lo * MM)[2] < -1e-9 or (hi * MM - b)[2] < -1e-9:
            gap = min(gap, -1.0)
        for s0, s1 in servo_boxes:
            sep = np.maximum(s0 - b, a - s1).max() / MM  # > 0: separated along some axis
            gap = min(gap, sep)
        if gap < worst_fit:
            worst_fit, worst_item = gap, pp.item
    need = 0.5
    out.append(
        CheckResult(
            "c1.bay_fit",
            "pass" if worst_fit >= need else "fail",
            f"chassis bay: smallest gap {worst_fit:.1f} mm ({worst_item}; need >= {need} mm to walls and servos)",
            value=round(worst_fit, 2),
            limit=need,
        )
    )
    return out
