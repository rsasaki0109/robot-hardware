# SPDX-License-Identifier: CERN-OHL-W-2.0
"""S1: a snake of identical servo modules with alternating pitch and yaw joints.

Layout (base frame = head: x forward, y left, z up; the body extends towards -x):

    head    electronics bay (computer, bus adapter, buck, IMU) + housing of servo 1
    link k  (k = 1..N-1) a module: a yoke around joint k at its front, gripping servo k's horn and the
            bottom of its case, and a housing for servo k+1 at its rear
    tail    yoke around joint N + battery bay

Joint k is a pitch joint (axis y) for odd k and a yaw joint (axis z) for even k. Every module is the same
printed part: odd links carry it as designed (yoke axis y, housing axis z); even links carry it rolled by 90 deg
about x. The yoke arms are symmetric (horn bolt pattern on both), so the same print works whichever side the
horn ends up. Joint limits are checked by the interference sweep.

STATUS: UNVERIFIED. Not printed or assembled. The yoke arm on the case bottom rides on a printed pin in a
plain hole (no idler bearing modelled); servo screw holes follow the catalog's case-hole data.
"""

from __future__ import annotations

from functools import partial

import numpy as np
from build123d import Axis, Box, Cylinder, Pos

from rhw.cadlib import (
    horn_bolt_holes,
    place,
    rounded_bar,
    servo_case_box,
    servo_mount_holes,
    servo_visual,
)
from rhw.catalog import Catalog
from rhw.geometry import Pose, frame_from_xz
from rhw.model import Collision, Joint, Link, PrintedPart, PurchasedPart, Robot

MM = 1e-3
EX, EY, EZ = np.eye(3)
ROLL90 = frame_from_xz(EX, -EY)  # +90 deg about x: y -> z, z -> -y (even links and the head)


def joint_name(k: int) -> str:
    return f"j{k:02d}"


def link_name(k: int, n: int) -> str:
    return "head" if k == 0 else ("tail" if k == n else f"m{k:02d}")


class S1Geometry:
    """Dimensions in mm. Module frame (``canonical``): origin on the module's own joint axis, yoke axis +y,
    the next servo's shaft at x = -P on the +z axis (horn side +z)."""

    def __init__(self, p: dict, cat: Catalog):
        self.p = p
        self.act = cat[p["actuator"]]
        g = self.act.get("geometry")
        self.L, self.W, self.H, self.off = g["length"], g["width"], g["height"], g["shaft_offset"]
        self.ht, self.hd = g["horn_thickness"], g["horn_diameter"]
        self.c = p["clearance"]
        m = p["module"]
        self.P = m["pitch"]
        self.plate, self.side, self.xbar = m["plate"], m["side_wall"], m["crossbar"]
        self.ygap, self.yarm, self.yw = m["yoke_gap"], m["yoke_arm"], m["yoke_width"]
        self.skin = m["skin"]
        # yoke arm inner faces at +-a along the joint axis: the horn top on one side, the case bottom + gap on
        # the other; the servo is centred so the module is symmetric
        self.a = (self.H + self.ht + self.ygap) / 2
        self.h0 = self.a - self.ht  # horn face of the housed servo, along its shaft axis
        # case extent along the module (x): from the shaft towards the front (servo x = -X)
        self.case_front = self.L / 2 + self.off  # ahead of the shaft
        self.case_back = self.L / 2 - self.off  # behind the shaft
        # the housed servo sweeps (relative to the next module) a circle of this radius about its shaft
        self.r_short = float(np.hypot(self.case_back + self.c, self.W / 2 + self.c))
        self.x_bar = -(self.r_short + 3.0)  # front face of the crossbar (yoke base)
        self.x_house = -self.P - self.case_back - self.c - self.side  # housing rear end (behind the case)
        if -self.P + self.case_front + self.c > self.x_bar - self.xbar:
            raise ValueError("module pitch too short: the housed servo reaches the yoke crossbar")

    # ---- poses (metres) in the canonical module frame
    def servo_pose(self) -> Pose:
        return Pose(np.array([-self.P, 0.0, self.h0]) * MM, frame_from_xz(-EX, EZ))

    # ---- printed geometry (mm, canonical frame)
    def yoke(self):
        a, t, w = self.a, self.yarm, self.yw
        x_end = self.x_bar - self.xbar
        part = None
        for s in (1, -1):
            arm = rounded_bar((0, 0), (x_end, 0), w, t)  # in the xz plane, thickness along y
            arm = Pos(0, s * (a + t / 2), 0) * arm
            # horn bolt pattern + centre hole on both arms (either may face the horn)
            holes = horn_bolt_holes(self.act, t, 0).rotate(Axis.X, -90 if s > 0 else 90)
            arm -= Pos(0, s * a, 0) * holes
            part = arm if part is None else part + arm
        return part

    def crossbar(self):
        s = self.skin - 2.0
        return Pos(self.x_bar - self.xbar / 2, 0, 0) * Box(self.xbar, s, s)

    def housing(self):
        x0, x1 = self.x_house, self.x_bar - self.xbar
        length = x1 - x0
        xc = (x0 + x1) / 2
        top = self.h0
        bot = self.h0 - self.H
        wy = self.W + 2 * self.c + 2 * self.side
        zc, zh = (top + bot) / 2, self.H + 2 * self.c + 2 * self.plate
        part = Pos(xc, 0, top + self.c + self.plate / 2) * Box(length, wy, self.plate)
        part += Pos(xc, 0, bot - self.c - self.plate / 2) * Box(length, wy, self.plate)
        for s in (1, -1):
            part += Pos(xc, s * (self.W / 2 + self.c + self.side / 2), zc) * Box(length, self.side, zh)
        part -= place(servo_case_box(self.act, self.c), self.servo_pose())
        # horn opening in the top plate; pivot hole for the next yoke's M3 axle in the bottom plate
        sx = -self.P
        part -= Pos(sx, 0, top + self.c + self.plate / 2) * Cylinder(self.hd / 2 + 1.0, self.plate + 1)
        part -= Pos(sx, 0, bot - self.c - self.plate / 2) * Cylinder(1.6, self.plate + 1)
        # rear wall closing the case pocket
        part += Pos(x0 + self.side / 2, 0, zc) * Box(self.side, wy, zh)
        # screws into the case (catalog hole positions), through the top and bottom plates
        d = self.p["mount_screw_clearance"]
        for face, depth in (("top", self.plate + self.c), ("bottom", self.plate + self.c)):
            holes = servo_mount_holes(self.act, face, depth, d)
            if holes is not None:
                part -= place(holes, self.servo_pose())
        return part

    def module(self, roll: bool):
        part = self.yoke() + self.crossbar() + self.housing()
        return part.rotate(Axis.X, 90) if roll else part

    def head(self):
        h = self.p["head"]
        x0, x1 = self.x_bar, self.x_bar + h["length"]
        w, ht, wall = h["width"], h["height"], h["wall"]
        shell = Pos((x0 + x1) / 2, 0, 0) * Box(x1 - x0, w, ht)
        shell -= Pos((x0 + x1) / 2, 0, wall) * Box(x1 - x0 - 2 * wall, w - 2 * wall, ht)  # open top
        part = (self.crossbar() + self.housing()).rotate(Axis.X, 90) + shell
        return part

    def head_lid(self):
        h = self.p["head"]
        x0, x1 = self.x_bar, self.x_bar + h["length"]
        return Pos((x0 + x1) / 2, 0, h["height"] / 2 + h["lid"] / 2) * Box(x1 - x0, h["width"], h["lid"])

    def tail(self, roll: bool):
        t = self.p["tail"]
        x1 = self.x_bar - self.xbar
        x0 = x1 - t["length"]
        s, wall = self.skin - 2.0, t["wall"]
        bay = Pos((x0 + x1) / 2, 0, 0) * Box(x1 - x0, s, s)
        bay -= Pos((x0 + x1) / 2, 0, wall) * Box(x1 - x0 - 2 * wall, s - 2 * wall, s)  # open top
        front = self.yoke() + self.crossbar()
        return (front.rotate(Axis.X, 90) if roll else front) + bay

    def tail_lid(self):
        t = self.p["tail"]
        x1 = self.x_bar - self.xbar
        x0 = x1 - t["length"]
        s = self.skin - 2.0
        return Pos((x0 + x1) / 2, 0, s / 2 + 1.25) * Box(x1 - x0, s, 2.5)


def build(params: dict, cat: Catalog) -> Robot:
    g = S1Geometry(params, cat)
    n = int(params["modules"])
    act, mat = params["actuator"], params["material"]
    servo_vis = partial(servo_visual, g.act)
    fr = float(params["friction"])
    skin = g.skin * MM
    links, joints = [], []

    def roll_of(k: int) -> bool:
        return k % 2 == 0  # head and even links carry the module rolled by 90 deg

    def servo_pose(k: int) -> Pose:
        sp = g.servo_pose()
        return Pose(sp.xyz.copy(), sp.R.copy()) if not roll_of(k) else Pose(ROLL90 @ sp.xyz, ROLL90 @ sp.R)

    # ---- head (base link)
    h = params["head"]
    head = Link("head")
    head.printed.append(
        PrintedPart(
            "head",
            "head",
            g.head,
            mat,
            hardware={"m2_self_tapping_6": 4, "m2_5_standoff_10": 4, "m2_5x6_screw": 4},
            notes="print bay floor down; supports under the housing plates",
        )
    )
    head.printed.append(
        PrintedPart(
            "head_lid", "head_lid", g.head_lid, mat, hardware={"m3x8_screw": 4, "m3_heat_set_insert": 4}
        )
    )
    head.purchased.append(PurchasedPart(act, servo_pose(0), "servo j01", servo_vis))
    floor = (-h["height"] / 2 + h["wall"]) * MM
    bay_x0 = (g.x_bar + h["wall"] + 1.0) * MM  # inside the bay's rear wall
    pi = cat["raspberry_pi_5_4gb"].dims
    head.purchased.append(
        PurchasedPart(
            "raspberry_pi_5_4gb",
            Pose(np.array([bay_x0 + pi[0] / 2 * MM, 0, floor + pi[2] / 2 * MM])),
            "computer",
        )
    )
    imu = cat["imu_bno085"].dims
    imu_pos = np.array([bay_x0 + (pi[0] + 4 + imu[0] / 2) * MM, 0, floor + imu[2] / 2 * MM])
    head.purchased.append(PurchasedPart("imu_bno085", Pose(imu_pos), "IMU"))
    for item, y in (("bus_servo_adapter", 0.012), ("buck_5v_5a", -0.016)):
        dims = cat[item].dims
        x = bay_x0 + (dims[0] / 2 + (0 if item == "bus_servo_adapter" else 47)) * MM
        head.purchased.append(
            PurchasedPart(item, Pose(np.array([x, y, floor + (pi[2] + 4 + dims[2] / 2) * MM])), item)
        )
    hx0, hx1 = g.x_house, g.x_bar + h["length"]
    head.collisions.append(
        Collision(
            "box",
            Pose(np.array([(hx0 + hx1) / 2, 0, 0]) * MM),
            ((hx1 - hx0) * MM, h["width"] * MM, h["height"] * MM),
            "belly",
            friction=fr,
        )
    )
    head.sites["imu"] = imu_pos
    head.sites["foot"] = np.array([(hx0 + hx1) / 2 * MM, 0, -h["height"] / 2 * MM])
    links.append(head)

    # ---- modules and tail
    lo, hi = params["limits"]
    xm0, xm1 = g.x_house, g.yw / 2  # module envelope along x (housing start .. yoke round end)
    for k in range(1, n + 1):
        name = link_name(k, n)
        lk = Link(name)
        roll = roll_of(k)
        if k < n:
            lk.printed.append(
                PrintedPart(
                    "module",
                    "module_rolled" if roll else "module",
                    partial(g.module, roll),
                    mat,
                    hardware={"m2_self_tapping_6": 12, "m3x12_screw": 1, "m3_hex_nut": 1},
                    notes="print standing on the crossbar; yoke arm pin: M3 screw as axle on the case-bottom side",
                )
            )
            lk.purchased.append(PurchasedPart(act, servo_pose(k), f"servo {joint_name(k + 1)}", servo_vis))
            x0, x1 = xm0, xm1
        else:
            t = params["tail"]
            lk.printed.append(
                PrintedPart(
                    "tail",
                    "tail_rolled" if roll else "tail",
                    partial(g.tail, roll),
                    mat,
                    hardware={"m2_self_tapping_6": 4, "m3x12_screw": 1},
                    notes="print bay floor down",
                )
            )
            lk.printed.append(
                PrintedPart(
                    "tail_lid",
                    "tail_lid",
                    g.tail_lid,
                    mat,
                    hardware={"m3x8_screw": 2, "m3_heat_set_insert": 2},
                )
            )
            bat = cat["lipo_3s_1300"].dims
            xb = (g.x_bar - g.xbar - t["length"] / 2) * MM
            zb = (-(g.skin - 2) / 2 + t["wall"] + bat[2] / 2) * MM
            lk.purchased.append(PurchasedPart("lipo_3s_1300", Pose(np.array([xb, 0, zb])), "battery"))
            x0, x1 = g.x_bar - g.xbar - t["length"], xm1
        lk.collisions.append(
            Collision(
                "box",
                Pose(np.array([(x0 + x1) / 2, 0, 0]) * MM),
                ((x1 - x0) * MM, skin, skin),
                "belly",
                friction=fr,
            )
        )
        lk.sites["foot"] = np.array([(x0 + x1) / 2 * MM, 0, -skin / 2])
        links.append(lk)
        parent = link_name(k - 1, n)
        axis = (ROLL90 @ EZ) if roll_of(k - 1) else EZ  # the housed servo's shaft in the parent frame
        joints.append(
            Joint(
                joint_name(k),
                parent,
                name,
                Pose(np.array([-g.P, 0, 0]) * MM),
                tuple(float(v) for v in axis),
                float(lo),
                float(hi),
                act,
            )
        )

    zero = {j.name: 0.0 for j in joints}
    robot = Robot(
        name=params["name"],
        root="head",
        links=links,
        joints=joints,
        params=params,
        poses={"stand": dict(zero), "zero": dict(zero)},
        extra_items={
            "blade_fuse_15a": 1,
            "power_switch_xt30": 1,
        },
        meta={
            "sweep_joints": [joint_name(n), joint_name(1), joint_name(2)],
            "title": params["title"],
            "status": params["status"],
            "snake": {
                "joints": [j.name for j in joints],
                "pitch": [j.name for j in joints if abs(j.axis[1]) > 0.5],
                "yaw": [j.name for j in joints if abs(j.axis[2]) > 0.5],
                "gait": params["gait"],
            },
            "fall_tilt_deg": 180.0,  # a snake does not fall over; rolling is a gait
            "fall_height": 0.0,
            "body_size_mm": [
                round(n * g.P + h["length"] + params["tail"]["length"]),
                h["width"],
                h["height"],
            ],
        },
    )
    return robot


BAY_CLEARANCE = 0.5  # mm, ASSUMPTION: free space around a purchased board or battery in its bay


def checks(res) -> list:
    """S1-specific design rules: the electronics fit inside the head bay and the battery inside the tail bay
    (side clearance to the walls; parts may rest on the bay floor and reach up to the lid)."""
    from rhw.checks import CheckResult

    p, cat = res.robot.params, res.catalog
    g = S1Geometry(p, cat)
    h, t = p["head"], p["tail"]
    x_tail1 = g.x_bar - g.xbar
    s = g.skin - 2.0
    bays = {  # inner boxes (mm, link frame): [min xyz], [max xyz]; open top up to the lid
        "head": (
            [g.x_bar + h["wall"], -h["width"] / 2 + h["wall"], -h["height"] / 2 + h["wall"]],
            [g.x_bar + h["length"] - h["wall"], h["width"] / 2 - h["wall"], h["height"] / 2],
        ),
        "tail": (
            [x_tail1 - t["length"] + t["wall"], -s / 2 + t["wall"], -s / 2 + t["wall"]],
            [x_tail1 - t["wall"], s / 2 - t["wall"], s / 2],
        ),
    }
    out = []
    for lk in res.robot.links:
        if lk.name not in bays:
            continue
        lo, hi = (np.array(v) for v in bays[lk.name])
        worst, worst_item = np.inf, None
        for pp in lk.purchased:
            item = cat[pp.item]
            if item.category == "actuator" or not item.dims:
                continue
            half = np.abs(pp.pose.R) @ (np.array(item.dims) / 2)
            c = pp.pose.xyz / MM
            side = min((c - half - lo)[:2].min(), (hi - (c + half))[:2].min())  # walls: need the clearance
            vert = min((c - half - lo)[2], (hi - (c + half))[2])  # floor and lid: may rest on them
            gap = float(side if vert >= -1e-6 else vert)
            if gap < worst:
                worst, worst_item = gap, pp.item
        out.append(
            CheckResult(
                f"s1.bay_fit.{lk.name}",
                "pass" if worst >= BAY_CLEARANCE else "fail",
                f"{lk.name} bay: smallest gap {worst:.1f} mm ({worst_item}; need >= {BAY_CLEARANCE} mm)",
                value=round(worst, 2),
                limit=BAY_CLEARANCE,
            )
        )
    return out
