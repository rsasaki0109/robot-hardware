# SPDX-License-Identifier: CERN-OHL-W-2.0
"""bench1: 1-DoF pendulum test stand for actuator system identification.

The servo shaft is horizontal (+y, pointing past the table edge). A printed arm carries a known load
(M12 bolt + nuts) so the servo works against a gravity torque that is computed from CAD + catalog masses.
Logs from this bench feed `rhw sysid`, whose result replaces the guessed `sim:` gains of the actuator.

STATUS: UNVERIFIED (not yet printed). Servo mounting holes are not modelled (clearance cradle + strap).
"""

from __future__ import annotations

from functools import partial

import numpy as np
from build123d import Axis, Box, Cylinder, Pos

from rhw.cadlib import horn_bolt_holes, place, rounded_bar, servo_case_box, servo_visual
from rhw.catalog import Catalog
from rhw.geometry import Pose, frame_from_xz
from rhw.model import Joint, Link, PrintedPart, PurchasedPart, Robot

MM = 1e-3
EX, EY, EZ = np.eye(3)


class BenchGeometry:
    def __init__(self, p: dict, cat: Catalog):
        self.p = p
        self.act = cat[p["actuator"]]
        g = self.act.get("geometry")
        self.L, self.W, self.H, self.off = g["length"], g["width"], g["height"], g["shaft_offset"]
        self.ht = g["horn_thickness"]
        self.c = p["clearance"]
        b = p["base"]
        self.px, self.py, self.pt = b["plate"]
        self.wall = b["wall"]
        self.ys = b["edge_overhang"]  # horn face y
        # shaft height: case bottom rests on the plate
        self.zs = self.pt + self.off + self.L / 2 + self.c
        a = p["arm"]
        self.La, self.aw, self.at, self.hole = a["length"], a["width"], a["thickness"], a["bolt_hole"]

    def servo_pose(self) -> Pose:
        # shaft +y, case long axis vertical with the shaft at the top (servo x = +z)
        return Pose(np.array([0.0, self.ys, self.zs]) * MM, frame_from_xz(EZ, EY))

    def base(self):
        y0 = self.ys - self.py  # plate spans y in [ys - py, ys]
        plate = Pos(0, (y0 + self.ys) / 2, self.pt / 2) * Box(self.px, self.py, self.pt)
        # cradle around the servo case (open at the top for the cable and the strap)
        cw = self.W + 2 * self.c + 2 * self.wall
        cd = self.H + self.c + self.wall
        ch = 0.7 * self.L
        cradle = Pos(0, self.ys - cd / 2, self.pt + ch / 2) * Box(cw, cd, ch)
        part = plate + cradle
        part -= place(servo_case_box(self.act, self.c), self.servo_pose())
        # strap slots and clamp pads
        for x in (-(cw / 2 + 4), cw / 2 + 4):
            part -= Pos(x, self.ys - cd / 2, self.pt / 2) * Box(3, 14, self.pt + 1)
        return part

    def arm(self):
        bar = rounded_bar((0, 0), (0, -self.La), self.aw, self.at)
        bar = Pos(0, self.ht + self.at / 2, 0) * bar
        bar -= horn_bolt_holes(self.act, self.at, self.ht).rotate(Axis.X, -90)
        bar -= Pos(0, self.ht + self.at / 2, -self.La) * Cylinder(self.hole / 2, self.at + 1).rotate(
            Axis.X, 90
        )
        return bar

    def load_visual(self, n: int):
        stack = max(n, 1) * 10.0
        bolt = Pos(0, 40, 0) * Cylinder(6.0, 80.0).rotate(Axis.X, 90)
        nuts = Pos(0, stack / 2, 0) * Cylinder(10.4, stack).rotate(Axis.X, 90)
        return bolt + nuts


def build(params: dict, cat: Catalog) -> Robot:
    g = BenchGeometry(params, cat)
    act = params["actuator"]
    base = Link("base")
    base.printed.append(
        PrintedPart(
            "bench_base",
            "bench_base",
            g.base,
            params["material"],
            notes="print plate-down, 4 walls, 40% infill",
        )
    )
    base.purchased.append(PurchasedPart(act, g.servo_pose(), "servo", partial(servo_visual, g.act)))
    base.purchased.append(PurchasedPart("c_clamp_75mm", Pose(np.array([0, -0.06, 0.0])), "clamp"))

    arm = Link("arm")
    arm.printed.append(
        PrintedPart(
            "bench_arm",
            "bench_arm",
            g.arm,
            params["material"],
            hardware={"m2_self_tapping_6": 4},
            notes="print flat, 100% infill around the horn",
        )
    )
    n = int(params["load"]["nut_count"])
    measured = params["load"].get("mass_g")
    # with a measured load mass, the bolt carries the whole measured mass and the nuts become mass-less
    bolt_mass = measured * 1e-3 if measured is not None else None
    nut_mass = 0.0 if measured is not None else None
    load_y = (g.ht + g.at) * MM
    load_pose = Pose(np.array([0, load_y, -g.La * MM]))
    arm.purchased.append(
        PurchasedPart(
            "m12x80_bolt",
            load_pose,
            "load bolt",
            lambda: g.load_visual(n),
            (0.55, 0.55, 0.6, 1),
            mass=bolt_mass,
        )
    )
    for k in range(n):
        arm.purchased.append(
            PurchasedPart(
                "m12_hex_nut",
                Pose(np.array([0, load_y + (5 + 10 * k) * MM, -g.La * MM])),
                f"load nut {k + 1}",
                mass=nut_mass,
            )
        )
    arm.sites["load"] = load_pose.xyz.copy()

    lo, hi = params["limits"]
    joint = Joint("shaft", "base", "arm", Pose(np.array([0, g.ys, g.zs]) * MM), (0, 1, 0), lo, hi, act)
    robot = Robot(
        name=params["name"],
        root="base",
        links=[base, arm],
        joints=[joint],
        params=params,
        poses={"zero": {"shaft": 0.0}, "hold": {"shaft": float(np.pi / 2)}},
        extra_items={"psu_12v_5a": 1, "bus_servo_adapter": 1},
        meta={
            "title": params["title"],
            "status": params["status"],
            "fixed_base": True,
            "base_pos": [0.0, 0.0, params["base"]["table_height"] * MM],
            "load_mass_measured_g": measured,
            "arm_length_m": g.La * MM,
        },
    )
    return robot


def checks(res) -> list:
    from rhw.checks import CheckResult

    p = res.robot.params
    out = []
    if p["load"].get("mass_g") is None:
        out.append(
            CheckResult(
                "bench1.load_measured",
                "warn",
                "load mass uses catalog values; weigh the bolt + nuts and set load.mass_g before sysid",
            )
        )
    return out
