# SPDX-License-Identifier: CERN-OHL-W-2.0
"""HX1: 18-DoF hexapod built from FDM-printed parts and serial bus servos.

Layout (base frame: x forward, y left, z up; legs L1 L2 L3 on the left front to rear, R1 R2 R3 on the right):

    yaw   (axis z)  servo standing in the chassis, horn up through the top deck
    pitch (axis y') servo on the coxa bracket, horn facing the leg's left (+y'), case towards the body
    knee  (axis y') servo on the outer face of the femur, horn facing +y'; the tibia hangs on that horn

y' is the leg's own left (leg frame: x' outward along the leg at yaw 0, z up). All six legs are the same parts
(no mirrored left/right versions): the femur/tibia plane sits ``lateral`` mm to the leg's left of the yaw axis.
Gait: alternating tripods (L1 R2 L3 / R1 L2 R3), the open-loop trot with per-leg phases.

All geometry is derived from params.yaml + the actuator's catalog geometry. STATUS: UNVERIFIED. Not printed or
assembled. Servo case screws use the catalog's hole positions (from a vendor STEP model, not measured).
"""

from __future__ import annotations

from functools import partial

import numpy as np
from build123d import Axis, Box, Cylinder, Pos, Rot, Sphere

from rhw.cadlib import (
    box_visual,
    horn_bolt_holes,
    place,
    rounded_bar,
    servo_mount_holes,
    servo_visual,
)
from rhw.catalog import Catalog
from rhw.control.leg3 import LegYPK
from rhw.geometry import Pose, axis_angle, frame_from_xz
from rhw.model import Collision, Joint, Link, PrintedPart, PurchasedPart, Robot

MM = 1e-3
EX, EY, EZ = np.eye(3)
# leg -> (position: front/mid/rear, side): gait phase 0 = tripod A (L1 R2 L3), 0.5 = tripod B
LEGS = {
    "L1": (1, 1, 0.0),
    "L2": (0, 1, 0.5),
    "L3": (-1, 1, 0.0),
    "R1": (1, -1, 0.5),
    "R2": (0, -1, 0.0),
    "R3": (-1, -1, 0.5),
}


class HX1Geometry:
    """Derived dimensions (mm). One place so CAD, kinematics and IK agree."""

    def __init__(self, p: dict, cat: Catalog):
        self.p = p
        self.act = cat[p["actuator"]]
        g = self.act.get("geometry")
        self.L, self.W, self.H, self.off = g["length"], g["width"], g["height"], g["shaft_offset"]
        self.ht, self.hd = g["horn_thickness"], g["horn_diameter"]
        self.c = p["clearance"]
        self.screw_d = p["mount_screw_clearance"]
        b, lg = p["body"], p["leg"]
        self.fx, self.fy, self.my = b["front_x"], b["front_y"], b["mid_y"]
        self.fyaw = np.radians(b["front_yaw_deg"])
        self.margin, self.floor, self.wall, self.deck = b["margin"], b["floor"], b["wall"], b["deck"]
        self.coxa, self.L1, self.L2 = lg["coxa"], lg["femur"], lg["tibia"]
        self.tp, self.lw, self.fr = lg["plate"], lg["link_width"], lg["foot_radius"]
        # case extent from the shaft: towards the far end (inwards here) and behind the shaft
        self.case_long = self.L / 2 + self.off
        self.case_short = self.L / 2 - self.off
        # base frame: yaw-servo case tops at z = zt, horn faces (hip origins) at zt + horn
        self.zt = 16.0
        self.z_floor = self.zt - self.H - self.c - self.floor  # chassis underside
        self.hip_z = self.zt + self.ht
        # femur servo on the coxa: width along z, case just above the coxa plate
        self.zf = self.tp + self.W / 2 + 1.0
        # femur/tibia plane: knee servo between femur (y' in [0, tp]) and tibia (y' from tp + H + horn)
        self.knee_y = self.tp + self.H + self.ht
        self.lateral = self.knee_y + self.tp / 2

    # ---- legs
    def hips(self) -> dict[str, tuple[np.ndarray, float]]:
        out = {}
        for leg, (pos, side, _) in LEGS.items():
            if pos == 0:
                xy, yaw = (0.0, side * self.my), side * np.pi / 2
            else:
                xy = (pos * self.fx, side * self.fy)
                yaw = side * (self.fyaw if pos > 0 else np.pi - self.fyaw)
            out[leg] = (np.array([xy[0], xy[1], self.hip_z]), float(yaw))
        return out

    def yaw_servo_pose(self, hip: np.ndarray, yaw: float) -> Pose:
        """Yaw servo in the base frame (m): shaft up, case towards the body centre."""
        u = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        return Pose(np.array([hip[0], hip[1], self.zt]) * MM, frame_from_xz(u, EZ))

    def femur_servo_pose(self) -> Pose:
        """Pitch servo in the coxa frame: horn face at y' = 0 on the pitch axis, case towards the body."""
        return Pose(np.array([self.coxa, -self.ht, self.zf]) * MM, frame_from_xz(EX, EY))

    def knee_servo_pose(self) -> Pose:
        """Knee servo in the femur frame: case bottom on the femur's outer face, horn at y' = knee_y."""
        return Pose(np.array([self.L1, self.knee_y - self.ht, 0.0]) * MM, frame_from_xz(EX, EY))

    # ---- chassis (base frame)
    def outline(self, inset: float, z0: float, z1: float):
        """The chassis outline (rectangle with 45-degree corners clear of the front/rear servos), as a prism."""
        hx, hy = self.fx + self.margin - inset, self.my + self.margin - inset
        shape = Pos(0, 0, (z0 + z1) / 2) * Box(2 * hx, 2 * hy, z1 - z0)
        # corner cut: keep the half-plane within (case_short + c + wall + 1) of the front hips along their legs
        u = np.array([np.cos(self.fyaw), np.sin(self.fyaw)])
        d = float(u @ [self.fx, self.fy]) + self.case_short + self.c + self.wall + 1.0 - inset
        big = 400.0
        for sx in (1, -1):
            for sy in (1, -1):
                n = np.array([sx * u[0], sy * u[1]])
                ang = float(np.degrees(np.arctan2(n[1], n[0])))
                cut = Pos(*(n * (d + big / 2)), (z0 + z1) / 2) * Rot(0, 0, ang) * Box(big, big, z1 - z0 + 2)
                shape -= cut
        return shape

    def chassis(self):
        z0, z1 = self.z_floor, self.zt
        tray = self.outline(0, z0, z1) - self.outline(self.wall, z0 + self.floor, z1 + 1)
        for hip, yaw in self.hips().values():
            pose = self.yaw_servo_pose(hip, yaw)
            tray -= place(servo_mount_holes(self.act, "bottom", self.floor + 2 * self.c, self.screw_d), pose)
        return tray

    def deck_plate(self):
        plate = self.outline(0, self.zt, self.zt + self.deck)
        for hip, yaw in self.hips().values():
            pose = self.yaw_servo_pose(hip, yaw)
            plate -= Pos(hip[0], hip[1], self.zt + self.deck / 2) * Cylinder(self.hd / 2 + 1.0, self.deck + 1)
            plate -= place(servo_mount_holes(self.act, "top", self.deck, self.screw_d), pose)
        return plate

    # ---- leg parts (each in its own link frame)
    def coxa_bracket(self):
        t, r = self.tp, self.hd / 2 + 4.0
        y_in = -(self.ht + self.H)  # femur servo case bottom (y')
        x0, x1 = self.coxa - self.case_long - 2.0, self.coxa + self.case_short + 2.0
        disk = Pos(0, 0, t / 2) * Cylinder(r, t)
        disk -= horn_bolt_holes(self.act, t, 0)
        under = Pos((x0 + x1) / 2, (y_in - t - 3.5) / 2, t / 2) * Box(x1 - x0, -3.5 - (y_in - t), t)
        zt = self.zf + self.W / 2 + 2.0
        wall = Pos((x0 + x1) / 2, y_in - t / 2, zt / 2) * Box(x1 - x0, t, zt)
        part = disk + under + wall
        part -= place(servo_mount_holes(self.act, "bottom", t, self.screw_d), self.femur_servo_pose())
        return part

    def femur(self):
        t, w = self.tp, self.lw
        bar = Pos(0, t / 2, 0) * rounded_bar((0, 0), (self.L1, 0), w, t)
        x0, x1 = self.L1 - self.case_long - 2.0, self.L1 + self.case_short + 2.0
        bar += Pos((x0 + x1) / 2, t / 2, 0) * Box(x1 - x0, t, self.W + 4.0)
        bar -= horn_bolt_holes(self.act, t, 0).rotate(Axis.X, -90)
        bar -= place(servo_mount_holes(self.act, "bottom", t, self.screw_d), self.knee_servo_pose())
        return bar

    def tibia(self):
        t, w = self.tp, self.lw
        bar = Pos(0, t / 2, 0) * rounded_bar((0, 0), (self.L2 - self.fr, 0), w, t)
        bar -= horn_bolt_holes(self.act, t, 0).rotate(Axis.X, -90)
        return bar

    def foot(self):
        ball = Pos(self.L2, self.tp / 2, 0) * Sphere(self.fr)
        return ball - self.tibia()


def build(params: dict, cat: Catalog) -> Robot:
    g = HX1Geometry(params, cat)
    act = params["actuator"]
    mat, foot_mat = params["material"], params["foot_material"]
    lim = params["limits"]
    servo_vis = partial(servo_visual, g.act)
    links: list[Link] = []
    joints: list[Joint] = []
    hips = g.hips()

    # ---------------- base ----------------
    base = Link("base")
    base.printed.append(
        PrintedPart(
            "chassis", "chassis", g.chassis, mat, hardware={"m2_self_tapping_6": 12}, notes="open top up"
        )
    )
    base.printed.append(
        PrintedPart(
            "deck",
            "deck",
            g.deck_plate,
            mat,
            hardware={"m2_self_tapping_6": 12, "m2_5_standoff_10": 4, "m2_5x6_screw": 4},
            notes="sits on the yaw servos; horns through it",
        )
    )
    for leg, (hip, yaw) in hips.items():
        base.purchased.append(PurchasedPart(act, g.yaw_servo_pose(hip, yaw), f"{leg} yaw servo", servo_vis))
    floor = (g.z_floor + g.floor) * MM
    deck_top = (g.zt + g.deck) * MM
    pi = cat["raspberry_pi_5_4gb"]
    base.purchased += [
        PurchasedPart(
            "lipo_3s_1300",
            Pose(np.array([-0.020, 0, floor + cat["lipo_3s_1300"].dims[2] / 2 * MM])),
            "battery",
            lambda: box_visual(cat["lipo_3s_1300"]),
            (0.85, 0.6, 0.1, 1),
        ),
        PurchasedPart(
            "bus_servo_adapter",
            Pose(np.array([0.040, 0, floor + cat["bus_servo_adapter"].dims[2] / 2 * MM])),
            "servo bus adapter",
            lambda: box_visual(cat["bus_servo_adapter"]),
            (0.1, 0.3, 0.7, 1),
        ),
        PurchasedPart(
            "raspberry_pi_5_4gb",
            Pose(np.array([0, 0, deck_top + 0.010 + pi.dims[2] / 2 * MM])),
            "compute",
            lambda: box_visual(pi),
            (0.1, 0.45, 0.2, 1),
        ),
        PurchasedPart("raspberry_pi_active_cooler", Pose(np.array([0, 0, deck_top + 0.030])), "cooler"),
        PurchasedPart(
            "buck_5v_5a",
            Pose(np.array([-0.072, 0, deck_top + cat["buck_5v_5a"].dims[2] / 2 * MM])),
            "5V regulator",
            lambda: box_visual(cat["buck_5v_5a"]),
            (0.6, 0.1, 0.1, 1),
        ),
        PurchasedPart(
            "imu_bno085",
            Pose(np.array([0.060, 0, deck_top + 0.002])),
            "imu",
            lambda: box_visual(cat["imu_bno085"]),
            (0.1, 0.2, 0.6, 1),
        ),
        PurchasedPart("blade_fuse_15a", Pose(np.array([-0.072, 0.025, deck_top + 0.005])), "main fuse"),
        PurchasedPart("power_switch_xt30", Pose(np.array([-0.072, -0.025, deck_top + 0.005])), "main switch"),
    ]
    hx, hy = g.fx + g.margin, g.my + g.margin
    base.collisions.append(
        Collision(
            "box",
            Pose(np.array([0, 0, (g.z_floor + g.zt + g.deck) / 2]) * MM),
            (2 * hx * MM, 2 * hy * MM, (g.zt + g.deck - g.z_floor) * MM),
            "body",
        )
    )
    base.sites["imu"] = np.array([0.060, 0, deck_top + 0.002])
    links.append(base)

    legs_meta = {}
    poses: dict[str, dict[str, float]] = {"zero": {}, "stand": {}}
    rot_y = axis_angle(-EY, 0.0)  # pitch/knee frames start parallel to the coxa frame
    for leg, (hip, yaw) in hips.items():
        coxa = Link(f"{leg}_coxa")
        coxa.printed.append(
            PrintedPart(
                "coxa", "coxa", g.coxa_bracket, mat, hardware={"m2_self_tapping_6": 10}, notes="plate down"
            )
        )
        coxa.purchased.append(PurchasedPart(act, g.femur_servo_pose(), f"{leg} pitch servo", servo_vis))
        coxa.collisions.append(
            Collision(
                "box",
                Pose(np.array([g.coxa - g.off, -(g.ht + g.H / 2), g.zf]) * MM),
                ((g.L + 2) * MM, (g.H + g.tp) * MM, (g.W + 2) * MM),
                "pitch_servo",
            )
        )
        femur = Link(f"{leg}_femur")
        femur.printed.append(
            PrintedPart("femur", "femur", g.femur, mat, hardware={"m2_self_tapping_6": 10}, notes="flat")
        )
        femur.purchased.append(PurchasedPart(act, g.knee_servo_pose(), f"{leg} knee servo", servo_vis))
        femur.collisions.append(
            Collision(
                "box",
                Pose(np.array([g.L1 - g.off, g.tp + g.H / 2, 0]) * MM),
                ((g.L + 2) * MM, (g.H + g.tp) * MM, (g.W + 2) * MM),
                "knee_servo",
            )
        )
        tibia = Link(f"{leg}_tibia")
        tibia.printed.append(
            PrintedPart("tibia", "tibia", g.tibia, mat, hardware={"m2_self_tapping_6": 4}, notes="flat")
        )
        tibia.printed.append(
            PrintedPart("foot", "foot", g.foot, foot_mat, notes="TPU 95A, 100% infill; press-fit + glue")
        )
        tibia.collisions.append(
            Collision(
                "capsule",
                Pose(np.array([(g.L2 - g.fr) / 2, g.tp / 2, 0]) * MM, frame_from_xz(EZ, -EX)),
                (g.lw / 2 * MM, (g.L2 - g.fr) * MM),
                "shank",
            )
        )
        tibia.collisions.append(
            Collision("sphere", Pose(np.array([g.L2, g.tp / 2, 0]) * MM), (g.fr * MM,), "foot", friction=0.9)
        )
        tibia.sites["foot"] = np.array([g.L2, g.tp / 2, 0]) * MM
        links += [coxa, femur, tibia]

        joints += [
            Joint(
                f"{leg}_yaw",
                "base",
                coxa.name,
                Pose(hip * MM, axis_angle(EZ, yaw)),
                (0, 0, 1),
                *lim["yaw"],
                act,
            ),
            Joint(
                f"{leg}_pitch",
                coxa.name,
                femur.name,
                Pose(np.array([g.coxa, 0, g.zf]) * MM, rot_y),
                (0, -1, 0),
                *lim["pitch"],
                act,
            ),
            Joint(
                f"{leg}_knee",
                femur.name,
                tibia.name,
                Pose(np.array([g.L1, g.knee_y, 0]) * MM, rot_y),
                (0, -1, 0),
                *lim["knee"],
                act,
            ),
        ]
        names = [f"{leg}_yaw", f"{leg}_pitch", f"{leg}_knee"]
        legs_meta[leg] = {
            "type": "yaw_pitch_knee",
            "hip_origin": [float(v) for v in hip * MM],
            "mount_yaw": yaw,
            "coxa": g.coxa * MM,
            "pitch_z": g.zf * MM,
            "lateral": g.lateral * MM,
            "l1": g.L1 * MM,
            "l2": g.L2 * MM,
            "joints": names,
            "phase": LEGS[leg][2],
        }
        fem = params["stand"]["femur"]
        poses["zero"].update(dict.fromkeys(names, 0.0))
        poses["stand"].update(dict(zip(names, (0.0, fem, -np.pi / 2 - fem))))

    # sanity: the analytic leg reproduces the stand pose (the MJCF comparison is in tests)
    for lm in legs_meta.values():
        lg = LegYPK.from_meta(lm)
        q = [poses["stand"][j] for j in lg.joints]
        assert np.allclose(lg.ik(lg.fk(q)), q, atol=1e-9)

    return Robot(
        name=params["name"],
        root="base",
        links=links,
        joints=joints,
        params=params,
        poses=poses,
        meta={
            # one leg through its range (pitch x knee grid), and each pair of neighbouring legs swinging towards
            # each other (yaw x yaw grids). All legs are the same parts, but left and right are not mirrored
            "sweep_joints": [
                "L3_yaw",
                "L3_pitch",
                "L3_knee",
                "L1_yaw",
                "L2_yaw",
                "R1_yaw",
                "R2_yaw",
                "R3_yaw",
            ],
            "sweep_grids": [
                ["L3_pitch", "L3_knee"],
                ["L1_yaw", "L2_yaw"],
                ["L2_yaw", "L3_yaw"],
                ["R1_yaw", "R2_yaw"],
                ["R2_yaw", "R3_yaw"],
            ],
            "title": params["title"],
            "status": params["status"],
            "legs": legs_meta,
            "foot_radius": g.fr * MM,
            "walk_test_vx": params["walk_test_vx"],
            "body_size_mm": [2 * hx, 2 * hy, g.zt + g.deck - g.z_floor],
        },
    )
