# SPDX-License-Identifier: CERN-OHL-W-2.0
"""Q1: 12-DoF mini quadruped built from FDM-printed parts and serial bus servos.

Layout (base frame: x forward, y left, z up; legs FL, FR, RL, RR):

    roll  (axis x)  servo inside the chassis, horn on the front/rear wall
    pitch (axis y)  servo in a printed bracket on the roll horn, outside the chassis
    knee  (axis y)  servo at the distal end of the thigh, horn facing inward
    Knees point outward (front knees forward, rear knees backward), so legs never fold under the body.

All geometry is derived from params.yaml + the actuator's catalog geometry, so swapping the
actuator (e.g. variant ``xl430``) regenerates every bracket and pocket.

STATUS: UNVERIFIED. Not yet printed or assembled. Hole patterns for servo mounting are placeholders.
"""

from __future__ import annotations

from functools import partial

import numpy as np
from build123d import Axis, Box, Cylinder, Plane, Pos, Rot, Sphere, mirror

from rhw.cadlib import (
    box_visual,
    horn_bolt_holes,
    place,
    rounded_bar,
    servo_case_box,
    servo_mount_holes,
    servo_visual,
)
from rhw.catalog import Catalog
from rhw.control.leg3 import Leg3
from rhw.geometry import Pose, axis_angle, frame_from_xz
from rhw.model import (
    Collision,
    Fixture,
    Joint,
    Link,
    Locator,
    PrintedPart,
    PurchasedPart,
    Robot,
    site_positions,
)

LEGS = {"FL": (1, 1), "FR": (1, -1), "RL": (-1, 1), "RR": (-1, -1)}
MM = 1e-3
EX, EY, EZ = np.eye(3)


def _mirror(shape, sx: int, sy: int):
    if sx < 0:
        shape = mirror(shape, Plane.YZ)
    if sy < 0:
        shape = mirror(shape, Plane.XZ)
    return shape


class Q1Geometry:
    """Derived dimensions (mm). Kept in one place so CAD, kinematics and IK agree."""

    def __init__(self, p: dict, cat: Catalog):
        self.p = p
        self.act = cat[p["actuator"]]
        g = self.act.get("geometry")
        self.L, self.W, self.H = g["length"], g["width"], g["height"]
        self.off = g["shaft_offset"]
        self.horn_t = g["horn_thickness"]
        self.horn_r = g["horn_diameter"] / 2
        self.c = p["clearance"]
        self.screw_d = p.get("mount_screw_clearance", 2.4)
        b, lg = p["body"], p["leg"]
        self.hx, self.hy = b["hip_x"], b["hip_y"]
        self.wall, self.floor, self.lid = b["wall"], b["floor"], b["lid"]
        self.body_h = b["height"]
        # chassis half width: roll servo case outer extent + clearance + wall
        self.roll_outer = self.hy - self.off + self.L / 2
        self.roll_inner = self.hy - self.off - self.L / 2
        self.body_w = 2 * (self.roll_outer + self.c + self.wall)
        self.bt = lg["bracket_t"]
        self.py = lg["pitch_offset_y"]
        self.px = self.horn_t + self.bt + self.c + self.W / 2
        self.L1, self.L2 = lg["thigh_length"], lg["shank_length"]
        self.lt, self.lw = lg["link_t"], lg["link_width"]
        self.fr = lg["foot_radius"]
        # knee joint origin (thigh frame, left leg): horn face of the inward-facing knee servo
        self.knee_y = self.horn_t - self.H
        # foot centre (shank frame, left leg)
        self.foot_y = -(self.horn_t + self.lt / 2)

    # ---- printed parts (left-front reference geometry, then mirrored) ---------------------------
    def chassis(self):
        hx, w2, h = self.hx, self.body_w / 2, self.body_h
        outer = Pos(0, 0, 0) * Box(2 * hx, 2 * w2, h)
        inner = Pos(0, 0, self.floor / 2 + 1) * Box(
            2 * (hx - self.wall), 2 * (w2 - self.wall), h - self.floor + 2
        )
        shell = outer - inner
        z_floor = -h / 2 + self.floor
        for _, (sx, sy) in LEGS.items():
            # pedestal under each roll servo
            x0, x1 = hx - self.H - 2, hx - self.wall
            ylo, yhi = self.roll_inner - self.c, self.roll_outer + self.c
            ped_h = (-self.W / 2 - self.c) - z_floor
            ped = Pos(sx * (x0 + x1) / 2, sy * (ylo + yhi) / 2, z_floor + ped_h / 2) * Box(
                x1 - x0, yhi - ylo, ped_h
            )
            shell += ped
            # back plate against the case bottom: M2 screws into the servo's bottom-face holes
            rib_x = hx - self.H - self.bt / 2
            rib_ztop = self.W / 2 + self.c
            shell += Pos(sx * rib_x, sy * (ylo + yhi) / 2, (z_floor + rib_ztop) / 2) * Box(
                self.bt, yhi - ylo, rib_ztop - z_floor
            )
            shell -= place(servo_case_box(self.act, self.c), self.roll_servo_pose(sx, sy))
            holes = self.mount_holes(self.bt)
            if holes is not None:
                shell -= place(holes, self.roll_servo_pose(sx, sy))
        # lid bosses with heat-set insert holes
        for bx, by in self.boss_xy():
            boss = Pos(bx, by, (z_floor + h / 2) / 2) * Cylinder(4.0, h / 2 - z_floor)
            shell += boss
            shell -= Pos(bx, by, h / 2 - 3) * Cylinder(2.0, 6.2)
        # cable / drain slots in the floor
        for x in (-30, 30):
            shell -= Pos(x, 0, -h / 2 + self.floor / 2) * Box(16, 8, self.floor + 1)
        return shell

    def mount_holes(self, plate_t: float):
        """Clearance holes for the case-bottom screws through a plate of thickness plate_t (servo frame)."""
        return servo_mount_holes(self.act, "bottom", plate_t, self.screw_d)

    def boss_xy(self):
        bx = self.hx - self.H - self.c - 6
        by = self.body_w / 2 - self.wall - 4
        return [(sx * bx, sy * by) for sx in (1, -1) for sy in (1, -1)]

    def pi_holes_xy(self):
        return [(-10 + sx * 29, sy * 24.5) for sx in (1, -1) for sy in (1, -1)]

    def lid_plate(self):
        z0 = self.body_h / 2
        plate = Pos(0, 0, z0 + self.lid / 2) * Box(2 * self.hx, self.body_w, self.lid)
        for bx, by in self.boss_xy():
            plate -= Pos(bx, by, z0 + self.lid / 2) * Cylinder(1.7, self.lid + 1)
        for x, y in self.pi_holes_xy():
            plate -= Pos(x, y, z0 + self.lid / 2) * Cylinder(1.35, self.lid + 1)
        for x in self.cable_holes_x():  # cable pass-through
            plate -= Pos(x, 0, z0 + self.lid / 2) * Box(12, 24, self.lid + 1)
        return plate

    def cable_holes_x(self):
        return (50, -55)

    def hip_bracket(self, sx: int, sy: int):
        ht, bt, c, W, L, H, off = self.horn_t, self.bt, self.c, self.W, self.L, self.H, self.off
        y_in = self.py - H - bt  # inner wall outer face
        z_bot = -off - L / 2 - c - bt
        z_top = max(self.horn_r + 3, -off + L / 2 + c)
        x_far = ht + bt + 2 * c + W
        y_lo = min(-self.horn_r - 3, y_in)
        horn_plate = Pos(ht + bt / 2, (y_lo + self.py) / 2, (z_bot + z_top) / 2) * Box(
            bt, self.py - y_lo, z_top - z_bot
        )
        bottom = Pos((ht + x_far + bt) / 2, (y_in + self.py) / 2, z_bot + bt / 2) * Box(
            x_far + bt - ht, self.py - y_in, bt
        )
        inner = Pos((ht + x_far + bt) / 2, y_in + bt / 2, (z_bot + z_top) / 2) * Box(
            x_far + bt - ht, bt, z_top - z_bot
        )
        far = Pos(x_far + bt / 2, (y_in + self.py) / 2, z_bot / 2) * Box(bt, self.py - y_in, -z_bot)
        part = horn_plate + bottom + inner + far
        holes = horn_bolt_holes(self.act, bt, ht).rotate(Axis.Y, 90)
        part -= holes
        part -= place(servo_case_box(self.act, c), self.pitch_servo_pose(1, 1))
        holes = self.mount_holes(bt)  # through the inner plate, into the pitch servo's bottom face
        if holes is not None:
            part -= place(holes, self.pitch_servo_pose(1, 1))
        return _mirror(part, sx, sy)

    def thigh(self, sx: int, sy: int):
        ht, lt, c, W, L, H, off, bt = self.horn_t, self.lt, self.c, self.W, self.L, self.H, self.off, self.bt
        bar = rounded_bar((0, 0), (0, -self.L1 + off), self.lw, lt)
        bar = Pos(0, ht + lt / 2, 0) * bar
        # sleeve gripping the knee servo case (back face against the bar)
        depth = 0.6 * H
        cz = -self.L1 + off
        sleeve = Pos(0, ht - depth / 2, cz) * Box(W + 2 * c + 2 * bt, depth, L + 2 * c + 2 * bt)
        sleeve -= Pos(0, ht - depth / 2, cz) * Box(W + 2 * c, depth + 1, L + 2 * c)
        back = Pos(0, ht + lt / 2, cz) * Box(W + 2 * c + 2 * bt, lt, L + 2 * c + 2 * bt)
        part = bar + sleeve + back
        part -= horn_bolt_holes(self.act, lt, ht).rotate(Axis.X, -90)
        holes = self.mount_holes(lt)  # through the back plate, into the knee servo's bottom face
        if holes is not None:
            part -= place(holes, self.knee_servo_pose(1))
        return _mirror(part, 1, sy)

    def shank(self, sx: int, sy: int):
        ht, lt = self.horn_t, self.lt
        bar = rounded_bar((0, 0), (0, -self.L2 + 4), self.lw, lt)
        bar = Pos(0, -(ht + lt / 2), 0) * bar
        bar -= horn_bolt_holes(self.act, lt, ht).rotate(Axis.X, 90)
        return _mirror(bar, 1, sy)

    def foot(self, sx: int, sy: int):
        fy = self.foot_y
        ball = Pos(0, fy, -self.L2) * Sphere(self.fr)
        slot_top = -self.L2 + self.fr + 1
        slot_bot = -self.L2 + 4 - self.lw / 2 - 0.2
        ball -= Pos(0, fy, (slot_top + slot_bot) / 2) * Box(self.lw + 0.4, self.lt + 0.4, slot_top - slot_bot)
        return _mirror(ball, 1, sy)

    # ---- calibration jig (tooling, not part of the robot) -----------------------------------------
    def calib_jig_half(self, feet: list[tuple[float, float, float]]):
        """Front half of the calibration jig in the base frame (mm) with the robot in pose ``calib``.

        The chassis rests on the mating wall and the pin column, two side rails locate y/yaw, a pin in the front floor slot
        locates x, and a hemispherical socket holds each foot ball. The rear half is the same part
        rotated 180 deg about z (tongue/groove + 2 M3 bolts join the halves at x = 0)."""
        cp = self.p["calib"]
        t, fc, lc = cp["wall"], cp["foot_clearance"], cp["locate_clearance"]
        zc = -self.body_h / 2  # chassis underside
        fz = feet[0][2]
        zt = fz - self.fr - t  # table plane
        w2 = self.body_w / 2
        yo = w2 + lc + t
        xe = self.hx - 40.0
        top = zc - zt

        def box(x0, x1, y0, y1, z0, z1):
            return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)

        def diamond(axis: str, u0, u1, z0, z1, thick, at):
            """Rhombic window (45 deg overhangs print without support) through a wall."""
            h = min(u1 - u0, z1 - z0) / 2
            d = Box(h * np.sqrt(2), thick + 2, h * np.sqrt(2)).rotate(Axis.Y, 45)
            if axis == "x":  # wall normal along x
                d = d.rotate(Axis.Z, 90)
                return Pos(at, (u0 + u1) / 2, (z0 + z1) / 2) * d
            return Pos((u0 + u1) / 2, at, (z0 + z1) / 2) * d

        mw = 6.0  # mating wall: holds tongue/groove and the bolts
        part = box(0, xe, -yo, yo, zt, zt + t)  # base plate
        part += box(0, mw, -yo, yo, zt, zc)  # mating wall
        for sy in (1, -1):  # side rails, rise 8 mm along the chassis sides
            part += box(0, xe, *sorted((sy * (w2 + lc), sy * yo)), zt, zc + 8)
        part += box(22, 38, -5, 5, zt, zc)  # column under the floor slot (carries the pin)
        part += box(30 - (8 - lc), 30 + (8 - lc), -3, 3, zc, zc + self.floor - 0.4)  # pin -> slot at x=30
        # lightening windows (walls stay continuous at top, bottom and around the bolts)
        zw0, zw1 = zt + 24, zc - 20
        for sy in (1, -1):
            part -= diamond("x", *sorted((sy * 10, sy * (yo - 8))), zw0, zw1, mw, mw / 2)
            part -= diamond("y", 6, xe - 6, zw0, zw1, t, sy * (yo - t / 2))
        for x, y, _ in feet:
            part += box(mw, x, y - 6, y + 6, zt, zt + 6)  # beam to the socket
            r_tower = self.fr + fc + t
            part += Pos(x, y, (zt + fz + fc) / 2) * Cylinder(r_tower, fz + fc - zt)
            part -= Pos(x, y, fz + fc) * Sphere(self.fr + fc)
        # tongue (+y) / groove (-y) so two copies interlock; bolt holes through the mating wall
        part += box(-3, 0, 16, 24, zt, zt + 20)
        part -= box(0, 3.3, -24.15, -15.85, zt - 1, zt + 20.15)
        for sy in (1, -1):
            part -= Pos(mw / 2, sy * (yo - 12), zc - 12) * Rot(0, 90, 0) * Cylinder(1.7, mw + 2)
        assert top > 20, "calibration pose leaves no room under the chassis"
        return part

    # ---- poses ----------------------------------------------------------------------------------
    def roll_servo_pose(self, sx, sy):
        """Roll servo in the base frame (metres)."""
        return Pose(np.array([sx * self.hx, sy * self.hy, 0.0]) * MM, frame_from_xz(sy * EY, sx * EX))

    def pitch_servo_pose(self, sx, sy):
        """Pitch servo in the hip frame (metres)."""
        return Pose(np.array([sx * self.px, sy * self.py, 0.0]) * MM, frame_from_xz(EZ, sy * EY))

    def knee_servo_pose(self, sy):
        return Pose(np.array([0.0, sy * self.knee_y, -self.L1]) * MM, frame_from_xz(-EZ, -sy * EY))


def build(params: dict, cat: Catalog) -> Robot:
    g = Q1Geometry(params, cat)
    act = params["actuator"]
    mat, foot_mat = params["material"], params["foot_material"]
    lim = params["limits"]
    servo_vis = partial(servo_visual, g.act)
    links: list[Link] = []
    joints: list[Joint] = []

    # ---------------- base ----------------
    base = Link("base")
    base.printed.append(
        PrintedPart(
            "chassis",
            "chassis",
            g.chassis,
            mat,
            hardware={"m3_heat_set_insert": 4},
            notes="print upright, open top up; 4 perimeters",
        )
    )
    base.printed.append(
        PrintedPart(
            "lid",
            "lid",
            g.lid_plate,
            mat,
            hardware={"m3x8_screw": 4, "m2_5_standoff_10": 4, "m2_5x6_screw": 4},
        )
    )
    for leg, (sx, sy) in LEGS.items():
        base.purchased.append(PurchasedPart(act, g.roll_servo_pose(sx, sy), f"{leg} roll servo", servo_vis))
    top = (g.body_h / 2 + g.lid) * MM
    cat_pi = cat["raspberry_pi_5_4gb"]
    base.purchased += [
        PurchasedPart(
            "raspberry_pi_5_4gb",
            Pose(np.array([0, 0, top + 0.010 + cat_pi.dims[2] / 2 * MM])),
            "compute",
            lambda: box_visual(cat_pi),
            (0.1, 0.45, 0.2, 1),
        ),
        PurchasedPart("raspberry_pi_active_cooler", Pose(np.array([0, 0, top + 0.03])), "cooler"),
        PurchasedPart(
            "imu_bno085",
            Pose(np.array([0.030, 0, top + 0.003])),
            "imu",
            lambda: box_visual(cat["imu_bno085"]),
            (0.1, 0.2, 0.6, 1),
        ),
        PurchasedPart(
            "lipo_3s_1300",
            Pose(np.array([0, 0, (-g.body_h / 2 + g.floor + 11.5) * MM])),
            "battery",
            lambda: box_visual(cat["lipo_3s_1300"]),
            (0.85, 0.6, 0.1, 1),
        ),
        PurchasedPart(
            "bus_servo_adapter",
            Pose(np.array([-0.030, 0, 0.006])),
            "servo bus adapter",
            lambda: box_visual(cat["bus_servo_adapter"]),
            (0.1, 0.3, 0.7, 1),
        ),
        PurchasedPart(
            "buck_5v_5a",
            Pose(np.array([0.030, 0, 0.006])),
            "5V regulator",
            lambda: box_visual(cat["buck_5v_5a"]),
            (0.6, 0.1, 0.1, 1),
        ),
        PurchasedPart("blade_fuse_15a", Pose(np.array([0.0, 0.035, 0.0])), "main fuse"),
        PurchasedPart("power_switch_xt30", Pose(np.array([0.0, -0.035, 0.0])), "main switch"),
    ]
    base.collisions.append(
        Collision(
            "box",
            Pose(np.array([0, 0, g.lid / 2 * MM])),
            (2 * g.hx * MM, g.body_w * MM, (g.body_h + g.lid) * MM),
            "body",
        )
    )
    base.sites["imu"] = np.array([0.030, 0, top + 0.003])
    links.append(base)

    stand = params["stand"]["hip_pitch"]
    poses: dict[str, dict[str, float]] = {"zero": {}, "stand": {}}
    legs_meta = {}
    for leg, (sx, sy) in LEGS.items():
        # front legs: knee forward (pitch<0, knee>0); rear legs mirrored
        pf_lo, pf_hi = lim["pitch_front"]
        kf_lo, kf_hi = lim["knee_front"]
        pitch_lim = (pf_lo, pf_hi) if sx > 0 else (-pf_hi, -pf_lo)
        knee_lim = (kf_lo, kf_hi) if sx > 0 else (-kf_hi, -kf_lo)
        kdir = 1 if sx > 0 else -1

        hip = Link(f"{leg}_hip")
        key = f"{'F' if sx > 0 else 'R'}{'L' if sy > 0 else 'R'}"
        hip.printed.append(
            PrintedPart(
                "hip_bracket",
                f"hip_bracket_{key}",
                partial(g.hip_bracket, sx, sy),
                mat,
                hardware={"m2_self_tapping_6": 4},
            )
        )
        hip.purchased.append(PurchasedPart(act, g.pitch_servo_pose(sx, sy), f"{leg} pitch servo", servo_vis))
        hip.collisions.append(
            Collision(
                "box",
                Pose(np.array([sx * g.px, sy * (g.py - g.H / 2), -g.off]) * MM),
                ((g.W + 2 * g.bt) * MM, (g.H + g.bt) * MM, (g.L + 2 * g.bt) * MM),
                "pitch_servo",
            )
        )
        side = "L" if sy > 0 else "R"
        thigh = Link(f"{leg}_thigh")
        thigh.printed.append(
            PrintedPart(
                "thigh", f"thigh_{side}", partial(g.thigh, sx, sy), mat, hardware={"m2_self_tapping_6": 4}
            )
        )
        thigh.purchased.append(PurchasedPart(act, g.knee_servo_pose(sy), f"{leg} knee servo", servo_vis))
        thigh.collisions.append(
            Collision(
                "box",
                Pose(np.array([0, sy * (g.knee_y + g.H / 2), -g.L1 + g.off]) * MM),
                ((g.W + 2 * g.bt) * MM, g.H * MM, (g.L + 2 * g.bt) * MM),
                "knee_servo",
            )
        )
        shank = Link(f"{leg}_shank")
        shank.printed.append(
            PrintedPart(
                "shank", f"shank_{side}", partial(g.shank, sx, sy), mat, hardware={"m2_self_tapping_6": 4}
            )
        )
        shank.printed.append(
            PrintedPart(
                "foot",
                f"foot_{side}",
                partial(g.foot, sx, sy),
                foot_mat,
                notes="TPU 95A, 100% infill; press-fit + glue",
            )
        )
        fy = sy * g.foot_y
        shank.collisions.append(
            Collision(
                "capsule",
                Pose(np.array([0, fy, -g.L2 / 2]) * MM),
                (g.lw / 2 * MM, (g.L2 - g.fr) * MM),
                "shank",
            )
        )
        shank.collisions.append(
            Collision("sphere", Pose(np.array([0, fy, -g.L2]) * MM), (g.fr * MM,), "foot", friction=0.9)
        )
        shank.sites["foot"] = np.array([0, fy, -g.L2]) * MM
        links += [hip, thigh, shank]

        joints += [
            Joint(
                f"{leg}_roll",
                "base",
                hip.name,
                Pose(np.array([sx * g.hx, sy * g.hy, 0]) * MM),
                (1, 0, 0),
                *lim["roll"],
                act,
            ),
            Joint(
                f"{leg}_pitch",
                hip.name,
                thigh.name,
                Pose(np.array([sx * g.px, sy * g.py, 0]) * MM),
                (0, 1, 0),
                *pitch_lim,
                act,
            ),
            Joint(
                f"{leg}_knee",
                thigh.name,
                shank.name,
                Pose(np.array([0, sy * g.knee_y, -g.L1]) * MM),
                (0, 1, 0),
                *knee_lim,
                act,
            ),
        ]
        poses["zero"].update({f"{leg}_roll": 0.0, f"{leg}_pitch": 0.0, f"{leg}_knee": 0.0})
        # kinematic constants for analytic IK (metres), see rhw.control.leg3
        legs_meta[leg] = {
            "roll_origin": [sx * g.hx * MM, sy * g.hy * MM, 0.0],
            "pitch_offset_x": sx * g.px * MM,
            "lateral": sy * (g.py + g.knee_y + g.foot_y) * MM,
            "l1": g.L1 * MM,
            "l2": g.L2 * MM,
            "knee_dir": kdir,
            "joints": [f"{leg}_roll", f"{leg}_pitch", f"{leg}_knee"],
        }

    # standing pose: thigh at +-hip_pitch from vertical, feet splayed outward for lateral stability
    splay = params["stand"]["foot_splay"] * MM
    for lm in legs_meta.values():
        L3 = Leg3.from_meta(lm)
        p = L3.fk([0.0, -lm["knee_dir"] * stand, 2 * lm["knee_dir"] * stand])
        p[1] += np.sign(p[1]) * splay
        poses["stand"].update(dict(zip(lm["joints"], (float(v) for v in L3.ik(p)))))

    # calibration pose: roll 0, thigh at +-calib.hip_pitch, shank back under the pitch axis (well conditioned)
    cal = params["calib"]["hip_pitch"]
    poses["calib"] = {}
    for lm in legs_meta.values():
        kd = lm["knee_dir"]
        poses["calib"].update(dict(zip(lm["joints"], (0.0, -kd * cal, 2 * kd * cal))))

    robot = Robot(
        name=params["name"],
        root="base",
        links=links,
        joints=joints,
        params=params,
        poses=poses,
        meta={
            "sweep_joints": ["FL_roll", "FL_pitch", "FL_knee"],
            "title": params["title"],
            "status": params["status"],
            "legs": legs_meta,
            "foot_radius": g.fr * MM,
            "body_size_mm": [2 * g.hx, g.body_w, g.body_h + g.lid],
            "roll_servo_gap_mm": 2 * g.roll_inner - 2 * g.c,
        },
    )
    robot.fixtures.append(calibration_jig(g, robot))
    return robot


def calibration_jig(g: Q1Geometry, robot: Robot) -> Fixture:
    cp = robot.params["calib"]
    sp = site_positions(robot, robot.poses["calib"])
    feet = [tuple(float(v) / MM for v in sp[f"{leg}_shank/foot"]) for leg in ("FL", "FR")]
    half = PrintedPart(
        "calib_jig_half",
        "calib_jig_half",
        partial(g.calib_jig_half, feet),
        robot.params["material"],
        hardware={"m3x12_screw": 1, "m3_hex_nut": 1},
        notes="print 2x, base plate on the bed; tooling, not part of the robot",
    )
    pt, lc = cp["print_tolerance"], cp["locate_clearance"]
    rail_len = 2 * (g.hx - 40.0)
    return Fixture(
        name="calib_jig",
        pose="calib",
        parts=[(half, Pose()), (half, Pose(np.zeros(3), axis_angle((0, 0, 1), np.pi)))],
        locators=[Locator(f"{leg}_shank", "foot", cp["foot_clearance"] + pt) for leg in LEGS],
        base_tol_mm=lc + pt,
        base_yaw_tol=2 * (lc + pt) / rail_len,
        max_angle_error=float(np.radians(cp["max_angle_error_deg"])),
        title="Calibration jig (2 printed halves, bolted together)",
        usage="Bolt the two halves together on a flat table. Torque OFF: bend each leg to the calib pose "
        "(knees outward), lower the robot so the floor-slot pins and side rails seat the chassis and every "
        "foot sits in its socket, press the feet down, then run `rhw hw calibrate q1 --pose calib --write`.",
    )


def checks(res) -> list:
    """Q1-specific design rules (called by the pipeline after the generic checks)."""
    from rhw.checks import CheckResult

    g = Q1Geometry(res.robot.params, res.catalog)
    # The hip bracket (fixed to the hip) and the knee-servo sleeve (on the thigh) share a y-band and sweep
    # around the pitch axis. Their radial envelopes must not touch at ANY pitch angle.
    bracket_r = float(np.hypot(g.c + g.W / 2 + g.bt, g.off + g.L / 2 + g.c + g.bt))
    sleeve_r = g.L1 - g.off - g.L / 2 - g.c - g.bt
    gap = sleeve_r - bracket_r
    need = 2.0
    return [*_mount_screw_checks(g, CheckResult)] + [
        CheckResult(
            "q1.pitch_sweep_clearance",
            "pass" if gap >= need else "fail",
            f"hip-bracket vs knee-sleeve radial clearance {gap:.1f} mm (need >= {need} mm for any "
            f"hip pitch angle; increase leg.thigh_length if failing)",
            value=round(gap, 2),
            limit=need,
        )
    ]


MIN_MOUNT_SCREWS = 4  # ASSUMPTION: case screws per servo, so a servo cannot rock about one pair of screws


def _mount_screw_checks(g: Q1Geometry, CheckResult) -> list:
    """Each servo case must be screwed to the part that carries it: count case holes (catalog positions)
    whose screw passes through solid printed material (a 1 mm wall around the clearance hole, >= 90 % filled)."""
    from build123d import Cylinder, Pos

    from rhw.cadlib import servo_mount_hole_axes

    axes = servo_mount_hole_axes(g.act, "bottom")
    if not axes:
        return [CheckResult("q1.servo_mount_screws", "warn", f"{g.act.id}: no case-hole data in the catalog")]
    holders = {
        "roll (chassis)": (g.chassis(), g.roll_servo_pose(1, 1), g.bt),
        "pitch (hip bracket)": (g.hip_bracket(1, 1), g.pitch_servo_pose(1, 1), g.bt),
        "knee (thigh)": (g.thigh(1, 1), g.knee_servo_pose(1), g.lt),
    }
    out = []
    r_in = g.screw_d / 2
    for name, (part, pose, t) in holders.items():
        engaged = 0
        for x, y, z in axes:
            ring = Pos(x, y, z - t / 2) * (Cylinder(r_in + 1.0, t) - Cylinder(r_in + 0.01, t))
            ring = place(ring, pose)
            filled = (part & ring).volume / ring.volume
            hole = place(Pos(x, y, z - t / 2) * Cylinder(r_in - 0.05, t * 0.9), pose)
            if filled >= 0.9 and (part & hole).volume < 1e-3:
                engaged += 1
        out.append(
            CheckResult(
                f"q1.servo_mount_screws.{name.split()[0]}",
                "pass" if engaged >= MIN_MOUNT_SCREWS else "fail",
                f"{name}: {engaged} of {len(axes)} case screws pass through solid material "
                f"(need >= {MIN_MOUNT_SCREWS}; hole positions from the catalog, unverified on a real servo)",
                value=engaged,
                limit=MIN_MOUNT_SCREWS,
            )
        )
    return out
