# SPDX-License-Identifier: CERN-OHL-W-2.0
"""HM1: 18-DoF small humanoid (~0.45 m) built from FDM-printed brackets and serial bus servos.

Joints per side: hip yaw / roll / pitch, knee, ankle pitch / roll (legs); shoulder pitch / roll, elbow (arms).
Base frame: x forward, y left, z up; z = 0 is the plane of the hip-yaw horns (underside of the trunk).

One construction everywhere: a servo is screwed into a *cup* of the part that carries it (M2 screws through the
cup floor into the case-bottom holes, catalog positions), and the next part is bolted to its horn. Every
position below follows from the servo dimensions (catalog geometry), the clearance, the plate thickness and the
swing gap, so a different actuator or parameter set regenerates a consistent robot. Geometry is written for
the left side in base coordinates at the zero pose and translated into link frames; the right side is the
mirror image. Joint axes are +x / +y / +z for both sides; hardware.yaml signs map them to the servos.

STATUS: UNVERIFIED. Not printed or assembled. First design iteration: kinematics, masses, clearances and
standing and walking in simulation and the calibration jig are checked (rhw check hm1).
"""

from __future__ import annotations

from functools import partial

import numpy as np
from build123d import Box, Cylinder, Plane, Pos, Rot, mirror

from rhw.cadlib import (
    box_visual,
    horn_bolt_holes,
    place,
    servo_case_box,
    servo_mount_hole_axes,
    servo_mount_holes,
    servo_visual,
)
from rhw.catalog import Catalog
from rhw.geometry import Pose, frame_from_xz
from rhw.model import (
    Collision,
    Fixture,
    Joint,
    Link,
    Locator,
    PartError,
    PrintedPart,
    PurchasedPart,
    Robot,
    site_positions,
)

MM = 1e-3
EX, EY, EZ = np.eye(3)
SIDES = {"L": 1, "R": -1}


def _box(x0, x1, y0, y1, z0, z1):
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)


class HM1Geometry:
    """Derived dimensions and servo placements (mm, base frame at the zero pose, left side)."""

    def __init__(self, p: dict, cat: Catalog):
        self.p = p
        self.act = cat[p["actuator"]]
        g = self.act.get("geometry")
        self.L, self.W, self.H, self.off = g["length"], g["width"], g["height"], g["shaft_offset"]
        self.ht, self.hr = g["horn_thickness"], g["horn_diameter"] / 2
        self.fe = self.L / 2 - self.off  # case extent on the shaft side of the shaft (servo +x)
        self.be = self.L / 2 + self.off  # case extent away from the shaft (servo -x)
        self.hw = self.W / 2
        self.c, self.t = p["clearance"], p["bracket_t"]
        self.cw = self.c + self.t  # cup wall offset from the case
        self.gap = p["swing_gap"]
        self.screw_d = p.get("mount_screw_clearance", 2.4)
        self.hpad = self.hr + 3.0  # plate margin around a horn
        tr, lg, arm = p["trunk"], p["leg"], p["arm"]
        self.xd, self.yw, self.zt, self.wall = tr["half_depth"], tr["half_width"], tr["height"], tr["wall"]
        hy = tr["hip_y"]
        c, t, ht, H, fe, be, hw = self.c, self.t, self.ht, self.H, self.fe, self.be, self.hw
        # ---- leg (left). Name -> (shaft point on the horn face, servo x axis, servo z = shaft axis)
        s = {}
        s["hip_yaw"] = ((0.0, hy, 0.0), EY, -EZ)  # in the trunk, horn down, case inward
        z_r = -(ht + t + c + be)  # roll case top touches the yaw-bracket plate
        s["hip_roll"] = ((H / 2, hy, z_r), -EZ, EX)  # horn forward, case up
        x_p = H / 2 + ht - c - fe  # pitch case front end against the roll-bracket plate
        y_p = hy + H / 2
        z_p = z_r - (fe + c + t + self.gap + t + c + hw)  # pitch cup clears the roll cup by the swing gap
        s["hip_pitch"] = ((x_p, y_p, z_p), EX, EY)  # horn outward, case backward
        y_k = y_p + ht - c - H  # knee case bottom against the thigh plate
        z_k = z_p - lg["thigh_length"]
        s["knee"] = ((x_p, y_k, z_k), -EZ, -EY)  # horn inward, case up
        y_a = y_k - ht + H + c  # ankle case bottom against the shank plate
        z_a = z_k - lg["shank_length"]
        s["ankle_pitch"] = ((x_p, y_a, z_a), -EZ, EY)  # horn outward, case up
        y_ar = y_a + ht - c - fe  # ankle-roll case end against the ankle-bracket plate
        z_ar = z_a - lg["ankle_roll_drop"]
        s["ankle_roll"] = ((x_p + H / 2, y_ar, z_ar), EY, EX)  # horn forward, case inward
        # ---- arm (left)
        z_sh = self.zt - t - c - fe - 2.0
        s["shoulder_pitch"] = ((0.0, self.yw, z_sh), EZ, EY)  # in the trunk side, horn outward, case down
        y_s2 = self.yw + ht + t + c + hw
        s["shoulder_roll"] = ((H / 2, y_s2, z_sh), EZ, EX)  # horn forward, case down
        x_e = H / 2 + ht - c - hw
        y_e = max(y_s2 + (H + self.cw) / 2, self.yw + 2.0 + H + self.cw)  # clear of the trunk side
        z_e = z_sh - arm["upper_length"]
        s["elbow"] = ((x_e, y_e, z_e), -EZ, EY)  # horn outward, case up
        self.servo = s
        # The ankle bracket (with the ankle-roll cup) swings about the ankle-pitch axis past the lower end of the
        # shank cup: the roll cup must stay outside the radius of the shank-cup corner at ANY ankle-pitch angle.
        self.r_shank_corner = float(np.hypot(hw + c + t, fe + c + t))
        self.z_ankle_roll_min = z_a - (self.r_shank_corner + self.gap + t + c + hw)
        # sole: its top clears the ankle-roll cup at the roll limit
        roll = max(abs(v) for v in p["limits"]["ankle_roll"])
        far = be + c + t  # cup extent away from the roll axis along y (inner end)
        self.sole_drop = far * np.sin(roll) + (hw + c + t) * np.cos(roll) + 1.0
        so = lg["sole"]
        self.sole = so
        self.z_sole_top = z_ar - self.sole_drop
        self.z_ground = self.z_sole_top - so["thickness"] - so["pad"]
        self.sole_y = (
            hy + so.get("y_offset", 0.0) - so["width"] / 2,
            hy + so.get("y_offset", 0.0) + so["width"] / 2,
        )
        self.sole_x = (so["x_offset"] - so["length"] / 2, so["x_offset"] + so["length"] / 2)

    # ------------------------------------------------------------------------------- helpers
    def pos(self, name):
        return np.array(self.servo[name][0], float)

    def pose_mm(self, name, origin=(0.0, 0.0, 0.0)) -> Pose:
        """Servo pose (metres) relative to a link origin given in mm (base axes)."""
        p, x, z = self.servo[name]
        return Pose((np.array(p) - np.array(origin)) * MM, frame_from_xz(x, z))

    def cup(self, name):
        """Cup holding servo ``name`` (base frame, mm): floor against the case bottom with screw holes, walls up
        to ``cup_open`` of the height below the horn face."""
        c, t, H, L, W, off = self.c, self.t, self.H, self.L, self.W, self.off
        zlo, zhi = -H - c - t, -self.p["cup_open"] * H
        outer = Pos(-off, 0, (zlo + zhi) / 2) * Box(L + 2 * self.cw, W + 2 * self.cw, zhi - zlo)
        return place(outer - servo_case_box(self.act, c), self.pose_mm(name)) - self.case_holes(name)

    def case_holes(self, name):
        """Clearance holes for the case screws of servo ``name`` through its cup floor (base frame, mm). Cut
        after any union, so a plate that overlaps the cup floor does not close them."""
        holes = servo_mount_holes(self.act, "bottom", self.t + 2 * self.c, self.screw_d)
        return place(holes, self.pose_mm(name)) if holes is not None else Pos(0, 0, 0) * Box(0.01, 0.01, 0.01)

    def horn_holes(self, name):
        """Bolt holes for the horn of servo ``name`` through a plate lying on it (base frame, mm)."""
        return place(horn_bolt_holes(self.act, self.t, self.ht), self.pose_mm(name))

    def plate_on_horn(self, name, lo, hi):
        """Plate of thickness t on the horn of ``name``, spanning base-frame box ``lo``..``hi`` on the other axes."""
        p, _, z = self.servo[name]
        k = int(np.argmax(np.abs(z)))
        sgn = float(np.sign(z[k]))
        a = p[k] + sgn * self.ht
        b = a + sgn * self.t
        rng = [list(lo), list(hi)]
        rng[0][k], rng[1][k] = min(a, b), max(a, b)
        return _box(rng[0][0], rng[1][0], rng[0][1], rng[1][1], rng[0][2], rng[1][2])

    # ------------------------------------------------------------------------------- printed parts (base frame)
    def trunk(self):
        xd, yw, zt, w = self.xd, self.yw, self.zt, self.wall
        c, t, H, cw = self.c, self.t, self.H, self.cw
        z_pelvis = H + c + t  # top of the yaw cups
        outer = _box(-xd + w, xd, -yw, yw, 0, zt)  # the back wall is the separate cover
        cavity = _box(-xd + w - 1, xd - w, -yw + w, yw - w, z_pelvis, zt - w)
        z_sh = self.servo["shoulder_pitch"][0][2]
        for sy in (1, -1):  # solid shoulder blocks hold the shoulder-pitch servos
            y0, y1 = sorted((sy * (yw - H - cw), sy * yw))
            cavity -= _box(-xd, xd, y0, y1, z_sh - self.be - cw, zt)
        part = outer - cavity
        # pelvis: hollow around the two yaw cups
        hy = self.servo["hip_yaw"][0][1]
        pel = _box(-xd + w, xd - w, -yw + w, yw - w, w, z_pelvis)
        for sy in (1, -1):
            y0, y1 = sorted((sy * (hy - self.be - cw), sy * (hy + self.fe + cw)))
            pel -= _box(-self.hw - cw, self.hw + cw, y0, y1, 0, z_pelvis)
        part -= pel
        for name in ("hip_yaw", "shoulder_pitch"):
            for sy in (1, -1):
                pocket = place(servo_case_box(self.act, c), self.pose_mm(name))
                holes = servo_mount_holes(self.act, "bottom", t + 2 * c, self.screw_d)
                if sy < 0:
                    pocket = mirror(pocket, Plane.XZ)
                part -= pocket
                if holes is not None:
                    h = place(holes, self.pose_mm(name))
                    part -= mirror(h, Plane.XZ) if sy < 0 else h
        for sy in (1, -1):  # cable pass-throughs to the legs
            part -= _box(-6, 6, sy * hy - 6, sy * hy + 6, -1, w + 1)
        return part - self.pelvis_pin_holes()

    def pelvis_pin_holes(self):
        """Holes for the calibration-jig pins in the pelvis floor: round at ``calib.pins[0]``, a slot along the
        line to ``calib.pins[1]`` (so the pair locates x, y and yaw without over-constraining)."""
        cp = self.p["calib"]
        r = cp["pin_d"] / 2 + cp["locate_clearance"]
        (x0, y0), (x1, y1) = cp["pins"]
        h = self.wall + 2
        holes = Pos(x0, y0, h / 2 - 1) * Cylinder(r, h)
        u = np.array([x1 - x0, y1 - y0]) / np.hypot(x1 - x0, y1 - y0)
        slot_len = 3.0
        for s in (-slot_len / 2, slot_len / 2):
            holes += Pos(x1 + s * u[0], y1 + s * u[1], h / 2 - 1) * Cylinder(r, h)
        ang = float(np.degrees(np.arctan2(u[1], u[0])))
        holes += Pos(x1, y1, h / 2 - 1) * Rot(0, 0, ang) * Box(slot_len, 2 * r, h)
        return holes

    def back_cover(self):
        xd, yw, zt, w = self.xd, self.yw, self.zt, self.wall
        return _box(-xd, -xd + w, -yw, yw, 0, zt)

    def hip_yaw_bracket(self):
        hy = self.servo["hip_yaw"][0][1]
        x_lo = self.servo["hip_roll"][0][0] - self.H - self.cw
        part = self.plate_on_horn(
            "hip_yaw", (x_lo, hy - self.hw - self.cw, 0), (self.hpad, hy + self.hw + self.cw, 0)
        )
        return part + self.cup("hip_roll") - self.horn_holes("hip_yaw") - self.case_holes("hip_roll")

    def hip_roll_bracket(self):
        (_, y_p, z_p), (_, hy, z_r) = self.servo["hip_pitch"][0], self.servo["hip_roll"][0]
        y_lo = y_p - self.H - self.cw
        y_hi = max(y_p - self.p["cup_open"] * self.H, hy + self.hpad)
        lo, hi = (0, y_lo, z_p - self.hw - self.cw), (0, y_hi, z_r + self.hpad)
        return (
            self.plate_on_horn("hip_roll", lo, hi)
            + self.cup("hip_pitch")
            - self.horn_holes("hip_roll")
            - self.case_holes("hip_pitch")
        )

    def thigh(self):
        (x_p, _, z_p), (_, _, z_k) = self.servo["hip_pitch"][0], self.servo["knee"][0]
        r = self.hw + self.cw
        lo, hi = (x_p - r, 0, z_k - self.fe - self.cw), (x_p + r, 0, z_p + self.hpad)
        return (
            self.plate_on_horn("hip_pitch", lo, hi)
            + self.cup("knee")
            - self.horn_holes("hip_pitch")
            - self.case_holes("knee")
        )

    def shank(self):
        (x_k, _, z_k), (_, _, z_a) = self.servo["knee"][0], self.servo["ankle_pitch"][0]
        r = self.hw + self.cw
        lo, hi = (x_k - r, 0, z_a - self.fe - self.cw), (x_k + r, 0, z_k + self.hpad)
        return (
            self.plate_on_horn("knee", lo, hi)
            + self.cup("ankle_pitch")
            - self.horn_holes("knee")
            - self.case_holes("ankle_pitch")
        )

    def ankle_bracket(self):
        (x_a, _, z_a), (x_ar, _, z_ar) = self.servo["ankle_pitch"][0], self.servo["ankle_roll"][0]
        x_lo = min(x_ar - self.H - self.cw, x_a - self.hpad)
        x_hi = max(x_ar - self.p["cup_open"] * self.H, x_a + self.hpad)
        lo, hi = (x_lo, 0, z_ar - self.hw - self.cw), (x_hi, 0, z_a + self.hpad)
        return (
            self.plate_on_horn("ankle_pitch", lo, hi)
            + self.cup("ankle_roll")
            - self.horn_holes("ankle_pitch")
            - self.case_holes("ankle_roll")
        )

    def foot(self):
        (_, y_ar, z_ar) = self.servo["ankle_roll"][0]
        so = self.sole
        z0 = self.z_sole_top - so["thickness"]
        plate = self.plate_on_horn(
            "ankle_roll", (0, y_ar - self.hpad, z0), (0, y_ar + self.hpad, z_ar + self.hpad)
        )
        sole = _box(*self.sole_x, *self.sole_y, z0, self.z_sole_top)
        return plate + sole - self.horn_holes("ankle_roll")

    def sole_pad(self):
        so = self.sole
        z1 = self.z_sole_top - so["thickness"]
        return _box(
            self.sole_x[0] + 2, self.sole_x[1] - 2, self.sole_y[0] + 2, self.sole_y[1] - 2, z1 - so["pad"], z1
        )

    def shoulder_bracket(self):
        (x_s2, _, z_sh) = self.servo["shoulder_roll"][0]
        lo = (x_s2 - self.H - self.cw, 0, z_sh - self.be - self.cw)
        hi = (self.hpad, 0, z_sh + max(self.fe + self.cw, self.hpad))
        return (
            self.plate_on_horn("shoulder_pitch", lo, hi)
            + self.cup("shoulder_roll")
            - self.horn_holes("shoulder_pitch")
            - self.case_holes("shoulder_roll")
        )

    def upper_arm(self):
        (_, y_s2, z_sh), (_, y_e, z_e) = self.servo["shoulder_roll"][0], self.servo["elbow"][0]
        lo = (0, min(y_s2 - self.hpad, y_e - self.H - self.cw), z_e - self.fe - self.cw)
        hi = (0, max(y_s2 + self.hpad, y_e - self.p["cup_open"] * self.H), z_sh + self.hpad)
        return (
            self.plate_on_horn("shoulder_roll", lo, hi)
            + self.cup("elbow")
            - self.horn_holes("shoulder_roll")
            - self.case_holes("elbow")
        )

    def forearm(self):
        (x_e, y_e, z_e) = self.servo["elbow"][0]
        fl = self.p["arm"]["forearm_length"]
        plate = self.plate_on_horn(
            "elbow", (x_e - self.hpad, 0, z_e - fl), (x_e + self.hpad, 0, z_e + self.hpad)
        )
        y_in = y_e + self.ht
        hand = _box(x_e - 12, x_e + 12, y_in - 18, y_in, z_e - fl - 10, z_e - fl + 14)
        return plate + hand - self.horn_holes("elbow")

    # ---- calibration jig (tooling, not part of the robot) -----------------------------------------
    # Base frame (mm), robot in pose `calib` (sitting). The robot is lowered onto the jig from above, so the jig
    # may only touch the robot from below where nothing of the robot is underneath: the pelvis floor in the
    # strip between the legs, the soles and the hand blocks. Pedestal behind the heels (walls), split at
    # mid-height for a 220 mm bed (tongues in grooves along the side walls + 4 M3 bolts).
    def jig_layout(self, sites: dict) -> dict:
        """Derived jig dimensions from the left-side site positions in pose `calib` (mm)."""
        cp, so = self.p["calib"], self.sole
        sc, t = cp["sole_clearance"], cp["wall"]
        sole = np.array(sites["sole"])
        xh, yh, zh = sites["hand"]
        zg = float(sole[:, 2].min())
        xs0, xs1 = float(sole[:, 0].min()), float(sole[:, 0].max())
        ys0, ys1 = float(sole[:, 1].min()), float(sole[:, 1].max())
        cup = (12.0 + sc + t, 9.0 + sc + t)  # hand block 24 x 18 (forearm()) + clearance + wall
        x0 = min(xh - cup[0] - 3.0, xs0 - sc - t - 40.0)  # the cup is pitched with the forearm
        # hip-pitch cups (on the hip-roll bracket, they do not move with hip pitch) hang over the pedestal
        z_cup = self.servo["hip_pitch"][0][2] - self.hw - self.cw
        y_pitch_in = self.servo["hip_pitch"][0][1] - self.H - self.cw  # inner face of the hip-pitch cups
        return {
            "zg": zg,
            "x0": x0,
            "x1": xs1 + sc + t,  # plate front
            "xp": xs0 - sc - t,  # pedestal front = heel pocket wall
            "Y": yh + cup[1],  # half width (hand cups)
            "z_top": z_cup - 8.0,  # top of the wide pedestal
            "zs": round((zg + z_cup) / 2),  # split plane
            "hand": (float(xh), float(yh), float(zh)),
            "cup": cup,
            "sole": (xs0, xs1, ys0, ys1),
            "zw": zg + so["pad"] + 3.0,  # pocket walls hold 3 mm of the sole edge
            "neck_x": (-(self.xd - self.wall) + 0.2, -8.0),  # pelvis floor behind the hip-pitch axes
            "neck_y": min(y_pitch_in, ys0 + 50) - 1.5,
            "spine_y": ys0 - sc - t - 1.5,  # front strip: between the sole pockets
            "spine_x1": self.xd - 0.5,
        }

    def _jig_pedestal(self, j, z0, z1):
        """Walls of the pedestal (left half, y >= 0) between z0 and z1."""
        r = self.p["calib"]["rib"]
        x0, xp, Y = j["x0"], j["xp"], j["Y"]
        part = _box(x0, x0 + r, 0, Y, z0, z1) + _box(xp - r, xp, 0, Y, z0, z1)  # back and front walls
        part += _box(x0, xp, 0, r / 2, z0, z1)  # half centre wall
        part += _box(
            x0, j["x1"], Y - r, Y, z0, min(z1, j["zs"] + 20)
        )  # side wall, beside the soles to the toes
        part += _box(x0, xp, j["neck_y"] - r, j["neck_y"], z0, z1)  # under the pelvis strip edge
        return part

    def _jig_joint(self, j, grow=0.0):
        """Tongue along the side wall (grow > 0: the matching groove) and its 2 M3 bolt holes (along y)."""
        r = self.p["calib"]["rib"]
        x0, Y, zs = j["x0"], j["Y"], j["zs"]
        yc = Y - r / 2
        x1 = j["x1"]
        tongue = _box(x0 + 8 - grow, x1 - 8 + grow, yc - 1.5 - grow, yc + 1.5 + grow, zs - 1, zs + 8 + grow)
        bolts = None
        for x in (x0 + 16, x1 - 16):
            b = Pos(x, yc, zs + 4) * Rot(90, 0, 0) * Cylinder(1.7, r + 2)
            bolts = b if bolts is None else bolts + b
        return tongue, bolts

    def _hand_cup(self, j, pitch: float):
        """Cup under the hand block (24 x 18 x 24 in the forearm frame, which is pitched by ``pitch`` about y).
        The pocket is swept upwards, so no wall overhangs the block and it drops in vertically."""
        cp = self.p["calib"]
        sc, t = cp["sole_clearance"], cp["wall"]
        xh, yh, zh = j["hand"]
        rot = Rot(0, float(np.degrees(pitch)), 0)
        cup = Pos(xh, yh, zh) * rot * _box(-12 - sc - t, 12 + sc + t, -9 - sc - t, 9 + sc + t, -6, 6)
        pocket = rot * _box(-12 - sc, 12 + sc, -9 - sc, 9 + sc, 0, 24)
        for dz in np.arange(0.0, 40.0, 2.0):
            cup -= Pos(xh, yh, zh + dz) * pocket
        return cup

    def calib_jig_lower(self, sites: dict):
        """Plate with the sole pockets and the lower half of the pedestal (tongues + bolt holes on top)."""
        cp = self.p["calib"]
        j = self.jig_layout(sites)
        sc, t, zg, (xs0, xs1, ys0, ys1) = cp["sole_clearance"], cp["wall"], j["zg"], j["sole"]
        xh, yh, _ = j["hand"]
        left = self._jig_pedestal(j, zg, j["zs"])
        left += _box(xh - 7, xh + 7, yh - 7, yh + 7, zg, j["zs"])  # hand post
        tongue, bolts = self._jig_joint(j)
        ring = _box(xs0 - sc - t, xs1 + sc + t, ys0 - sc - t, ys1 + sc + t, zg, j["zw"])
        ring -= _box(xs0 - sc, xs1 + sc, ys0 - sc, ys1 + sc, zg - 1, j["zw"] + 1)
        left = (left + tongue + ring) - bolts
        plate = _box(j["x0"], j["x1"], -j["Y"], j["Y"], zg - cp["plate"], zg)
        return plate + left + mirror(left, Plane.XZ)

    def calib_jig_upper(self, sites: dict):
        """Upper half of the pedestal: the neck under the pelvis (two pins), and the hand posts with cups."""
        cp = self.p["calib"]
        j = self.jig_layout(sites)
        cap = cp["cap"]
        xh, yh, zh = j["hand"]
        (nx0, nx1), ny, sy, z_top = j["neck_x"], j["neck_y"], j["spine_y"], j["z_top"]
        left = self._jig_pedestal(j, j["zs"], z_top)
        left += _box(nx0, nx1, 0, ny, z_top - 1, 0)  # neck under the pelvis floor
        left += _box(j["xp"] - cp["rib"], nx1, 0, ny, z_top - cp["rib"], z_top)  # roof joining the walls
        left += _box(nx1 - 0.1, j["spine_x1"], 0, sy, -cap, 0)  # front strip under the pelvis
        left += _box(
            xh - 7, xh + 7, yh - 7, yh + 7, j["zs"], zh - 8
        )  # hand post, below the pitched cup floor
        left += self._hand_cup(j, sites["hand_pitch"])
        groove, bolts = self._jig_joint(j, grow=cp["locate_clearance"])
        left = left - groove - bolts
        part = left + mirror(left, Plane.XZ)
        # no contact with the hip-yaw servo cases, which end flush with the pelvis floor
        y_case = self.servo["hip_yaw"][0][1] - self.be - self.c
        hw = self.hw + self.c + 1.0
        for s in (1, -1):
            part -= _box(-hw, hw, *sorted((s * (y_case - 1.0), s * 40.0)), -1.0, 1.0)
        h = self.wall + 1.5
        for x, y in cp["pins"]:
            part += Pos(x, y, h / 2) * Cylinder(cp["pin_d"] / 2, h)
        return part


# links: name -> (servo whose horn drives it, servo it carries or None)
LEG = [
    ("hip_yaw", "hip_yaw", "hip_roll"),
    ("hip_roll", "hip_roll", "hip_pitch"),
    ("thigh", "hip_pitch", "knee"),
    ("shank", "knee", "ankle_pitch"),
    ("ankle", "ankle_pitch", "ankle_roll"),
    ("foot", "ankle_roll", None),
]
ARM = [
    ("shoulder", "shoulder_pitch", "shoulder_roll"),
    ("upper_arm", "shoulder_roll", "elbow"),
    ("forearm", "elbow", None),
]
JOINT_NAMES = {
    "hip_yaw": "hip_yaw",
    "hip_roll": "hip_roll",
    "hip_pitch": "hip_pitch",
    "knee": "knee",
    "ankle_pitch": "ankle_pitch",
    "ankle_roll": "ankle_roll",
    "shoulder_pitch": "shoulder_pitch",
    "shoulder_roll": "shoulder_roll",
    "elbow": "elbow",
}
AXES = {
    "hip_yaw": (0, 0, 1),
    "hip_roll": (1, 0, 0),
    "hip_pitch": (0, 1, 0),
    "knee": (0, 1, 0),
    "ankle_pitch": (0, 1, 0),
    "ankle_roll": (1, 0, 0),
    "shoulder_pitch": (0, 1, 0),
    "shoulder_roll": (1, 0, 0),
    "elbow": (0, 1, 0),
}
MIRRORED_LIMITS = {"hip_roll", "ankle_roll", "shoulder_roll", "hip_yaw"}  # rotation sense flips with y
PARTS = {
    "hip_yaw": "hip_yaw_bracket",
    "hip_roll": "hip_roll_bracket",
    "thigh": "thigh",
    "shank": "shank",
    "ankle": "ankle_bracket",
    "foot": "foot",
    "shoulder": "shoulder_bracket",
    "upper_arm": "upper_arm",
    "forearm": "forearm",
}


def _mirror_y(v):
    return np.array([v[0], -v[1], v[2]], float)


def servo_pose(g: HM1Geometry, servo: str, sy: int, origin_mm) -> Pose:
    """Pose (metres) of a servo of side ``sy`` relative to a link origin (mm, base axes)."""
    p, x, z = g.servo[servo]
    if sy < 0:
        p, x, z = _mirror_y(p), _mirror_y(x), _mirror_y(z)
    return Pose((np.array(p) - np.array(origin_mm)) * MM, frame_from_xz(x, z))


def joint_origin_mm(g: HM1Geometry, servo: str, sy: int) -> np.ndarray:
    p = np.array(g.servo[servo][0], float)
    return _mirror_y(p) if sy < 0 else p


def _part(g: HM1Geometry, method: str, origin_mm, sy: int):
    """Printed part of side ``sy`` in the frame of its link (origin given for the left side)."""
    shape = Pos(*(-np.asarray(origin_mm, float))) * getattr(g, method)()
    return mirror(shape, Plane.XZ) if sy < 0 else shape


def build(params: dict, cat: Catalog) -> Robot:
    g = HM1Geometry(params, cat)
    act = params["actuator"]
    mat, pad_mat = params["material"], params["foot_material"]
    lim = params["limits"]
    servo_vis = partial(servo_visual, g.act)
    links: list[Link] = []
    joints: list[Joint] = []

    # ---------------- trunk ----------------
    base = Link("base")
    base.printed.append(
        PrintedPart(
            "trunk",
            "trunk",
            g.trunk,
            mat,
            hardware={"m3_heat_set_insert": 6, "m2_self_tapping_6": 24},
            notes="print upright, back side open towards you; 3 perimeters",
        )
    )
    base.printed.append(
        PrintedPart("back_cover", "back_cover", g.back_cover, mat, hardware={"m3x8_screw": 6})
    )
    for side, sy in SIDES.items():
        for s in ("hip_yaw", "shoulder_pitch"):
            base.purchased.append(
                PurchasedPart(act, servo_pose(g, s, sy, (0, 0, 0)), f"{side} {s} servo", servo_vis)
            )
    z_floor = g.H + g.c + g.t
    xd, w = g.xd, g.wall
    Ryzx = np.column_stack([EY, EZ, EX])  # box (x, y, z) -> base (y, z, x)
    Rzxy = np.column_stack([EZ, EX, EY])
    cat_pi, cat_bat = cat["raspberry_pi_5_4gb"], cat["lipo_3s_1300"]
    pi_x = -xd + w + 2 + cat_pi.dims[2] / 2
    bat_x = pi_x + cat_pi.dims[2] / 2 + 3 + cat_bat.dims[2] / 2
    imu_pos = np.array([bat_x, g.yw - w - 16, z_floor + 2]) * MM
    base.purchased += [
        PurchasedPart(
            "raspberry_pi_5_4gb",
            Pose(np.array([pi_x, 0, z_floor + 2 + cat_pi.dims[1] / 2]) * MM, Ryzx),
            "compute",
            lambda: box_visual(cat_pi),
            (0.1, 0.45, 0.2, 1),
        ),
        PurchasedPart(
            "raspberry_pi_active_cooler", Pose(np.array([pi_x + 12, 0, z_floor + 30]) * MM), "cooler"
        ),
        PurchasedPart(
            "lipo_3s_1300",
            Pose(np.array([bat_x, 0, z_floor + 1 + cat_bat.dims[1] / 2]) * MM, Ryzx @ np.diag([1, 1, 1])),
            "battery",
            lambda: box_visual(cat_bat),
            (0.85, 0.6, 0.1, 1),
        ),
        PurchasedPart(
            "imu_bno085",
            Pose(imu_pos),
            "imu",
            lambda: box_visual(cat["imu_bno085"]),
            (0.1, 0.2, 0.6, 1),
        ),
        PurchasedPart(
            "bus_servo_adapter",
            Pose(np.array([0, -10, g.zt - 40]) * MM, Rzxy),
            "servo bus adapter",
            lambda: box_visual(cat["bus_servo_adapter"]),
            (0.1, 0.3, 0.7, 1),
        ),
        PurchasedPart(
            "buck_5v_5a",
            Pose(np.array([0, 10, g.zt - 40]) * MM, Rzxy),
            "5V regulator",
            lambda: box_visual(cat["buck_5v_5a"]),
            (0.6, 0.1, 0.1, 1),
        ),
        PurchasedPart("blade_fuse_15a", Pose(np.array([10, 0, g.zt - 15]) * MM), "main fuse"),
        PurchasedPart("power_switch_xt30", Pose(np.array([20, 0, g.zt - 15]) * MM), "main switch"),
    ]
    base.collisions.append(
        Collision(
            "box", Pose(np.array([0, 0, g.zt / 2]) * MM), (2 * xd * MM, 2 * g.yw * MM, g.zt * MM), "trunk"
        )
    )
    base.sites["imu"] = imu_pos
    links.append(base)

    poses: dict[str, dict[str, float]] = {"zero": {}, "stand": {}, "calib": {}}
    st = params["stand"]
    cp = params["calib"]
    cal = {k: cp[k] for k in ("hip_pitch", "knee", "ankle_pitch", "shoulder_pitch", "elbow")}
    for side, sy in SIDES.items():
        for chain, root in ((LEG, "base"), (ARM, "base")):
            parent, parent_origin = root, np.zeros(3)
            for link_name, driver, carried in chain:
                origin = joint_origin_mm(g, driver, sy)
                lk = Link(f"{side}_{link_name}")
                key = f"{PARTS[link_name]}_{side}"
                lk.printed.append(
                    PrintedPart(
                        PARTS[link_name],
                        key,
                        partial(_part, g, PARTS[link_name], g.servo[driver][0], sy),
                        mat,
                        hardware={"m2_self_tapping_6": 4 + (6 if carried else 0)},  # horn + case screws
                    )
                )
                if carried:
                    lk.purchased.append(
                        PurchasedPart(
                            act, servo_pose(g, carried, sy, origin), f"{side} {carried} servo", servo_vis
                        )
                    )
                if link_name == "foot":
                    lk.printed.append(
                        PrintedPart(
                            "sole_pad",
                            f"sole_pad_{side}",
                            partial(_part, g, "sole_pad", g.servo[driver][0], sy),
                            pad_mat,
                            notes="TPU 95A, glued to the sole",
                        )
                    )
                _collisions(g, lk, link_name, sy, origin)
                lo, hi = lim[driver]
                if sy < 0 and driver in MIRRORED_LIMITS:
                    lo, hi = -hi, -lo
                jn = f"{side}_{JOINT_NAMES[driver]}"
                joints.append(
                    Joint(jn, parent, lk.name, Pose((origin - parent_origin) * MM), AXES[driver], lo, hi, act)
                )
                poses["zero"][jn] = 0.0
                v = float(st.get(driver, 0.0))
                poses["stand"][jn] = -v if (sy < 0 and driver in MIRRORED_LIMITS) else v
                poses["calib"][jn] = float(cal.get(driver, 0.0))  # no mirrored joint is bent
                links.append(lk)
                parent, parent_origin = lk.name, origin
    sweep = [
        "L_hip_yaw",
        "L_hip_roll",
        "L_ankle_pitch",
        "L_ankle_roll",
        "L_shoulder_pitch",
        "L_shoulder_roll",
    ]
    sweep += ["L_elbow", "L_hip_pitch", "L_knee"]
    robot = Robot(
        name=params["name"],
        root="base",
        links=links,
        joints=joints,
        params=params,
        poses=poses,
        meta={
            "sweep_joints": sweep,
            "title": params["title"],
            "status": params["status"],
            "foot_radius": 0.0,
            "fall_height": 0.15,  # m, base height (stand ~0.29)
            "walk_test_vx": 0.1,
            "eval_vx": 0.1,  # RL validation and the emulator gate (the gait is tabulated up to gait.vx_max)
            "biped": {
                "legs": {
                    side: [
                        f"{side}_{n}"
                        for n in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")
                    ]
                    for side in SIDES
                },
                "feet": {side: f"{side}_foot" for side in SIDES},
            },
            "height_mm": round(g.zt - g.z_ground, 1),
        },
    )
    robot.fixtures.append(calibration_jig(g, robot))
    return robot


SOLE_CORNERS = ("toe_in", "toe_out", "heel_in", "heel_out")


def calibration_jig(g: HM1Geometry, robot: Robot) -> Fixture:
    """Calibration jig and its error budget (each term: fit clearance + print tolerance over its span)."""
    cp = robot.params["calib"]
    sp = site_positions(robot, robot.poses["calib"])
    sites = {
        "sole": [tuple(float(v) / MM for v in sp[f"L_foot/{c}"]) for c in SOLE_CORNERS],
        "hand": tuple(float(v) / MM for v in sp["L_forearm/hand"]),
        "hand_pitch": cp["shoulder_pitch"] + cp["elbow"],  # forearm frame about y
    }
    j = g.jig_layout(sites)
    mat = robot.params["material"]
    lower = PrintedPart(
        "calib_jig_lower",
        "calib_jig_lower",
        partial(g.calib_jig_lower, sites),
        mat,
        hardware={"m3x16_screw": 4, "m3_hex_nut": 4},
        notes="plate on the bed; tooling, not part of the robot",
    )
    upper = PrintedPart(
        "calib_jig_upper",
        "calib_jig_upper",
        partial(g.calib_jig_upper, sites),
        mat,
        notes="print with the split face (grooves) on the bed; the roof under the pelvis needs supports; tooling",
    )
    pt, lc, sc, r = cp["print_tolerance"], cp["locate_clearance"], cp["sole_clearance"], cp["rib"]
    fit = lc + pt
    (px0, py0), (px1, py1) = cp["pins"]
    pin_span = float(np.hypot(px1 - px0, py1 - py0))
    tongue_span = 2 * (j["Y"] - r / 2)  # left and right tongue, located in x by their ends
    joint_len = j["x1"] - j["x0"] - 16  # tongue length
    tilt_joint = 2 * pt / joint_len  # pitch on the split faces (roll: over the full width, smaller)
    pelvis = (j["neck_x"][0], j["spine_x1"])
    tilt_seat = 2 * pt / min(pelvis[1] - pelvis[0], 2 * j["neck_y"])  # pelvis floor on the pedestal top
    locs = [
        Locator(f"{side}_foot", c, (sc + pt, sc + pt, pt), part="lower")
        for side in SIDES
        for c in SOLE_CORNERS
    ]
    locs += [Locator(f"{side}_forearm", "hand", (sc + pt, sc + pt, pt)) for side in SIDES]  # upper part
    return Fixture(
        name="calib_jig",
        pose="calib",
        parts=[(lower, Pose()), (upper, Pose())],
        locators=locs,
        # the upper part seats the pelvis: pins (round + slot) and the pedestal top
        base_tol_mm=fit,
        base_z_tol_mm=pt,
        base_yaw_tol=2 * fit / pin_span,
        base_tilt_tol=tilt_seat,
        # the lower part (sole pockets) sits on the upper one across the bolted split
        part_errors={
            "lower": PartError(
                tol_mm=fit,
                z_tol_mm=pt,
                tilt=tilt_joint,
                yaw=2 * fit / tongue_span,
                pivot_mm=((j["x0"] + j["x1"]) / 2, 0.0, j["zs"]),
            )
        },
        max_angle_error=float(np.radians(cp["max_angle_error_deg"])),
        title="Calibration jig (2 printed parts, bolted together)",
        usage="Bolt the upper part onto the lower one (4 M3) on a flat table. Torque OFF: put the robot in the "
        "calib pose (sitting: thighs forward, soles level; upper arms back, forearms vertical) and lower it "
        "onto the jig: the two pins enter the pelvis floor, the soles drop into their pockets, the hand blocks "
        "into their cups. Press pelvis, feet and hands down, then run `rhw hw calibrate hm1 --pose calib "
        "--write`.",
    )


def _collisions(g: HM1Geometry, lk: Link, name: str, sy: int, origin_mm) -> None:
    """Primitive collision boxes (base-frame mm boxes of the left side, mirrored, in the link frame)."""

    def add(label, x0, x1, y0, y1, z0, z1, friction=None):
        if sy < 0:
            y0, y1 = -y1, -y0
        o = np.asarray(origin_mm, float)
        ctr = (np.array([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]) - o) * MM
        lk.collisions.append(
            Collision("box", Pose(ctr), ((x1 - x0) * MM, (y1 - y0) * MM, (z1 - z0) * MM), label, friction)
        )

    r = g.hw + g.cw
    (x_p, y_p, z_p), (_, y_k, z_k) = g.servo["hip_pitch"][0], g.servo["knee"][0]
    (_, y_a, z_a) = g.servo["ankle_pitch"][0]
    if name == "thigh":
        add("thigh", x_p - r, x_p + r, y_k - 1, y_p + g.ht + g.t, z_k + 18, z_p - 18)
    elif name == "shank":
        add("shank", x_p - r, x_p + r, y_k - g.ht - g.t, y_a, z_a + 18, z_k - 18)
    elif name == "foot":
        add("foot", *g.sole_x, *g.sole_y, g.z_ground, g.z_sole_top, friction=0.9)
        ctr = np.array([sum(g.sole_x) / 2, sum(g.sole_y) / 2 * sy, g.z_ground])
        lk.sites["foot"] = (ctr - np.asarray(origin_mm, float)) * MM
        (x0, x1), (y0, y1) = g.sole_x, g.sole_y  # sole corners at the pad bottom (calibration jig locators)
        corners = {"toe_in": (x1, y0), "toe_out": (x1, y1), "heel_in": (x0, y0), "heel_out": (x0, y1)}
        for k, (x, y) in corners.items():
            lk.sites[k] = (np.array([x, y * sy, g.z_ground]) - np.asarray(origin_mm, float)) * MM
    elif name == "forearm":
        (x_e, y_e, z_e) = g.servo["elbow"][0]
        fl = g.p["arm"]["forearm_length"]
        add("forearm", x_e - 12, x_e + 12, y_e + g.ht - 18, y_e + g.ht + g.t, z_e - fl - 10, z_e - 20)
        hand = np.array([x_e, sy * (y_e + g.ht - 9), z_e - fl - 10])  # hand-block bottom centre
        lk.sites["hand"] = (hand - np.asarray(origin_mm, float)) * MM


def checks(res) -> list:
    """HM1-specific design rules (called by the pipeline after the generic checks)."""
    from rhw.checks import CheckResult

    g = HM1Geometry(res.robot.params, res.catalog)
    out = _mount_screw_checks(g, CheckResult)
    z_ar = g.servo["ankle_roll"][0][2]
    out.append(
        CheckResult(
            "hm1.ankle_roll_drop",
            "pass" if z_ar <= g.z_ankle_roll_min + 1e-6 else "fail",
            f"ankle-roll axis {g.servo['ankle_pitch'][0][2] - z_ar:.1f} mm below the ankle-pitch axis (need >= "
            f"{g.servo['ankle_pitch'][0][2] - g.z_ankle_roll_min:.1f}: shank-cup corner radius {g.r_shank_corner:.1f} "
            f"+ swing gap + ankle-roll cup, so the cups clear at any ankle-pitch angle)",
        )
    )
    out.append(_support_check(res, CheckResult))
    return out


MIN_MOUNT_SCREWS = 4  # ASSUMPTION: case screws per servo, so a servo cannot rock about one pair of screws
STABILITY_MARGIN_MM = 10.0  # ASSUMPTION: CoM to support-polygon edge in the nominal stand


def _mount_screw_checks(g: HM1Geometry, CheckResult) -> list:
    """Each servo is screwed to the part that carries it: count case holes whose screw passes through solid
    printed material (a 1 mm wall around the clearance hole, >= 90 % filled) of that part."""
    from build123d import Cylinder

    axes = servo_mount_hole_axes(g.act, "bottom")
    if not axes:
        return [
            CheckResult("hm1.servo_mount_screws", "warn", f"{g.act.id}: no case-hole data in the catalog")
        ]
    holders = {
        "hip_yaw": g.trunk(),
        "shoulder_pitch": g.trunk(),
        "hip_roll": g.hip_yaw_bracket(),
        "hip_pitch": g.hip_roll_bracket(),
        "knee": g.thigh(),
        "ankle_pitch": g.shank(),
        "ankle_roll": g.ankle_bracket(),
        "shoulder_roll": g.shoulder_bracket(),
        "elbow": g.upper_arm(),
    }
    out = []
    r_in, t, c = g.screw_d / 2, g.t, g.c
    for servo, part in holders.items():
        pose = g.pose_mm(servo)
        engaged = 0
        for x, y, z in axes:
            ring = place(
                Pos(x, y, z - c - t / 2) * (Cylinder(r_in + 1.0, t) - Cylinder(r_in + 0.01, t)), pose
            )
            hole = place(Pos(x, y, z - c - t / 2) * Cylinder(r_in - 0.05, t * 0.9), pose)
            if (part & ring).volume / ring.volume >= 0.9 and (part & hole).volume < 1e-3:
                engaged += 1
        out.append(
            CheckResult(
                f"hm1.servo_mount_screws.{servo}",
                "pass" if engaged >= MIN_MOUNT_SCREWS else "fail",
                f"{servo}: {engaged} of {len(axes)} case screws pass through solid material "
                f"(need >= {MIN_MOUNT_SCREWS}; hole positions from the catalog, unverified on a real servo)",
                value=engaged,
                limit=MIN_MOUNT_SCREWS,
            )
        )
    return out


def _support_check(res, CheckResult):
    """Static stability in the nominal stand: whole-robot CoM inside the convex hull of the two soles."""
    from rhw.model import forward_kinematics

    robot = res.robot
    frames = forward_kinematics(robot, robot.poses["stand"])
    m_tot, com = 0.0, np.zeros(3)
    for name, mp in res.props.items():
        com += mp.mass * frames[name].apply(np.asarray(mp.com))
        m_tot += mp.mass
    com /= m_tot
    g = HM1Geometry(robot.params, res.catalog)
    pts = []
    for side in SIDES:
        T = frames[f"{side}_foot"]
        o = np.array(g.servo["ankle_roll"][0]) * np.array([1, SIDES[side], 1])
        for x in g.sole_x:
            for y in g.sole_y:
                p = (np.array([x, y * SIDES[side], g.z_ground]) - o) * MM
                pts.append(T.apply(p)[:2])
    pts = np.array(pts)
    # margin of the CoM (x, y) to the support polygon (convex hull of the sole corners)
    from scipy.spatial import ConvexHull

    hull = ConvexHull(pts)
    margin = -max(float(eq[:2] @ com[:2] + eq[2]) for eq in hull.equations) / MM
    return CheckResult(
        "hm1.static_stability",
        "pass" if margin >= STABILITY_MARGIN_MM else "fail",
        f"stand: CoM ({com[0] / MM:.0f}, {com[1] / MM:.0f}) mm is {margin:.0f} mm inside the support polygon "
        f"(need >= {STABILITY_MARGIN_MM:.0f} mm); total mass {m_tot:.2f} kg",
        value=round(margin, 1),
        limit=STABILITY_MARGIN_MM,
    )
