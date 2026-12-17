# SPDX-License-Identifier: CERN-OHL-W-2.0
"""U1: a small underwater ROV. One sealed 4-inch acrylic hull, a printed open frame and four thrusters.

Layout (base frame: origin on the hull axis at the middle of the tube, x forward (dome), y left, z up):

    hull     4" acrylic tube along x, O-ring flanges at both ends, a polycarbonate dome at the front (camera
             window, no camera yet) and an aluminium end cap at the rear carrying the cable penetrators and
             the vent. Inside: the battery low in the rear half, a printed tray in the front half with the
             computer, IMU, 5 V buck, PWM board and the four ESCs.
    frame    two yz cradle rings around the hull, two side plates (xz) with the thruster mount pads, a skid
             plate under it all carrying the ballast weights
    H_L/H_R  horizontal thrusters (axis x) on the side plates, at the height of the centre of gravity:
             surge, and yaw by differential thrust
    V_L/V_R  vertical thrusters (axis z) on the side plates above the horizontals' flow: heave, and roll by
             differential thrust

Pitch and sway are not actuated; the vehicle keeps itself level hydrostatically (buoyancy above the weight,
checked by ``hydro.stability``) and is trimmed to float slightly (``hydro.trim``).

STATUS: UNVERIFIED. Nothing built, nothing put in water. Watertightness (O-rings, penetrators, the vent
plug) cannot be checked in simulation; follow the enclosure maker's assembly and vacuum-test guides.
"""

from __future__ import annotations

from functools import partial

import numpy as np
from build123d import Axis, Box, Cylinder, Pos, Sphere

from rhw.cadlib import box_visual
from rhw.catalog import Catalog
from rhw.geometry import Pose, frame_from_xz
from rhw.model import Collision, Link, PrintedPart, PurchasedPart, Robot, Thruster

MM = 1e-3
EX, EY, EZ = np.eye(3)
ROT_Z180 = np.diag([-1.0, -1.0, 1.0])
M3_CLEAR, M6_CLEAR, INSERT = 3.4, 6.6, 4.0  # hole diameters (mm): M3 / M6 clearance, M3 heat-set insert


class U1Geometry:
    """Dimensions in mm, base frame."""

    def __init__(self, p: dict, cat: Catalog):
        self.p = p
        h = p["hull"]
        tube, fl, dome, cap = cat[h["tube"]], cat[h["flange"]], cat[h["front"]], cat[h["rear"]]
        tg = tube.get("geometry")
        self.L, self.ro, self.ri = tg["length"], tg["outer_diameter"] / 2, tg["inner_diameter"] / 2
        fg = fl.get("geometry")
        self.fl_od = fg["outer_diameter"]
        self.piston = fg["piston_length"]
        self.fl_out = fg["length"] - fg["piston_length"]  # flange beyond the tube end
        dg = dome.get("geometry")
        self.dome_ri, self.dome_ro = dg["inner_radius"], dg["inner_radius"] + dg["wall"]
        self.cap_t = cap.get("geometry")["thickness"]
        self.x_front = self.L / 2 + self.fl_out  # dome seat (front flange face)
        self.x_rear = -self.L / 2 - self.fl_out  # end cap inner face
        self.c = p["clearance"]
        f = p["frame"]
        self.cradle_x, self.cradle_t = f["cradle_x"], f["cradle_thickness"]
        self.sy, self.st = f["side_y"], f["side_thickness"]
        self.x0, self.x1 = f["x"]
        self.z0, self.z1 = f["z"]
        self.skid_t = f["skid_thickness"]
        tl = p.get("tail") or {}
        self.tail_len = float(tl.get("length", 0.0))  # 0: no tail
        self.tail_w = float(tl.get("width", 0.0))
        self.tail_t = float(tl.get("thickness", 4.0))
        self.tail_overlap = float(tl.get("overlap", 30.0))
        self.wm = f["window_margin"]
        self.pad, self.pad_size = f["pad"], f["pad_size"]
        t = p["thrusters"]
        self.rduct = t["duct_radius"]
        self.y_thr = self.sy + self.st + self.pad + self.rduct  # thruster axis distance from the centre plane
        self.h_xz = (t["horizontal"]["x"], t["horizontal"]["z"])
        self.v_xz = (t["vertical"]["x"], t["vertical"]["z"])
        thr = cat[p["thruster"]].get("geometry")
        self.thr_len, self.thr_d, self.prop_d = thr["length"], thr["diameter"], thr["propeller_diameter"]
        self.mount = thr["mount"]
        if self.thr_d / 2 > self.rduct + 1e-9:
            raise ValueError("thruster duct radius below the catalog's overall diameter")
        i = p["inside"]
        self.battery_x = i["battery_x"]
        self.tray_x = i["tray_x"]
        self.tray_z = -13.0  # tray underside (top at -10): clear of the battery axis height
        self.tray_t = 3.0
        self.tray_w = 2 * (np.sqrt(self.ri**2 - (self.tray_z) ** 2) - 3.0)

    # ---- hull (displacement and visuals)
    def hull_volume(self) -> tuple[float, np.ndarray]:
        """Outer volume (m^3) and centroid (m) of the sealed hull: tube with flanges and end cap (one cylinder
        of the tube's OD; ASSUMPTION: flanges and cap have the tube's OD) plus the dome's outer hemisphere."""
        r = self.ro
        xa, xb = self.x_rear - self.cap_t, self.x_front
        v_cyl = np.pi * r * r * (xb - xa)
        v_dome = 2 / 3 * np.pi * self.dome_ro**3
        c = (v_cyl * (xa + xb) / 2 + v_dome * (self.x_front + 3 / 8 * self.dome_ro)) / (v_cyl + v_dome)
        return (v_cyl + v_dome) * 1e-9, np.array([c, 0.0, 0.0]) * MM

    def tube_visual(self):
        return (Cylinder(self.ro, self.L) - Cylinder(self.ri, self.L)).rotate(Axis.Y, 90)

    def flange_visual(self):
        """Item frame: tube end at x = 0, the flange beyond it towards +x, the piston inside towards -x."""
        out = Pos(self.fl_out / 2, 0, 0) * Cylinder(self.fl_od / 2, self.fl_out).rotate(Axis.Y, 90)
        bore = Cylinder(self.dome_ri, self.fl_out + self.piston + 2).rotate(Axis.Y, 90)
        pist = Pos(-self.piston / 2, 0, 0) * Cylinder(self.ri - 0.2, self.piston).rotate(Axis.Y, 90)
        return (out + pist) - Pos((self.fl_out - self.piston) / 2, 0, 0) * bore

    def dome_visual(self):
        shell = Sphere(self.dome_ro) - Sphere(self.dome_ri)
        return shell & Pos(self.dome_ro / 2, 0, 0) * Box(self.dome_ro, 2 * self.dome_ro, 2 * self.dome_ro)

    def cap_visual(self):
        """Item frame: inner face at x = 0, the cap towards +x (placed turned about z)."""
        return Pos(self.cap_t / 2, 0, 0) * Cylinder(self.fl_od / 2, self.cap_t).rotate(Axis.Y, 90)

    @staticmethod
    def bulkhead_visual(length: float, radius: float):
        """Penetrator / vent / blank on the end cap: item frame on the cap's outer face, outwards along +x."""
        return Pos(length / 2, 0, 0) * Cylinder(radius, length).rotate(Axis.Y, 90)

    def battery_visual(self, it):
        d, length = it.dims[1], it.dims[0]
        return Cylinder(d / 2, length).rotate(Axis.Y, 90)

    def battery_pose(self, it) -> Pose:
        z = -(self.ri - it.dims[1] / 2 - 1.0)  # resting on the tube bottom, 1 mm pad
        return Pose(np.array([self.battery_x, 0, z]) * MM)

    # ---- thrusters
    def thruster_visual(self):
        """Item frame: thrust axis z (a positive command pushes the vehicle along +z), duct centred at the origin.
        Mount pad on the +x side (the face that meets the frame)."""
        duct = Cylinder(self.thr_d / 2, 0.45 * self.thr_len) - Cylinder(self.prop_d / 2 + 1.5, self.thr_len)
        hub = Cylinder(17.0, self.thr_len)
        struts = Box(self.thr_d - 4, 4, 8) + Box(4, self.thr_d - 4, 8)
        return duct + hub + struts

    def thruster_frames(self) -> dict[str, Pose]:
        """Thruster poses (mm positions): item +x (mount face) towards the side plate."""
        (hx, hz), (vx, vz) = self.h_xz, self.v_xz
        y = self.y_thr
        return {
            "H_L": Pose(np.array([hx, y, hz]), frame_from_xz(-EY, EX)),
            "H_R": Pose(np.array([hx, -y, hz]), frame_from_xz(EY, EX)),
            "V_L": Pose(np.array([vx, y, vz]), frame_from_xz(-EY, EZ)),
            "V_R": Pose(np.array([vx, -y, vz]), frame_from_xz(EY, EZ)),
        }

    def flow_column(self, length_factor: float = 1.0):
        """Item frame: the propeller's swept cylinder extended one thruster length beyond each end."""
        return Cylinder(self.prop_d / 2, self.thr_len * (1 + 2 * length_factor))

    # ---- printed frame
    def cradle(self, x: float):
        """yz ring around the hull at ``x``; screwed to both side plates (inserts in its edges) and the skid."""
        w, t = 2 * self.sy, self.cradle_t
        zt = self.ro + 14.0
        zb = self.z0 + self.skid_t
        body = Pos(x, 0, (zt + zb) / 2) * Box(t, w, zt - zb)
        body -= Pos(x, 0, 0) * Cylinder(self.ro + self.c, t + 2).rotate(Axis.Y, 90)
        # lightening window under the hull
        wz0, wz1 = zb + 8.0, -self.ro - 8.0
        if wz1 - wz0 > 6:
            body -= Pos(x, 0, (wz0 + wz1) / 2) * Box(t + 2, w - 40.0, wz1 - wz0)
        for z in (zb + 10.0, 0.0, zt - 7.0):  # inserts in the side edges
            for sy in (1, -1):
                body -= Pos(x, sy * (self.sy - 4.0), z) * Cylinder(INSERT / 2, 8.0).rotate(Axis.X, 90)
        for y in (-self.sy + 12.0, self.sy - 12.0):  # inserts in the bottom edge (skid screws)
            body -= Pos(x, y, zb + 4.0) * Cylinder(INSERT / 2, 8.0)
        return body

    def _pad_holes(self, xz: tuple[float, float], axis_vertical: bool):
        """M3 pattern and centre M6 through a pad and its plate (holes along y)."""
        x, z = xz
        s = self.mount["spacing"] / 2
        cut = None
        pts = [(x + a * s, z + b * s) for a in (-1, 1) for b in (-1, 1)]
        for px, pz in pts:
            h = Pos(px, 0, pz) * Cylinder(M3_CLEAR / 2, 200).rotate(Axis.X, 90)
            cut = h if cut is None else cut + h
        return cut + Pos(x, 0, z) * Cylinder(M6_CLEAR / 2, 200).rotate(Axis.X, 90)

    def side_plate(self, sy: int):
        """xz plate on side ``sy`` (+1 left): windows, thruster mount pads outside, holes for the cradles and
        the skid screws."""
        x0, x1, z0, z1 = self.x0, self.x1, self.z0 + self.skid_t, self.z1
        yc = sy * (self.sy + self.st / 2)
        plate = Pos((x0 + x1) / 2, yc, (z0 + z1) / 2) * Box(x1 - x0, self.st, z1 - z0)
        ps = self.pad_size
        keep = []  # (x, z, half-size) regions that stay solid: pads and cradle seats
        for xz in (self.h_xz, self.v_xz):
            pad = Pos(xz[0], sy * (self.sy + self.st + self.pad / 2), xz[1]) * Box(ps, self.pad, ps)
            plate += pad
            keep.append((xz[0], xz[1], ps / 2 + 6))
        m = self.wm
        wins = self._windows()
        for wx0, wx1, wz0, wz1 in wins:
            plate -= Pos((wx0 + wx1) / 2, yc, (wz0 + wz1) / 2) * Box(wx1 - wx0, self.st + 2, wz1 - wz0)
        plate -= Pos(0, yc, 0) * self._pad_holes(self.h_xz, False)
        plate -= Pos(0, yc, 0) * self._pad_holes(self.v_xz, True)
        zt = self.ro + 14.0
        for cx in self.cradle_x:  # cradle screws
            for z in (z0 + 10.0, 0.0, zt - 7.0):
                plate -= Pos(cx, yc, z) * Cylinder(M3_CLEAR / 2, self.st + 2).rotate(Axis.X, 90)
        for x in (
            x0 + m / 2 + 4,
            (x0 + x1) / 2,
            x1 - m / 2 - 4,
        ):  # skid screws into inserts in the bottom edge
            plate -= Pos(x, yc, z0 + 4.0) * Cylinder(INSERT / 2, 8.0)
        return plate

    def _windows(self) -> list[tuple[float, float, float, float]]:
        """Side plate windows (x0, x1, z0, z1), clear of the pads, the cradle seats and the borders."""
        m = self.wm
        x0, x1, z0, z1 = self.x0 + m, self.x1 - m, self.z0 + self.skid_t + m, self.z1 - m
        hx, hz = self.h_xz
        vx, vz = self.v_xz
        half = self.pad_size / 2 + m
        cr = sorted(self.cradle_x)
        wins = []
        # between the rear cradle and the front cradle, right of the horizontal pad and under the vertical one
        a, b = max(hx + half, cr[0] + self.cradle_t / 2 + m), min(x1, cr[1] - self.cradle_t / 2 - m)
        if b - a > 10:
            wins.append((a, b, z0, min(z1, vz - half)))
        # above and below the horizontal pad, between the rear cradle and the window above
        a, b = max(x0, cr[0] + self.cradle_t / 2 + m), hx + half - m
        if b - a > 10:
            if z1 - (hz + half) > 10:
                wins.append((a, b, hz + half, z1))
            if (hz - half) - z0 > 10:
                wins.append((a, b, z0, hz - half))
        return wins

    def skid(self):
        """Bottom plate under both side plates; carries the ballast weights (their fixing is not designed)."""
        w = 2 * (self.sy + self.st)
        x0, x1, z0 = self.x0, self.x1, self.z0
        plate = Pos((x0 + x1) / 2, 0, z0 + self.skid_t / 2) * Box(x1 - x0, w, self.skid_t)
        m = self.wm
        for sy in (1, -1):  # screws up into the side plates' bottom edges
            for x in (x0 + m / 2 + 4, (x0 + x1) / 2, x1 - m / 2 - 4):
                plate -= Pos(x, sy * (self.sy + self.st / 2), z0) * Cylinder(M3_CLEAR / 2, 3 * self.skid_t)
        for cx in self.cradle_x:  # screws up into the cradles
            for y in (-self.sy + 12.0, self.sy - 12.0):
                plate -= Pos(cx, y, z0) * Cylinder(M3_CLEAR / 2, 3 * self.skid_t)
        # lightening holes between the ballast weights
        for x in (x0 + 28, x1 - 28):
            plate -= Pos(float(x), 0, z0) * Cylinder(10.0, 3 * self.skid_t)
        if self.tail_len > 0:
            for x, y in self.tail_screws():
                plate -= Pos(x, y, z0) * Cylinder(M3_CLEAR / 2, 3 * self.skid_t)
        return plate

    def tail_box(self) -> tuple[float, float, float, float]:
        """(x0, x1, z0, z1) of the tail plate: under the skid's rear end, reaching ``tail.length`` behind it."""
        return self.x0 - self.tail_len, self.x0 + self.tail_overlap, self.z0 - self.tail_t, self.z0

    def tail_screws(self) -> list[tuple[float, float]]:
        """Through the tail and the skid's rear end (nuts on top), clear of the skid's other holes and the
        ballast slots."""
        x = self.x0 + self.tail_overlap / 2
        return [(x, -40.0), (x, 40.0)]

    def tail(self):
        """Horizontal tail plate (a pitch stabiliser for forward swimming): a flat plate behind the frame, under
        the skid's rear end, screwed up through it."""
        x0, x1, z0, z1 = self.tail_box()
        plate = Pos((x0 + x1) / 2, 0, (z0 + z1) / 2) * Box(x1 - x0, self.tail_w, z1 - z0)
        for x, y in self.tail_screws():
            plate -= Pos(x, y, z0) * Cylinder(M3_CLEAR / 2, 3 * self.tail_t)
        # rounded trailing corners
        r = 20.0
        for sy in (1, -1):
            cx, cy = x0 + r, sy * (self.tail_w / 2 - r)
            corner = Pos(x0 + r / 2, sy * (self.tail_w / 2 - r / 2), (z0 + z1) / 2) * Box(r, r, 2 * (z1 - z0))
            plate -= corner - Pos(cx, cy, (z0 + z1) / 2) * Cylinder(r, 2 * (z1 - z0))
        return plate

    def tray(self):
        """Electronics tray in the front half of the hull (top face at z = tray_z + t)."""
        x0, x1 = self.tray_x
        t = Pos((x0 + x1) / 2, 0, self.tray_z + self.tray_t / 2) * Box(x1 - x0, self.tray_w, self.tray_t)
        for x in (x0 + 8, x1 - 8):  # standoff / strap holes
            for y in (-self.tray_w / 2 + 6, self.tray_w / 2 - 6):
                t -= Pos(x, y, self.tray_z) * Cylinder(M3_CLEAR / 2, 3 * self.tray_t)
        return t


def build(params: dict, cat: Catalog) -> Robot:
    g = U1Geometry(params, cat)
    mat = params["material"]
    h = params["hull"]
    base = Link("base")
    hw_cradle = {"m3_heat_set_insert": 8, "m3x12_screw": 8}
    for tag, x in zip(("F", "R"), sorted(g.cradle_x, reverse=True), strict=True):
        base.printed.append(
            PrintedPart(
                "cradle",  # the same print at both positions
                f"cradle_{tag}",
                partial(g.cradle, x),
                mat,
                hardware=hw_cradle,
                notes="print flat; slide over the tube before the flanges go on",
            )
        )
    for side, sy in (("L", 1), ("R", -1)):
        base.printed.append(
            PrintedPart(
                "side_plate",
                f"side_plate_{side}",
                partial(g.side_plate, sy),
                mat,
                hardware={"m3_heat_set_insert": 3, "m3x16_screw": 8},
                notes="print flat, pads up; each thruster: 4 x M3x16 stainless (A4) from the inside, 6 mm into the duct",
            )
        )
    base.printed.append(
        PrintedPart("skid", "skid", g.skid, mat, hardware={"m3x12_screw": 10}, notes="print flat")
    )
    if g.tail_len > 0:
        base.printed.append(
            PrintedPart(
                "tail",
                "tail",
                g.tail,
                mat,
                hardware={"m3x12_screw": 2, "m3_hex_nut": 2},
                notes="print flat; 2 x M3x12 stainless up through the tail and the skid, nuts on top",
            )
        )
    base.printed.append(
        PrintedPart(
            "electronics_tray",
            "electronics_tray",
            g.tray,
            mat,
            hardware={"m2_5_standoff_10": 4, "m2_5x6_screw": 8},
            notes="slides into the hull; its retention to the front flange is not designed (README)",
        )
    )

    # ---- hull
    acrylic = (0.75, 0.88, 1.0, 0.25)
    alu = (0.6, 0.62, 0.66, 1.0)
    base.purchased.append(PurchasedPart(h["tube"], Pose(), "hull tube", g.tube_visual, acrylic))
    base.purchased.append(
        PurchasedPart(h["flange"], Pose(np.array([g.L / 2, 0, 0]) * MM), "front flange", g.flange_visual, alu)
    )
    base.purchased.append(
        PurchasedPart(
            h["flange"], Pose(np.array([-g.L / 2, 0, 0]) * MM, ROT_Z180), "rear flange", g.flange_visual, alu
        )
    )
    base.purchased.append(
        PurchasedPart(h["front"], Pose(np.array([g.x_front, 0, 0]) * MM), "dome", g.dome_visual, acrylic)
    )
    base.purchased.append(
        PurchasedPart(
            h["rear"], Pose(np.array([g.x_rear, 0, 0]) * MM, ROT_Z180), "end cap", g.cap_visual, alu
        )
    )
    # bulkheads on the cap (10 holes on a circle): thruster penetrators, the vent, the depth sensor, blanks
    n_pen, n_vent = int(h["penetrators"]), int(h["vent"])
    n_holes = cat[h["rear"]].get("geometry")["holes_m10"]
    x_out = g.x_rear - g.cap_t
    for k in range(n_holes):
        a = 2 * np.pi * k / n_holes
        pos = np.array([x_out, 34.0 * np.cos(a), 34.0 * np.sin(a)]) * MM
        if k < n_pen:
            item, label, vis = (
                "wetlink_penetrator_m10",
                f"penetrator {k + 1}",
                partial(g.bulkhead_visual, 22, 6),
            )
        elif k < n_pen + n_vent:
            item, label, vis = "enclosure_vent_m10", "vent", partial(g.bulkhead_visual, 14, 7)
        elif k == n_pen + n_vent:
            item, label, vis = "bar02_depth_sensor", "depth sensor", partial(g.bulkhead_visual, 18, 8)
        else:
            item, label, vis = "wetlink_blank_m10", f"blank {k + 1}", partial(g.bulkhead_visual, 8, 6.5)
        base.purchased.append(PurchasedPart(item, Pose(pos, ROT_Z180), label, vis, alu))

    # ---- inside the hull
    bat = cat["battery_li_4s_18ah"]
    base.purchased.append(
        PurchasedPart(
            "battery_li_4s_18ah",
            g.battery_pose(bat),
            "battery",
            partial(g.battery_visual, bat),
            (0.15, 0.3, 0.75, 1),
        )
    )
    ztop = g.tray_z + g.tray_t
    pi = cat["raspberry_pi_5_4gb"]
    x_pi = g.tray_x[0] + 6 + pi.dims[0] / 2
    imu_pos = np.array([g.tray_x[0] + 104, 22.0, ztop + cat["imu_bno085"].dims[2] / 2])
    buck = cat["buck_5v_5a"]
    pca = cat["pca9685_pwm"]
    on_tray = [
        ("raspberry_pi_5_4gb", (x_pi, 0, ztop + 10 + pi.dims[2] / 2), "computer", (0.1, 0.45, 0.2, 1)),
        ("imu_bno085", tuple(imu_pos), "IMU", (0.1, 0.2, 0.6, 1)),
        (
            "buck_5v_5a",
            (g.tray_x[0] + 92 + buck.dims[0] / 2, -18.0, ztop + buck.dims[2] / 2),
            "5V regulator",
            (0.6, 0.1, 0.1, 1),
        ),
        ("pca9685_pwm", (x_pi, 0, g.tray_z - pca.dims[2] / 2), "PWM board", (0.1, 0.3, 0.7, 1)),
    ]
    for item, xyz, label, rgba in on_tray:
        it = cat[item]
        base.purchased.append(
            PurchasedPart(item, Pose(np.array(xyz) * MM), label, partial(box_visual, it), rgba)
        )
    base.purchased.append(
        PurchasedPart(
            "raspberry_pi_active_cooler", Pose(np.array([x_pi, 0, ztop + 10 + pi.dims[2] + 4]) * MM), "cooler"
        )
    )
    for k, name in enumerate(("H_L", "H_R", "V_L", "V_R")):  # ESCs under the tray's front end
        y = (-1) ** k * 22.0
        x = g.tray_x[1] - 20 - 30 * (k // 2)
        base.purchased.append(
            PurchasedPart("besc30_r3", Pose(np.array([x, y, g.tray_z - 12]) * MM), f"ESC {name}")
        )
    for item, y in (("blade_fuse_40a", 22.0), ("loop_key_xt90", -22.0)):  # tray's battery end
        base.purchased.append(
            PurchasedPart(item, Pose(np.array([g.tray_x[1] - 10, y, ztop + 8]) * MM), item.split("_")[0])
        )

    # ---- thrusters and ballast (outside the hull)
    thr_item = params["thruster"]
    frames = g.thruster_frames()
    thrusters = []
    for name, f in frames.items():
        pose = Pose(f.xyz * MM, f.R)
        base.purchased.append(PurchasedPart(thr_item, pose, name, g.thruster_visual, (0.12, 0.12, 0.14, 1)))
        thrusters.append(Thruster(name, "base", pose, thr_item))
    bal = params["ballast"]
    bit = cat[bal["item"]]
    for k, (x, y) in enumerate(bal["xy"]):
        z = g.z0 + g.skid_t + bit.dims[2] / 2
        base.purchased.append(
            PurchasedPart(
                bal["item"],
                Pose(np.array([x, y, z]) * MM),
                f"ballast {k + 1}",
                partial(box_visual, bit),
                (0.55, 0.55, 0.58, 1),
            )
        )
    fl = params["float"]
    fit = cat[fl["item"]]
    for k in range(int(fl["count"])):  # on top of the hull, between the cradles
        z = g.ro + g.c + fit.dims[2] / 2
        base.purchased.append(
            PurchasedPart(
                fl["item"],
                Pose(np.array([fl["x"][k], 0, z]) * MM, frame_from_xz(EY, EZ)),  # long side across
                f"float {k + 1}",
                partial(box_visual, fit),
                (0.95, 0.85, 0.2, 1),
            )
        )

    # ---- collision / drag geometry (MuJoCo: ellipsoid fluid model on each geom)
    xa, xb = g.x_rear - g.cap_t, g.x_front
    along_x = frame_from_xz(EY, EX)  # cylinder axis (local z) along x
    base.collisions += [
        Collision(
            "cylinder",
            Pose(np.array([(xa + xb) / 2, 0, 0]) * MM, along_x),
            (g.ro * MM, (xb - xa) * MM),
            "hull",
        ),
        Collision("sphere", Pose(np.array([g.x_front, 0, 0]) * MM), (g.dome_ro * MM,), "dome"),
        Collision(
            "box",
            Pose(np.array([(g.x0 + g.x1) / 2, 0, g.z0 + g.skid_t / 2]) * MM),
            ((g.x1 - g.x0) * MM, 2 * (g.sy + g.st) * MM, g.skid_t * MM),
            "skid",
        ),
    ]
    if g.tail_len > 0:  # the part behind the skid (the overlap is under the skid's own geom)
        tx0, _, tz0, tz1 = g.tail_box()
        base.collisions.append(
            Collision(
                "box",
                Pose(np.array([(tx0 + g.x0) / 2, 0, (tz0 + tz1) / 2]) * MM),
                ((g.x0 - tx0) * MM, g.tail_w * MM, (tz1 - tz0) * MM),
                "tail",
            )
        )
    for side, sy in (("L", 1), ("R", -1)):
        base.collisions.append(
            Collision(
                "box",
                Pose(
                    np.array([(g.x0 + g.x1) / 2, sy * (g.sy + g.st / 2), (g.z0 + g.skid_t + g.z1) / 2]) * MM
                ),
                ((g.x1 - g.x0) * MM, g.st * MM, (g.z1 - g.z0 - g.skid_t) * MM),
                f"side_{side}",
            )
        )
    for name, f in frames.items():
        base.collisions.append(
            Collision(
                "cylinder", Pose(f.xyz * MM, f.R), (g.thr_d / 2 * MM, 0.45 * g.thr_len * MM), f"duct_{name}"
            )
        )
    for pp in base.purchased:  # floats and ballast outside the hull: their own drag
        if pp.item in (fl["item"], bal["item"]):
            it = cat[pp.item]
            size = tuple(float(v) * MM for v in np.abs(pp.pose.R @ np.asarray(it.dims, float)))
            base.collisions.append(
                Collision("box", Pose(pp.pose.xyz.copy()), size, pp.label.replace(" ", "_"))
            )
    base.sites["imu"] = imu_pos * MM

    vol, centre = g.hull_volume()
    w = params["water"]
    robot = Robot(
        name=params["name"],
        root="base",
        links=[base],
        joints=[],
        params=params,
        poses={"rest": {}},
        thrusters=thrusters,
        meta={
            "status": params.get("status", "UNVERIFIED"),
            "title": params.get("title"),
            "base_pos": [0.0, 0.0, float(w["start_z"])],
            "underwater": {
                "surface_z": float(w["surface_z"]),
                "water_density": float(w["density"]),
                "viscosity": 0.0009,
                "hull": {"volume_m3": vol, "center": centre.tolist(), "height": g.ro * 2 * MM},
            },
            "swim": {
                "horizontal": ["H_L", "H_R"],
                "vertical": ["V_L", "V_R"],
                "surge_max": float(params["swim"]["surge_max"]),
                "surge_max_back": float(params["swim"].get("surge_max_back", params["swim"]["surge_max"])),
                **params["swim_test"],
            },
            "body_size_mm": [
                round(xb + g.dome_ro - min(xa, g.x0 - g.tail_len), 1),
                round(2 * (g.y_thr + g.thr_d / 2), 1),
                round(max(g.z1, g.v_xz[1] + g.thr_len / 2) - g.z0, 1),
            ],
        },
    )
    return robot


def checks(res) -> list:
    return []
