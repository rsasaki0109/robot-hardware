# SPDX-License-Identifier: CERN-OHL-W-2.0
"""F1: a small indoor quadcopter (a 1S "whoop"): one printed frame with four propeller ducts, four 1102 motors with
40 mm propellers, an all-in-one flight controller (4 ESCs, IMU, ELRS receiver) and a 1S battery.

Layout (base frame: origin at the centre of the frame plate's underside, x forward, y left, z up):

    plate    a square hub under the flight controller and two diagonal arms to the four motor mounts (z 0..t)
    ducts    a thin ring around each propeller, from below the plate (the feet: the drone lands on them) to above
             the propeller disc; a second spoke across each duct carries the motor mount
    FC       on four printed posts on the hub (26 mm square pattern), the IMU on it. Turned 45 degrees about z (its
             corners point forward, back and sideways, between the ducts): Betaflight's board alignment
             (align_board_yaw = 45, hardware.yaml) turns it back
    battery  under the hub, slid between two printed rails with lips (no strap); the lowest part: it lands on it
    rotors   FL/FR/RL/RR at (+-w, +-w), w = wheelbase / (2 sqrt 2); FL and RR turn clockwise seen from above,
             FR and RL counter-clockwise (Betaflight's default "props in")

STATUS: UNVERIFIED. Nothing built, nothing flown. A spinning propeller cuts skin and eyes; the ducts reduce, not
remove, that hazard. See SAFETY.md (drones): a person arms and flies it, never a script or an agent.
"""

from __future__ import annotations

from functools import partial

import numpy as np
from build123d import Box, Cylinder, Pos, Rot

from rhw.cadlib import box_visual
from rhw.catalog import Catalog
from rhw.geometry import Pose
from rhw.model import Collision, Link, PrintedPart, PurchasedPart, Robot, Thruster

MM = 1e-3
M14_CLEAR, M14_PILOT = 1.6, 1.1  # mm: M1.4 clearance, M1.4 self-tapping pilot hole
ROTORS = {"FL": (1, 1, -1), "FR": (1, -1, 1), "RL": (-1, 1, 1), "RR": (-1, -1, -1)}  # x sign, y sign, spin


class F1Geometry:
    """Dimensions in mm, base frame."""

    def __init__(self, p: dict, cat: Catalog):
        f = p["frame"]
        self.t = f["plate_thickness"]
        self.w = f["wheelbase"] / (2 * np.sqrt(2))
        self.hub = f["hub"]
        self.arm_w, self.spoke_w = f["arm_width"], f["spoke_width"]
        self.mount_r = f["mount_radius"]
        self.wall = f["duct_wall"]
        self.c = p["clearance"]
        mot = cat[p["motor"]]
        mg = mot.get("geometry")
        self.mot_h, self.bell_r = mg["height"], mg["bell_diameter"] / 2
        self.mount = mg["mount"]
        prop = cat[mot.get("performance.propeller")]
        self.prop_item = prop.id
        pg = prop.get("geometry")
        self.prop_r, self.hub_h = pg["diameter"] / 2, pg["hub_height"]
        self.duct_ri = self.prop_r + f["tip_clearance"]
        self.duct_ro = self.duct_ri + self.wall
        # propeller disc: its hub on the motor's top, the disc centred on the hub
        self.z_prop = self.t + self.mot_h - self.hub_h / 2
        self.duct_top = self.z_prop + self.hub_h / 2 + f["duct_above"]
        fc = cat[p["fc"]]
        self.fc_holes = fc.get("geometry")["mount_holes"]
        self.fc_dims = fc.dims
        self.standoff = f["standoff"]
        bat = cat[p["battery"]]
        self.bat_dims = bat.dims
        self.rail_w = f["rail_wall"]
        self.bat_y = self.bat_dims[1] / 2 + self.c  # battery slot half width
        self.bat_z = -self.bat_dims[2] - self.c  # battery underside
        self.duct_bot = 0.0  # the ducts start at the plate (below it they would cut into the battery)
        self.fc_yaw = 45.0  # deg, the flight controller's turn about z (clear of the ducts)
        gap = 2 * self.w - 2 * self.duct_ro
        if gap < 2.0:
            raise ValueError(f"ducts {gap:.1f} mm apart: raise the wheelbase or shrink the ducts")

    def rotor_xy(self, name: str) -> np.ndarray:
        sx, sy, _ = ROTORS[name]
        return np.array([sx * self.w, sy * self.w])

    def frame(self):
        t = self.t
        shape = Pos(0, 0, t / 2) * Rot(0, 0, self.fc_yaw) * Box(self.hub, self.hub, t)
        arm_len = 2 * (np.hypot(self.w, self.w) + self.duct_ri + self.wall / 2)
        for ang in (45, -45):  # two diagonal arms, each across the whole frame and into both ducts' walls
            shape += Pos(0, 0, t / 2) * Rot(0, 0, ang) * Box(arm_len, self.arm_w, t)
        h = self.duct_top - self.duct_bot
        for name in ROTORS:
            x, y = self.rotor_xy(name)
            ang = -45 if x * y > 0 else 45  # across the duct, square to the arm
            shape += Pos(x, y, t / 2) * Rot(0, 0, ang) * Box(2 * self.duct_ri + self.wall, self.spoke_w, t)
            shape += Pos(x, y, t / 2) * Cylinder(self.mount_r, t)
            ring = Cylinder(self.duct_ro, h) - Cylinder(self.duct_ri, h + 1)
            shape += Pos(x, y, (self.duct_top + self.duct_bot) / 2) * ring
        # flight controller posts
        for x, y in self.fc_posts():
            shape += Pos(x, y, t + self.standoff / 2) * Cylinder(1.6, self.standoff)
        # battery rails under the hub, with lips that hold the battery's lower edge
        rl = self.hub - 4.0
        for sy in (-1, 1):
            y = sy * (self.bat_y + self.rail_w / 2)
            zb = self.bat_z - self.rail_w
            shape += Pos(0, y, zb / 2) * Box(rl, self.rail_w, -zb)
            shape += Pos(0, sy * (self.bat_y - 1.0), zb + self.rail_w / 2) * Box(rl, 2.0, self.rail_w)
        # holes: motor mounts (screws and the shaft's circlip), flight controller pilots
        for name in ROTORS:
            x, y = self.rotor_xy(name)
            shape -= Pos(x, y, t / 2) * Cylinder(1.5, t + 1)
            rc = self.mount["circle_diameter"] / 2
            for k in range(int(self.mount["count"])):
                a = 2 * np.pi * k / self.mount["count"] + np.pi / 4
                shape -= Pos(x + rc * np.cos(a), y + rc * np.sin(a), t / 2) * Cylinder(M14_CLEAR / 2, t + 1)
        for x, y in self.fc_posts():
            shape -= Pos(x, y, t + self.standoff / 2) * Cylinder(M14_PILOT / 2, self.standoff + 2 * t)
        return shape

    def fc_posts(self) -> list[tuple[float, float]]:
        hp, a = self.fc_holes / 2, np.radians(self.fc_yaw)
        c, s = np.cos(a), np.sin(a)
        return [(c * x - s * y, s * x + c * y) for x in (-hp, hp) for y in (-hp, hp)]

    def motor_visual(self):
        """Item frame: mount face at z = 0, the bell and shaft up."""
        return Pos(0, 0, (self.mot_h - 5) / 2) * Cylinder(self.bell_r, self.mot_h - 5) + Pos(
            0, 0, self.mot_h - 2.5
        ) * Cylinder(0.75, 5)

    def prop_visual(self):
        """Item frame: the disc's centre. Blades drawn as a thin disc (the swept volume)."""
        return Cylinder(self.prop_r, 1.0) + Cylinder(2.5, self.hub_h) - Cylinder(0.8, self.hub_h + 1)


def _rot_z(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def build(params: dict, cat: Catalog) -> Robot:
    g = F1Geometry(params, cat)
    base = Link("base")
    base.printed.append(
        PrintedPart(
            "frame",
            "frame",
            g.frame,
            params["material"],
            hardware={"m1_4x3_screw": 12, "m1_4x5_self_tapping": 4},
            notes="print flat, plate down; ducts are two perimeters (0.4 mm nozzle). Motors: 3 x M1.4x3 each "
            "(screw length CHECKED against the motor's thread depth before tightening: a long screw touches "
            "the windings); flight controller: 4 x M1.4x5 into the posts",
        )
    )
    motor, prop = params["motor"], g.prop_item
    thrusters = []
    for name, (_, _, spin) in ROTORS.items():
        x, y = g.rotor_xy(name)
        base.purchased.append(
            PurchasedPart(
                motor, Pose(np.array([x, y, g.t]) * MM), f"motor {name}", g.motor_visual, (0.2, 0.2, 0.22, 1)
            )
        )
        pose = Pose(np.array([x, y, g.z_prop]) * MM)
        base.purchased.append(PurchasedPart(prop, pose, f"prop {name}", g.prop_visual, (0.9, 0.3, 0.1, 0.6)))
        thrusters.append(
            Thruster(name, "base", pose, motor, spin=spin, own=(f"motor {name}", f"prop {name}"))
        )
    fc = cat[params["fc"]]
    fc_z = g.t + g.standoff + fc.dims[2] / 2
    fc_pose = Pose(np.array([0, 0, fc_z]) * MM, _rot_z(g.fc_yaw))
    base.purchased.append(
        PurchasedPart(
            params["fc"], fc_pose, "flight controller", partial(box_visual, fc), (0.1, 0.3, 0.15, 1)
        )
    )
    bat = cat[params["battery"]]
    base.purchased.append(
        PurchasedPart(
            params["battery"],
            Pose(np.array([0, 0, g.bat_z + bat.dims[2] / 2]) * MM),
            "battery",
            partial(box_visual, bat),
            (0.85, 0.75, 0.1, 1),
        )
    )
    # collision / drag geometry: the ducts (feet), the plate, the flight controller and the battery
    h = g.duct_top - g.duct_bot
    for name in ROTORS:
        x, y = g.rotor_xy(name)
        base.collisions.append(
            Collision(
                "cylinder",
                Pose(np.array([x, y, (g.duct_top + g.duct_bot) / 2]) * MM),
                (g.duct_ro * MM, h * MM),
                f"duct_{name}",
                friction=0.6,
            )
        )
    base.collisions.append(
        Collision("box", Pose(fc_pose.xyz.copy(), fc_pose.R.copy()), tuple(d * MM for d in fc.dims), "fc")
    )
    base.collisions.append(
        Collision(
            "box",
            Pose(np.array([0, 0, g.bat_z + bat.dims[2] / 2]) * MM),
            tuple(d * MM for d in bat.dims),
            "battery",
        )
    )
    base.sites["imu"] = np.array([0, 0, fc_z]) * MM

    ft = params["fly_test"]
    span = 2 * (g.w + g.duct_ro)
    return Robot(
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
            # resting on the battery
            "base_pos": [0.0, 0.0, float(-g.bat_z * MM + 0.001 + ft["start_z"])],
            "aerial": {"air_density": 1.2, "viscosity": 1.8e-5},
            "fly": {**params["flight"], **ft},
            "body_size_mm": [
                round(span, 1),
                round(span, 1),
                round(max(g.duct_top, g.t + g.standoff + fc.dims[2]) - g.bat_z, 1),
            ],
        },
    )


def checks(res) -> list:
    return []
