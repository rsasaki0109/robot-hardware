# SPDX-License-Identifier: CERN-OHL-W-2.0
"""D1: a dragon. Q1's quadruped body and legs, with a 3-DoF neck and a 3-DoF tail made of S1's servo modules.

Layout (base frame: x forward, y left, z up):

    base        Q1 chassis, lid, roll servos and electronics, plus two printed mounts screwed to the lid:
                the neck mount at the front (houses neck1, chain pointing +x) and the tail mount at the rear
                (houses tail1, chain pointing -x). Each mount is S1's housing + crossbar on a flange plate.
    legs        Q1's four 3-DoF legs, unchanged (same parameters, same geometry code: robots/q1/robot.py)
    neck1..3    pitch, yaw, pitch. neck1 and neck2's links are S1 modules; the last carries the printed head
    tail1..3    yaw, pitch, yaw. The last link carries a printed spike

The neck and tail add mass far from the hips, so the legs, the stand torque and the walk are checked again on
this robot (the Q1 rules run under ``d1.legs.*``). The neck and tail hold their stand pose while walking.

STATUS: UNVERIFIED. Not printed or assembled. Mount flanges are screwed through the 3 mm lid with M3 nuts (no
inserts: the lid is too thin); the servo cables of the neck and tail run through Q1's lid cable holes.
"""

from __future__ import annotations

from functools import partial

import numpy as np
from build123d import Axis, Box, Cone, Cylinder, Pos

from rhw.cadlib import place, servo_visual
from rhw.catalog import Catalog
from rhw.geometry import Pose, frame_from_xz
from rhw.model import Collision, Joint, Link, PrintedPart, PurchasedPart, Robot
from rhw.robots import robot_module

MM = 1e-3
EX, EY, EZ = np.eye(3)
q1 = robot_module("q1")
s1 = robot_module("s1")
ROLL90 = s1.ROLL90
RZ180 = frame_from_xz(-EX, EZ)  # the neck points forward: the module chains extend along their own -x
CHAINS = ("neck", "tail")


class D1Geometry:
    """Dimensions in mm. Each chain has a frame (``R``, ``origin``) in the base frame in which it is an S1 snake:
    the mount is S1's head housing (servo 1 at x = -P), module k carries joint k at its origin."""

    def __init__(self, p: dict, cat: Catalog):
        self.p = p
        self.q = q1.Q1Geometry(p, cat)
        self.s = s1.S1Geometry(p, cat)
        self.act = self.s.act
        m = p["mount"]
        self.flange, self.flange_w = m["flange"], m["flange_width"]
        self.lid_top = self.q.body_h / 2 + self.q.lid
        self.chain = {}
        for name in CHAINS:
            rolled = (
                name == "neck"
            )  # the neck starts with a pitch joint (housing rolled), the tail with a yaw
            R = RZ180 if name == "neck" else np.eye(3)
            sign = 1 if name == "neck" else -1
            x_joint = sign * (self.q.hx - p[name]["inset"])
            x0 = x_joint - sign * self.s.P  # chain origin (x of the mount's "head" frame)
            zmin = self.mount_core(rolled).bounding_box().min.Z
            z0 = self.lid_top + self.flange - zmin
            self.chain[name] = {
                "R": R,
                "origin": np.array([x0, 0.0, z0]),
                "rolled": rolled,
                "n": p[name]["joints"],
            }

    def chain_pose(self, name: str, local: Pose | None = None) -> Pose:
        """Pose (metres) in the base frame of a pose given in the chain frame (metres)."""
        c = self.chain[name]
        base = Pose(c["origin"] * MM, c["R"])
        return base if local is None else Pose(base.xyz + c["R"] @ local.xyz, c["R"] @ local.R)

    # ---- printed geometry (mm)
    def mount_core(self, rolled: bool):
        part = self.s.crossbar() + self.s.housing()
        return part.rotate(Axis.X, 90) if rolled else part

    def flange_x(self):
        """Flange extent along the chain (mm, chain frame): from near the chain origin to the first joint. Beyond
        the joint the next module's yoke arms swing down past the housing; inside it only their round ends turn
        (radius yoke_width / 2, above the flange)."""
        return -self.s.P + 2.0, -6.0

    def mount(self, name: str):
        """The mount in the base frame: housing + crossbar on a flange plate that sits on the lid."""
        c = self.chain[name]
        core = self.mount_core(c["rolled"])
        x0, x1 = self.flange_x()
        zmin = core.bounding_box().min.Z
        zf = zmin - self.flange / 2
        flange = Pos((x0 + x1) / 2, 0, zf) * Box(x1 - x0, self.flange_w, self.flange)
        for x, y in self.flange_holes_local():
            flange -= Pos(x, y, zf) * Cylinder(1.7, self.flange + 1)
        part = place(core + flange, self.chain_pose(name))
        # the lid's cable holes stay open through the flange (the chain's servo cables go down there)
        z = self.lid_top + self.flange / 2
        for x in self.q.cable_holes_x():
            part -= Pos(x, 0, z) * Box(12, 24, self.flange + 1)
        return part

    def flange_holes_local(self):
        """M3 screws through the lid, nuts on the flange beside the housing (outside the yokes' swing)."""
        hy = self.flange_w / 2 - 5.0
        return [(x, y) for x in (-self.s.P + 16.0, -30.0) for y in (hy, -hy)]

    def flange_holes_base(self):
        out = []
        for name in CHAINS:
            for x, y in self.flange_holes_local():
                p = self.chain_pose(name, Pose(np.array([x, y, 0.0]) * MM)).xyz / MM
                out.append((float(p[0]), float(p[1])))
        return out

    def lid_plate(self):
        plate = self.q.lid_plate()
        z0 = self.q.body_h / 2
        for x, y in self.flange_holes_base():
            plate -= Pos(x, y, z0 + self.q.lid / 2) * Cylinder(1.7, self.q.lid + 1)
        return plate

    def head(self, rolled: bool):
        """Last neck link: yoke + crossbar, then a hollow head shell with a snout and two horns (canonical -x)."""
        s, h = self.s, self.p["head"]
        front = s.yoke() + s.crossbar()
        if rolled:
            front = front.rotate(Axis.X, 90)
        x1 = s.x_bar - s.xbar
        L, W, H, t = h["length"], h["width"], h["height"], h["wall"]
        sl, sw, sh = h["snout"]
        shell = Pos(x1 - L / 2, 0, 0) * Box(L, W, H)
        shell += Pos(x1 - L - sl / 2, 0, -(H - sh) / 2) * Box(sl, sw, sh)
        inner = Pos(x1 - L / 2 - t / 2, 0, 0) * Box(L - t, W - 2 * t, H - 2 * t)
        inner += Pos(x1 - L - sl / 2 + t / 2, 0, -(H - sh) / 2) * Box(sl - t + 0.01, sw - 2 * t, sh - 2 * t)
        shell -= inner
        hr, hl = h["horn"]
        for y in (W / 2 - hr - 2, -(W / 2 - hr - 2)):
            horn = Cone(hr, 1.0, hl).rotate(Axis.Y, 35)  # leaning back, towards the body
            shell += Pos(x1 - 14, y, H / 2 + hl / 2 * 0.8) * horn
        return front + shell

    def spike(self, rolled: bool):
        s, t = self.s, self.p["tail"]
        front = s.yoke() + s.crossbar()
        if rolled:
            front = front.rotate(Axis.X, 90)
        x1 = s.x_bar - s.xbar
        r, length = t["spike"]
        w = t["wall"]
        cone = Cone(r, 2.0, length) - Pos(0, 0, -w) * Cone(r - w, 0.5, length - 2 * w)
        return front + Pos(x1 - length / 2, 0, 0) * cone.rotate(Axis.Y, -90)


def build(params: dict, cat: Catalog) -> Robot:
    robot = q1.build(params, cat)
    g = D1Geometry(params, cat)
    s = g.s
    act, mat = params["actuator"], params["material"]
    servo_vis = partial(servo_visual, g.act)
    skin = s.skin * MM

    # no calibration jig or pose yet: the neck and tail would need their own seats on it
    robot.fixtures.clear()
    robot.poses.pop("calib", None)

    base = robot.link("base")
    for i, pp in enumerate(base.printed):
        if pp.name == "lid":
            base.printed[i] = PrintedPart(
                "lid",
                "lid",
                g.lid_plate,
                pp.material,
                hardware={**pp.hardware, "m3x12_screw": 8, "m3_hex_nut": 8},
                notes="the neck and tail mounts are screwed through it",
            )

    lim = params["limits"]
    stand = params["stand"]
    for name in CHAINS:
        c = g.chain[name]
        n = c["n"]
        rolled0 = c["rolled"]

        def roll_of(k: int, rolled0=rolled0) -> bool:
            return rolled0 if k % 2 == 0 else not rolled0

        def servo_pose(k: int, roll_of=roll_of) -> Pose:
            sp = s.servo_pose()
            return Pose(ROLL90 @ sp.xyz, ROLL90 @ sp.R) if roll_of(k) else Pose(sp.xyz.copy(), sp.R.copy())

        base.printed.append(
            PrintedPart(
                f"{name}_mount",
                f"{name}_mount",
                partial(g.mount, name),
                mat,
                hardware={"m2_self_tapping_6": 8},
                notes="print flange down; supports under the housing plates",
            )
        )
        base.purchased.append(
            PurchasedPart(act, g.chain_pose(name, servo_pose(0)), f"servo {name}1", servo_vis)
        )
        xm0, xm1 = s.x_house, s.yw / 2
        for k in range(1, n + 1):
            lk = Link(f"{name}{k}_link")
            roll = roll_of(k)
            if k < n:
                lk.printed.append(
                    PrintedPart(
                        "module",
                        "module_rolled" if roll else "module",
                        partial(s.module, roll),
                        mat,
                        hardware={"m2_self_tapping_6": 12, "m3x12_screw": 1, "m3_hex_nut": 1},
                        notes="S1 module; yoke arm pin: M3 screw as axle on the case-bottom side",
                    )
                )
                lk.purchased.append(PurchasedPart(act, servo_pose(k), f"servo {name}{k + 1}", servo_vis))
                x0, x1, size = xm0, xm1, (skin, skin)
            elif name == "neck":
                h = params["head"]
                lk.printed.append(
                    PrintedPart(
                        "head",
                        "head_rolled" if roll else "head",
                        partial(g.head, roll),
                        mat,
                        hardware={"m2_self_tapping_6": 4, "m3x12_screw": 1},
                        notes="print standing on the crossbar; supports under the snout",
                    )
                )
                x1 = xm1
                x0 = s.x_bar - s.xbar - h["length"] - h["snout"][0]
                size = (h["width"] * MM, h["height"] * MM)
            else:
                t = params["tail"]
                lk.printed.append(
                    PrintedPart(
                        "tail_spike",
                        "tail_spike_rolled" if roll else "tail_spike",
                        partial(g.spike, roll),
                        mat,
                        hardware={"m2_self_tapping_6": 4, "m3x12_screw": 1},
                        notes="print standing on the crossbar",
                    )
                )
                x1 = xm1
                x0 = s.x_bar - s.xbar - t["spike"][1]
                size = (skin, skin)
            lk.collisions.append(
                Collision(
                    "box",
                    Pose(np.array([(x0 + x1) / 2, 0, 0]) * MM),
                    ((x1 - x0) * MM, *size),
                    "skin",
                )
            )
            robot.links.append(lk)
            parent = "base" if k == 1 else f"{name}{k - 1}_link"
            axis = (
                (ROLL90 @ EZ) if roll_of(k - 1) else EZ
            )  # the housed servo's shaft in the parent chain frame
            origin = Pose(np.array([-s.P, 0, 0]) * MM)
            if k == 1:
                origin = g.chain_pose(name, origin)
            robot.joints.append(
                Joint(
                    f"{name}{k}",
                    parent,
                    lk.name,
                    origin,
                    tuple(float(v) for v in axis),
                    *lim[f"{name}_yaw"],  # pitch joints are set below, once their up direction is known
                    act,
                )
            )
        for pose in robot.poses.values():
            pose.update({f"{name}{k}": 0.0 for k in range(1, n + 1)})

    for j in robot.joints:
        if j.name.startswith(CHAINS) and abs(j.axis[2]) < 0.5:  # pitch joints (axis across the chain)
            down, up_ = lim.get(j.name) or lim[f"{j.name.rstrip('0123456789')}_pitch"]
            sgn = _pitch_up_sign(robot, j.name)
            j.lower, j.upper = (float(down), float(up_)) if sgn > 0 else (float(-up_), float(-down))

    # stand: neck raised by neck1, head levelled by the last pitch joint; tail lifted by tail2
    up = _pitch_up_sign(robot, "neck1")
    robot.poses["stand"]["neck1"] = up * stand["neck_lift"]
    robot.poses["stand"][f"neck{g.chain['neck']['n']}"] = -up * stand["neck_lift"]
    robot.poses["stand"]["tail2"] = _pitch_up_sign(robot, "tail2") * stand["tail_lift"]

    robot.name = params["name"]
    neck = [f"neck{k}" for k in range(1, g.chain["neck"]["n"] + 1)]
    tail = [f"tail{k}" for k in range(1, g.chain["tail"]["n"] + 1)]
    robot.meta.update(
        {
            "title": params["title"],
            "status": params["status"],
            "sweep_joints": ["FL_roll", "FL_pitch", "FL_knee", *neck, *tail],
            "sweep_grids": [
                ["FL_pitch", "FL_knee"],
                ["neck1", "neck2"],
                ["neck1", "neck3"],
                ["neck2", "neck3"],
                ["tail1", "tail2"],
                ["tail2", "tail3"],
            ],
            "dragon": {"neck": neck, "tail": tail},
            # 0.6 kg more than Q1 on the same legs: under the runtime torque limit (hardware.yaml) the open-loop
            # trot falls at 0.15 m/s; up to 0.1 m/s it holds every tabulated turn (tests/test_dragon.py)
            "walk_test_vx": 0.1,
            "walk_max_vx": 0.1,
        }
    )
    robot.meta.pop("roll_servo_gap_mm", None)
    # overall length at the zero pose: snout tip to tail spike tip
    end = s.x_bar - s.xbar
    nose = (
        g.chain["neck"]["origin"][0]
        + g.chain["neck"]["n"] * s.P
        - end
        + sum((params["head"]["length"], params["head"]["snout"][0]))
    )
    tip = g.chain["tail"]["origin"][0] - g.chain["tail"]["n"] * s.P + end - params["tail"]["spike"][1]
    robot.meta["body_size_mm"] = [round(float(nose - tip), 1), *robot.meta["body_size_mm"][1:]]
    return robot


def _pitch_up_sign(robot: Robot, joint: str) -> float:
    """+1 if a positive angle of this pitch joint lifts the chain beyond it (chain pointing away from the body
    along the joint's x), else -1. Uses the joint's axis and the direction of the chain in the base frame."""
    j = robot.joint(joint)
    R = np.eye(3)
    name = joint
    while True:  # rotation of the joint frame in the base frame at the zero pose
        jj = robot.joint(name)
        R = jj.origin.R @ R
        parent = next((p for p in robot.joints if p.child == jj.parent), None)
        if parent is None:
            break
        name = parent.name
    out = R @ -EX  # the chain extends along its frame's -x
    axis = R @ np.asarray(j.axis)
    lift = np.cross(axis, out)[2]  # z velocity of the chain for a positive rotation
    return 1.0 if lift > 0 else -1.0


def checks(res) -> list:
    """Q1's leg rules, renamed for D1 (the legs and chassis are Q1's)."""
    out = q1.checks(res)
    for r in out:
        r.id = "d1.legs." + r.id.removeprefix("q1.")
    return out
