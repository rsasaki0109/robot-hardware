# SPDX-License-Identifier: Apache-2.0
"""Robot description data model: the single source of truth from which every artifact
(CAD exports, URDF, MJCF, BOM, viewer data, reports) is generated.

Units: model-level poses are in metres/radians. CAD generators work in millimetres
(build123d convention) and are converted at export time.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .geometry import Pose


@dataclass
class PrintedPart:
    """A part manufactured by the builder (3D printed today; CNC/sheet metal later).

    ``make`` returns a build123d solid in the *link frame* in millimetres.
    ``geometry_key`` identifies a distinct geometry (mirrored variants have different keys);
    ``name`` groups variants of the same design in the BOM.
    """

    name: str
    geometry_key: str
    make: Callable[[], Any]
    material: str = "pla"
    hardware: dict[str, int] = field(default_factory=dict)
    notes: str = ""


@dataclass
class PurchasedPart:
    item: str  # catalog id
    pose: Pose = field(default_factory=Pose)
    label: str = ""
    visual: Callable[[], Any] | None = None  # build123d solid in item frame (mm); None -> dims box
    rgba: tuple[float, float, float, float] = (0.15, 0.15, 0.17, 1.0)
    mass: float | None = None  # measured mass override (kg); None = catalog mass


@dataclass
class Thruster:
    """A propeller thruster or rotor fixed to a link. ``pose`` (metres, link frame) is the thruster's centre (a
    rotor's: the propeller disc's centre); a positive command pushes the vehicle along the pose's +z axis. Its mass,
    BOM line and visual are PurchasedParts of the same link; this only adds the force (MJCF: a site and a force
    actuator, in newtons). ``spin`` +1 / -1: the propeller turns counter-clockwise / clockwise about +z, and its drag
    torque turns the vehicle the other way (``sim.torque_ratio`` of the item, N m per N); 0: not modelled."""

    name: str
    link: str
    pose: Pose
    item: str  # catalog id (category thruster)
    spin: int = 0
    own: tuple[str, ...] = ()  # labels of the parts that make up this thruster (default: its name)


@dataclass
class Collision:
    """Primitive collision geometry (MJX/Isaac friendly). Sizes in metres."""

    kind: str  # box | sphere | capsule
    pose: Pose = field(default_factory=Pose)
    size: tuple[float, ...] = ()  # box: full extents (x,y,z); sphere: (r,); capsule: (r, length along z)
    name: str = ""
    friction: float | None = None


@dataclass
class Link:
    name: str
    printed: list[PrintedPart] = field(default_factory=list)
    purchased: list[PurchasedPart] = field(default_factory=list)
    collisions: list[Collision] = field(default_factory=list)
    sites: dict[str, np.ndarray] = field(default_factory=dict)
    # a modelling proxy with no parts (e.g. a roller standing for a belt's contact): this nominal mass (kg) as a
    # small sphere at the origin keeps the simulated body valid; it is not in the BOM
    proxy_mass: float = 0.0


@dataclass
class Joint:
    name: str
    parent: str
    child: str
    origin: Pose
    axis: tuple[float, float, float]
    lower: float
    upper: float
    actuator: str | None = None  # catalog id of the actuator driving this joint
    # "revolute" (position-controlled, lower/upper are the angle limits) or "continuous": a wheel. An actuated
    # continuous joint is velocity-controlled (servo wheel mode, up to the catalog no_load_speed); its
    # lower/upper are unused (keep -pi, pi)
    kind: str = "revolute"
    mimic: tuple[str, float] | None = None  # (leader joint, multiplier): q = multiplier * q_leader (a belt)

    @property
    def wheel(self) -> bool:
        """A velocity-controlled continuous joint (servo wheel mode)."""
        return self.kind == "continuous" and self.actuator is not None


@dataclass
class Locator:
    """A fixture feature that holds a robot site (e.g. a foot socket) to +-``tol_mm`` per axis: one value for
    all three axes, or (x, y, z) in the fixture frame (e.g. a sole on a flat plate: pocket clearance in x/y,
    flatness in z)."""

    link: str
    site: str
    tol_mm: float | tuple[float, float, float]
    part: str = ""  # fixture part holding it, when that part has its own error (Fixture.part_errors)


@dataclass
class PartError:
    """Rigid error of one fixture part relative to the part that seats the robot base (an assembly joint
    between printed parts): x/y and z translation, roll/pitch and yaw, rotations about ``pivot_mm`` (base
    frame, e.g. the centre of the joint faces)."""

    tol_mm: float = 0.0
    z_tol_mm: float = 0.0
    tilt: float = 0.0
    yaw: float = 0.0
    pivot_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class Fixture:
    """A printed tool that holds the robot in a named pose (calibration jig, assembly gauge, ...).

    ``parts`` are placed in the robot *base frame* while the robot is in ``pose``; each part's ``make``
    returns a build123d solid in that frame (mm), and the same part may be placed more than once.
    The base is located to +-``base_tol_mm`` (x, y), +-``base_z_tol_mm``, +-``base_yaw_tol`` and +-``base_tilt_tol`` (rad, roll
    and pitch); ``locators`` hold sites. A locator on a part listed in ``part_errors`` also moves with that
    part's rigid error.
    ``checks.check_fixtures`` turns these tolerances into worst-case joint-angle errors.
    """

    name: str
    pose: str
    parts: list[tuple[PrintedPart, Pose]]
    locators: list[Locator] = field(default_factory=list)
    base_tol_mm: float = 0.0
    base_yaw_tol: float = 0.0
    base_z_tol_mm: float = 0.0  # height of the base on its support (0: as for Q1, the feet set it)
    base_tilt_tol: float = (
        0.0  # rad, roll/pitch of the base on its support (0: the base sits flat, as for Q1)
    )
    part_errors: dict[str, PartError] = field(default_factory=dict)  # see Locator.part
    max_angle_error: float = 0.02  # rad, design requirement for every located joint
    title: str = ""
    usage: str = ""


@dataclass
class Robot:
    name: str
    root: str
    links: list[Link]
    joints: list[Joint]
    params: dict[str, Any]
    poses: dict[str, dict[str, float]] = field(default_factory=dict)
    extra_items: dict[str, int] = field(default_factory=dict)  # BOM items not placed in CAD
    electrical: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    fixtures: list[Fixture] = field(default_factory=list)
    thrusters: list[Thruster] = field(default_factory=list)

    def link(self, name: str) -> Link:
        for lk in self.links:
            if lk.name == name:
                return lk
        raise KeyError(name)

    def joint(self, name: str) -> Joint:
        for j in self.joints:
            if j.name == name:
                return j
        raise KeyError(name)

    def children(self, link_name: str) -> list[Joint]:
        return [j for j in self.joints if j.parent == link_name]

    def validate(self) -> None:
        names = [lk.name for lk in self.links]
        if len(set(names)) != len(names):
            raise ValueError("duplicate link names")
        if self.root not in names:
            raise ValueError("root link missing")
        child_of = {}
        for j in self.joints:
            if j.parent not in names or j.child not in names:
                raise ValueError(f"joint {j.name} references unknown link")
            if j.child in child_of:
                raise ValueError(f"link {j.child} has two parent joints")
            child_of[j.child] = j.name
            if not j.lower < j.upper:
                raise ValueError(f"joint {j.name}: lower >= upper")
            if j.kind not in ("revolute", "continuous"):
                raise ValueError(f"joint {j.name}: unknown kind {j.kind!r}")
            if j.mimic and (j.actuator or j.mimic[0] not in {k.name for k in self.joints}):
                raise ValueError(f"joint {j.name}: a mimic joint is passive and follows an existing joint")
        unreachable = set(names) - {self.root} - set(child_of)
        if unreachable:
            raise ValueError(f"links not connected to the tree: {sorted(unreachable)}")
        for pose_name, pose in self.poses.items():
            for jn, q in pose.items():
                j = self.joint(jn)
                if j.kind == "revolute" and not (j.lower <= q <= j.upper):
                    raise ValueError(f"pose {pose_name}: {jn}={q:.3f} outside [{j.lower:.3f},{j.upper:.3f}]")
        for fx in self.fixtures:
            if fx.pose not in self.poses:
                raise ValueError(f"fixture {fx.name}: unknown pose {fx.pose!r}")
            for loc in fx.locators:
                if loc.site not in self.link(loc.link).sites:
                    raise ValueError(f"fixture {fx.name}: no site {loc.link}/{loc.site}")

    def topo_links(self) -> list[str]:
        """Links in depth-first order from the root."""
        order, stack = [], [self.root]
        while stack:
            name = stack.pop()
            order.append(name)
            stack.extend(reversed([j.child for j in self.children(name)]))
        return order

    def topo_joints(self) -> list[Joint]:
        order = self.topo_links()
        by_child = {j.child: j for j in self.joints}
        return [by_child[n] for n in order if n in by_child]


def forward_kinematics(
    robot: Robot, q: dict[str, float] | None = None, base: Pose | None = None
) -> dict[str, Pose]:
    """World pose of every link frame for joint angles ``q`` (missing joints = 0)."""
    from .geometry import axis_angle

    q = q or {}
    frames = {robot.root: base or Pose()}
    for j in robot.topo_joints():
        rot = Pose(np.zeros(3), axis_angle(j.axis, q.get(j.name, 0.0)))
        frames[j.child] = frames[j.parent] @ j.origin @ rot
    return frames


def site_positions(
    robot: Robot, q: dict[str, float] | None = None, base: Pose | None = None
) -> dict[str, np.ndarray]:
    frames = forward_kinematics(robot, q, base)
    out = {}
    for lk in robot.links:
        for name, p in lk.sites.items():
            out[f"{lk.name}/{name}"] = frames[lk.name].apply(p)
    return out


def standing_height(robot: Robot, pose_name: str = "stand") -> float:
    """Base height that puts the lowest foot sphere exactly on the ground."""
    sites = site_positions(robot, robot.poses[pose_name])
    feet = [p for k, p in sites.items() if k.endswith("/foot")]
    r = float(robot.meta.get("foot_radius", 0.0))
    return float(-min(p[2] for p in feet) + r)
