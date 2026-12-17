# SPDX-License-Identifier: Apache-2.0
"""Build pipeline: Robot model -> CAD exports, meshes, mass properties.

Outputs (under ``build/<robot>/``):
    cad/<key>.step         printed parts, mm (for CAM / editing in any CAD tool)
    cad/assembly.step      whole robot in the zero pose, mm
    print/<key>.stl        printed parts, mm (for slicers)
    meshes/<key>.stl       visual meshes, metres, link frame (for URDF/MJCF/viewer)
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from build123d import CenterOf, Compound, export_step, export_stl

from .cadlib import box_visual, place
from .catalog import Catalog, load_catalog
from .geometry import Pose, box_inertia
from .model import PurchasedPart, Robot


@dataclass
class MassProps:
    mass: float
    com: np.ndarray
    inertia: np.ndarray  # about COM, link-frame axes

    @staticmethod
    def combine(items: list[MassProps]) -> MassProps:
        m = sum(i.mass for i in items)
        if m <= 0:
            return MassProps(0.0, np.zeros(3), np.zeros((3, 3)))
        com = sum(i.mass * i.com for i in items) / m
        I = np.zeros((3, 3))
        for i in items:
            d = i.com - com
            I += i.inertia + i.mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        return MassProps(m, com, I)


@dataclass
class Visual:
    name: str
    mesh: str  # path relative to the build dir
    pose: Pose
    rgba: tuple[float, float, float, float]
    kind: str  # printed | purchased


@dataclass
class PrintedInfo:
    link: str
    name: str
    geometry_key: str
    material: str
    volume_cm3: float
    mass_kg: float
    bbox_mm: tuple[float, float, float]
    watertight: bool
    valid_solid: bool


@dataclass
class BuildResult:
    robot: Robot
    catalog: Catalog
    out_dir: Path
    visuals: dict[str, list[Visual]] = field(default_factory=dict)
    props: dict[str, MassProps] = field(default_factory=dict)
    printed: list[PrintedInfo] = field(default_factory=list)
    purchased: list[tuple[str, PurchasedPart]] = field(default_factory=list)
    hardware: Counter = field(default_factory=Counter)
    # fixtures (tooling): kept apart from the robot's own parts, mass and cost
    fixture_printed: list[PrintedInfo] = field(default_factory=list)
    fixture_hardware: Counter = field(default_factory=Counter)
    fixture_visuals: dict[str, list[Visual]] = field(default_factory=dict)
    fixture_shapes: dict[str, object] = field(default_factory=dict)  # geometry_key -> mm solid
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def total_mass(self) -> float:
        return sum(p.mass for p in self.props.values())


def _export_mesh_m(shape, path_m: Path, path_mm: Path | None = None) -> trimesh.Trimesh:
    """Tessellate a mm-shape; write an STL in mm (optional) and in metres; return the metre mesh."""
    tmp = path_m.with_suffix(".mm.stl")
    export_stl(shape, str(tmp), tolerance=0.05, angular_tolerance=0.2)
    mesh = trimesh.load(str(tmp), force="mesh")
    tmp.unlink()
    # OCCT writes coincident-but-unshared vertices and zero-area slivers; weld them
    mesh.merge_vertices(digits_vertex=4)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    if path_mm is not None:
        path_mm.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(path_mm))
    mesh.apply_scale(1e-3)
    mesh.export(str(path_m))
    return mesh


def brep_mass_props(shape, density: float) -> MassProps:
    """Exact mass properties from the B-rep (mm-shape), density in kg/m^3."""
    c = shape.center(CenterOf.MASS)
    return MassProps(
        float(shape.volume) * 1e-9 * density,
        np.array([c.X, c.Y, c.Z]) * 1e-3,
        np.array(shape.matrix_of_inertia, float) * 1e-15 * density,
    )


def _purchased_props(pp: PurchasedPart, item, shape_mm) -> MassProps:
    mass = item.mass if pp.mass is None else pp.mass
    if shape_mm is not None:
        bb = shape_mm.bounding_box()
        size = np.array([bb.size.X, bb.size.Y, bb.size.Z]) * 1e-3
        center = np.array([bb.center().X, bb.center().Y, bb.center().Z]) * 1e-3
        I = pp.pose.R @ box_inertia(mass, size) @ pp.pose.R.T
        return MassProps(mass, pp.pose.apply(center), I)
    return MassProps(mass, pp.pose.xyz.copy(), np.zeros((3, 3)))


def build_robot(
    robot: Robot,
    out_dir: Path | str,
    catalog: Catalog | None = None,
    step: bool = True,
    assembly_step: bool = True,
) -> BuildResult:
    cat = catalog or load_catalog()
    out = Path(out_dir)
    for sub in ("cad", "print", "meshes"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    res = BuildResult(robot, cat, out)
    t0 = time.perf_counter()

    shapes: dict[str, object] = {}
    meshes: dict[str, trimesh.Trimesh] = {}
    item_shapes: dict[str, object] = {}
    assembly = []
    link_world = _zero_pose_link_frames(robot)

    for link in robot.links:
        visuals: list[Visual] = []
        parts_props: list[MassProps] = []
        for pp in link.printed:
            key = pp.geometry_key
            if key not in shapes:
                shape = pp.make()
                shapes[key] = shape
                meshes[key] = _export_mesh_m(
                    shape, out / "meshes" / f"{key}.stl", out / "print" / f"{key}.stl"
                )
                if step:
                    export_step(shape, str(out / "cad" / f"{key}.step"))
            shape, mesh = shapes[key], meshes[key]
            mat = cat.material(pp.material)
            density = mat.density * mat.effective_fill
            mp = brep_mass_props(shape, density)
            parts_props.append(mp)
            for hw_id, n in pp.hardware.items():
                res.hardware[hw_id] += n
                parts_props.append(MassProps(cat[hw_id].mass * n, mp.com.copy(), np.zeros((3, 3))))
            bb = shape.bounding_box()
            res.printed.append(
                PrintedInfo(
                    link.name,
                    pp.name,
                    key,
                    pp.material,
                    float(shape.volume) / 1000.0,
                    mp.mass,
                    (round(bb.size.X, 2), round(bb.size.Y, 2), round(bb.size.Z, 2)),
                    bool(mesh.is_watertight),
                    bool(shape.is_valid),
                )
            )
            visuals.append(Visual(pp.name, f"meshes/{key}.stl", Pose(), mat.color, "printed"))
            if assembly_step:
                assembly.append(place(shape, link_world[link.name]))
        for pp in link.purchased:
            item = cat[pp.item]
            res.purchased.append((link.name, pp))
            shape = None
            if pp.visual is not None or item.dims:
                if pp.item not in item_shapes:
                    item_shapes[pp.item] = pp.visual() if pp.visual is not None else box_visual(item)
                    _export_mesh_m(item_shapes[pp.item], out / "meshes" / f"item_{pp.item}.stl")
                shape = item_shapes[pp.item]
                visuals.append(
                    Visual(pp.label or pp.item, f"meshes/item_{pp.item}.stl", pp.pose, pp.rgba, "purchased")
                )
                if assembly_step:
                    assembly.append(place(place(shape, pp.pose), link_world[link.name]))
            parts_props.append(_purchased_props(pp, item, shape))
        res.visuals[link.name] = visuals
        if link.proxy_mass > 0:
            r = 0.005  # m, nominal radius of the proxy's inertia
            parts_props.append(
                MassProps(link.proxy_mass, np.zeros(3), np.eye(3) * 0.4 * link.proxy_mass * r * r)
            )
        res.props[link.name] = MassProps.combine(parts_props)
    res.timings["cad_s"] = time.perf_counter() - t0
    if step and assembly_step and assembly:
        export_step(Compound(children=assembly), str(out / "cad" / "assembly.step"))
    t1 = time.perf_counter()
    build_fixtures(res, step=step)
    res.timings["fixtures_s"] = time.perf_counter() - t1
    res.timings["total_s"] = time.perf_counter() - t0
    return res


def build_fixtures(res: BuildResult, step: bool = True) -> None:
    """Export fixture parts (print/, cad/, meshes/) and record them separately from the robot."""
    cat, out = res.catalog, res.out_dir
    for fx in res.robot.fixtures:
        visuals = []
        for pp, pose in fx.parts:
            key = pp.geometry_key
            if key not in res.fixture_shapes:
                shape = pp.make()
                res.fixture_shapes[key] = shape
                mesh = _export_mesh_m(shape, out / "meshes" / f"{key}.stl", out / "print" / f"{key}.stl")
                if step:
                    export_step(shape, str(out / "cad" / f"{key}.step"))
                mat = cat.material(pp.material)
                mp = brep_mass_props(shape, mat.density * mat.effective_fill)
                bb = shape.bounding_box()
                info = PrintedInfo(
                    f"fixture:{fx.name}",
                    pp.name,
                    key,
                    pp.material,
                    float(shape.volume) / 1000.0,
                    mp.mass,
                    (round(bb.size.X, 2), round(bb.size.Y, 2), round(bb.size.Z, 2)),
                    bool(mesh.is_watertight),
                    bool(shape.is_valid),
                )
            else:
                info = next(i for i in res.fixture_printed if i.geometry_key == key)
            res.fixture_printed.append(info)
            for hw_id, n in pp.hardware.items():
                res.fixture_hardware[hw_id] += n
            visuals.append(Visual(pp.name, f"meshes/{key}.stl", pose, (0.95, 0.55, 0.1, 0.55), "fixture"))
        res.fixture_visuals[fx.name] = visuals


def _zero_pose_link_frames(robot: Robot) -> dict[str, Pose]:
    frames = {robot.root: Pose()}
    for j in robot.topo_joints():
        frames[j.child] = frames[j.parent] @ j.origin
    return frames
