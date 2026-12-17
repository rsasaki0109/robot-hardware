# SPDX-License-Identifier: Apache-2.0
"""Component catalog: purchased parts and materials, stored as YAML under ``catalog/``.

Every item carries a price snapshot and a ``verified`` flag. ``verified: false`` means the
numbers were taken from vendor listings / datasheets but have NOT been measured by the project.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = REPO_ROOT / "catalog"

CATEGORIES = {
    "actuator",
    "propeller",
    "compute",
    "electronics",
    "power",
    "sensor",
    "fastener",
    "hardware",
    "cable",
    "thruster",
    "enclosure",
    "ballast",
}


@dataclass(frozen=True)
class Item:
    id: str
    category: str
    name: str
    mass: float  # kg
    price_usd: float
    price_as_of: str
    sources: tuple[str, ...]
    verified: bool
    dims: tuple[float, float, float] | None = None  # mm, bounding box for visuals/inertia
    data: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    def get(self, dotted: str, default=None):
        node: Any = self.data
        for key in dotted.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node


@dataclass(frozen=True)
class Material:
    id: str
    name: str
    density: float  # kg/m^3 of solid material
    effective_fill: float  # fraction of solid density for a typical FDM print (walls + infill)
    price_per_kg_usd: float
    color: tuple[float, float, float, float]
    process: str


class CatalogError(ValueError):
    pass


def _load_items(directory: Path) -> dict[str, Item]:
    items: dict[str, Item] = {}
    for path in sorted(directory.glob("*.yaml")):
        if path.name == "materials.yaml":
            continue
        raw = yaml.safe_load(path.read_text()) or {}
        for item_id, d in raw.items():
            if item_id in items:
                raise CatalogError(f"duplicate catalog id {item_id!r} in {path.name}")
            try:
                price = d["price"]
                item = Item(
                    id=item_id,
                    category=d["category"],
                    name=d["name"],
                    mass=float(d["mass"]),
                    price_usd=float(price["usd"]),
                    price_as_of=str(price["as_of"]),
                    sources=tuple(d.get("sources", [])),
                    verified=bool(d.get("verified", False)),
                    dims=tuple(d["dims"]) if "dims" in d else None,
                    data=d,
                )
            except KeyError as e:
                raise CatalogError(f"{path.name}:{item_id}: missing field {e}") from e
            if item.category not in CATEGORIES:
                raise CatalogError(f"{item_id}: unknown category {item.category!r}")
            items[item_id] = item
    return items


def _load_materials(directory: Path) -> dict[str, Material]:
    raw = yaml.safe_load((directory / "materials.yaml").read_text())
    return {
        k: Material(
            id=k,
            name=v["name"],
            density=float(v["density"]),
            effective_fill=float(v["effective_fill"]),
            price_per_kg_usd=float(v["price_per_kg_usd"]),
            color=tuple(v["color"]),
            process=v["process"],
        )
        for k, v in raw.items()
    }


@dataclass
class Catalog:
    items: dict[str, Item]
    materials: dict[str, Material]

    def __getitem__(self, item_id: str) -> Item:
        try:
            return self.items[item_id]
        except KeyError:
            raise CatalogError(f"unknown catalog item {item_id!r}") from None

    def material(self, mat_id: str) -> Material:
        try:
            return self.materials[mat_id]
        except KeyError:
            raise CatalogError(f"unknown material {mat_id!r}") from None


def _apply_identified(items: dict[str, Item], directory: Path) -> None:
    """Override actuator ``sim`` gains with hardware-identified values from catalog/sysid/*.yaml."""
    sysid_dir = directory / "sysid"
    if not sysid_dir.exists():
        return
    for path in sorted(sysid_dir.glob("*.yaml")):
        doc = yaml.safe_load(path.read_text()) or {}
        prov = doc.get("provenance", {})
        if prov.get("source") != "hardware":
            continue  # emulator / unknown results never change the catalog
        item = items.get(doc.get("actuator"))
        if item is None:
            raise CatalogError(f"{path.name}: unknown actuator {doc.get('actuator')!r}")
        item.data["sim"] = {**item.data.get("sim", {}), **doc["sim"]}
        item.data["sim_identified"] = {"file": f"sysid/{path.name}", "delay_s": doc.get("delay_s"), **prov}


@lru_cache(maxsize=4)
def load_catalog(directory: str | None = None) -> Catalog:
    d = Path(directory) if directory else CATALOG_DIR
    items = _load_items(d)
    _apply_identified(items, d)
    return Catalog(items, _load_materials(d))
