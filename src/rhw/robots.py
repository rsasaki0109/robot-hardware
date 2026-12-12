# SPDX-License-Identifier: Apache-2.0
"""Discover and instantiate robot designs from ``robots/<name>/``."""

from __future__ import annotations

import copy
import importlib.util
import sys
from typing import Any

import yaml

from .catalog import REPO_ROOT, Catalog, load_catalog
from .model import Robot

ROBOTS_DIR = REPO_ROOT / "robots"


def list_robots() -> list[str]:
    return sorted(p.name for p in ROBOTS_DIR.iterdir() if (p / "robot.py").exists())


def list_variants(name: str) -> list[str]:
    d = ROBOTS_DIR / name / "variants"
    return sorted(p.stem for p in d.glob("*.yaml")) if d.exists() else []


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _parse_value(text: str) -> Any:
    return yaml.safe_load(text)


def apply_overrides(params: dict, overrides: dict[str, Any] | None) -> dict:
    params = copy.deepcopy(params)
    for dotted, value in (overrides or {}).items():
        node = params
        keys = dotted.split(".")
        for k in keys[:-1]:
            if k not in node or not isinstance(node[k], dict):
                raise KeyError(f"unknown parameter path {dotted!r}")
            node = node[k]
        if keys[-1] not in node:
            raise KeyError(f"unknown parameter {dotted!r}")
        node[keys[-1]] = _parse_value(value) if isinstance(value, str) else value
    return params


def load_params(name: str, variant: str | None = None, overrides: dict[str, Any] | None = None) -> dict:
    d = ROBOTS_DIR / name
    params = yaml.safe_load((d / "params.yaml").read_text())
    if variant:
        vpath = d / "variants" / f"{variant}.yaml"
        if not vpath.exists():
            raise FileNotFoundError(f"variant {variant!r} not found for {name} (have: {list_variants(name)})")
        params = _deep_merge(params, yaml.safe_load(vpath.read_text()) or {})
        params["name"] = f"{name}_{variant}"
    return apply_overrides(params, overrides)


def robot_module(name: str):
    path = ROBOTS_DIR / name / "robot.py"
    mod_name = f"rhw_robot_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_robot(
    name: str,
    variant: str | None = None,
    overrides: dict[str, Any] | None = None,
    catalog: Catalog | None = None,
) -> Robot:
    cat = catalog or load_catalog()
    params = load_params(name, variant, overrides)
    robot: Robot = robot_module(name).build(params, cat)
    elec = ROBOTS_DIR / name / "electrical.yaml"
    if elec.exists() and not robot.electrical:
        # "$key" placeholders refer to top-level params (e.g. $actuator), so variants stay consistent
        text = elec.read_text()
        for k, v in params.items():
            if isinstance(v, str):
                text = text.replace(f"${k}", v)
        robot.electrical = yaml.safe_load(text)
    hw = ROBOTS_DIR / name / "hardware.yaml"
    if hw.exists():
        robot.meta.setdefault("hardware", yaml.safe_load(hw.read_text()))
    robot.meta.setdefault("design", name)
    robot.meta.setdefault("variant", variant)
    robot.validate()
    return robot
