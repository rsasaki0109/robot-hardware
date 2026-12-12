# SPDX-License-Identifier: Apache-2.0
from rhw.catalog import load_catalog


def test_catalog_loads_and_is_complete():
    cat = load_catalog()
    assert len(cat.items) >= 10
    for item in cat.items.values():
        assert item.price_usd >= 0 and item.sources, item.id
        assert 0 < item.mass < 5, item.id


def test_actuators_have_required_blocks():
    cat = load_catalog()
    for item in cat.items.values():
        if item.category != "actuator":
            continue
        for key in (
            "geometry.length",
            "geometry.shaft_offset",
            "performance.stall_torque",
            "performance.continuous_torque",
            "sim.kp",
            "electrical.voltage_max",
        ):
            assert item.get(key) is not None, f"{item.id}: {key}"
        assert item.get("performance.continuous_torque") < item.get("performance.stall_torque")


def test_materials():
    cat = load_catalog()
    for m in cat.materials.values():
        assert 500 < m.density < 3000 and 0 < m.effective_fill <= 1
