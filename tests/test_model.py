# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from rhw.control.leg3 import legs_from_robot
from rhw.model import site_positions
from rhw.robots import apply_overrides, list_robots, list_variants, load_robot


def test_robots_discoverable():
    assert "q1" in list_robots()
    assert "xl430" in list_variants("q1")


def test_q1_structure():
    r = load_robot("q1")
    assert len(r.joints) == 12 and len(r.links) == 13
    assert set(r.poses) >= {"stand", "zero"}
    assert r.meta["status"] == "UNVERIFIED"


def test_leg_ik_matches_model_fk():
    r = load_robot("q1")
    legs = legs_from_robot(r)
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = {j.name: rng.uniform(j.lower, j.upper) * 0.6 + 0.4 * r.poses["stand"][j.name] for j in r.joints}
        sites = site_positions(r, q)
        for name, leg in legs.items():
            qq = [q[j] for j in leg.joints]
            p = leg.fk(qq)
            assert np.allclose(p, sites[f"{name}_shank/foot"], atol=1e-9)
            assert np.allclose(leg.ik(p), qq, atol=1e-6)


def test_overrides():
    p = apply_overrides({"a": {"b": 1}}, {"a.b": "2.5"})
    assert p["a"]["b"] == 2.5
    with pytest.raises(KeyError):
        apply_overrides({"a": {"b": 1}}, {"a.c": 1})


def test_parametric_change_propagates():
    short = load_robot("q1", overrides={"leg.shank_length": 70})
    long = load_robot("q1", overrides={"leg.shank_length": 90})
    assert long.meta["legs"]["FL"]["l2"] - short.meta["legs"]["FL"]["l2"] == pytest.approx(0.02)
