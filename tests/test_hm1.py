# SPDX-License-Identifier: Apache-2.0
"""HM1 humanoid: structure, symmetry and the derived dimensions (fast; CAD/sim run in `rhw check hm1`)."""

import numpy as np

from rhw.catalog import load_catalog
from rhw.model import forward_kinematics, site_positions
from rhw.robots import list_robots, load_robot, robot_module


def test_hm1_structure():
    assert "hm1" in list_robots()
    r = load_robot("hm1")
    r.validate()
    assert len(r.joints) == 18 and len(r.links) == 19
    assert r.meta["status"] == "UNVERIFIED"
    assert set(r.poses) >= {"stand", "zero"}
    assert set(r.meta["hardware"]["joints"]) == {j.name for j in r.joints}
    ids = [v["id"] for v in r.meta["hardware"]["joints"].values()]
    assert len(set(ids)) == 18


def test_hm1_left_right_mirror():
    r = load_robot("hm1")
    for jl in r.joints:
        if not jl.name.startswith("L_"):
            continue
        jr = r.joint("R" + jl.name[1:])
        assert np.allclose(jr.origin.xyz, jl.origin.xyz * [1, -1, 1])
        mirrored = abs(jl.axis[1]) < 0.5  # rotations about x or z reverse sense under the y mirror
        if mirrored:
            assert np.isclose(jr.lower, -jl.upper) and np.isclose(jr.upper, -jl.lower)
        else:
            assert np.isclose(jr.lower, jl.lower) and np.isclose(jr.upper, jl.upper)
    # a random left pose and its mirror put the feet at mirrored positions
    rng = np.random.default_rng(0)
    q = {}
    for j in r.joints:
        if j.name.startswith("L_"):
            v = rng.uniform(j.lower, j.upper)
            jr = r.joint("R" + j.name[1:])
            q[j.name] = v
            q[jr.name] = -v if abs(j.axis[1]) < 0.5 else v
    s = site_positions(r, q)
    assert np.allclose(s["R_foot/foot"], s["L_foot/foot"] * [1, -1, 1], atol=1e-9)


def test_hm1_stand_soles_flat_and_level():
    r = load_robot("hm1")
    frames = forward_kinematics(r, r.poses["stand"])
    for side in "LR":
        assert np.allclose(frames[f"{side}_foot"].R, np.eye(3), atol=1e-9)
    s = site_positions(r, r.poses["stand"])
    assert np.isclose(s["L_foot/foot"][2], s["R_foot/foot"][2])


def test_hm1_derived_clearances():
    """The leg stack is derived: each servo's cup clears its neighbours by the swing gap."""
    p = load_robot("hm1").params
    g = robot_module("hm1").HM1Geometry(p, load_catalog())
    z_a = g.servo["ankle_pitch"][0][2]
    z_ar = g.servo["ankle_roll"][0][2]
    assert z_ar <= g.z_ankle_roll_min + 1e-9
    # sole top clears the ankle-roll cup at the roll limit
    assert g.z_sole_top < z_ar - (g.hw + g.cw)
    assert z_a - z_ar >= g.r_shank_corner + g.gap
