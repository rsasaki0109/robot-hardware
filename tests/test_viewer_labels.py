# SPDX-License-Identifier: Apache-2.0
"""The viewer's robot menu says what each robot is (people could not tell the quadruped from the humanoid)."""

from rhw.export.viewer import robot_kind, robot_label
from rhw.robots import load_robot


def test_robot_menu_labels():
    q1, hm1, bench1 = (load_robot(n) for n in ("q1", "hm1", "bench1"))
    assert (robot_kind(q1), robot_kind(hm1), robot_kind(bench1)) == ("quadruped", "humanoid", "test stand")
    assert robot_label(q1) == "🐕 Q1 · quadruped"
    assert robot_label(hm1) == "🤖 HM1 · humanoid"
    assert robot_label(bench1) == "🔧 bench1 · test stand"
    assert robot_label(load_robot("q1", "xl430")) == "🐕 Q1 · quadruped · xl430 servos"
