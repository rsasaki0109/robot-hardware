# SPDX-License-Identifier: Apache-2.0
"""S1 snake: module kinematics, serpenoid gaits, crawl check and the browser simulation's gait tables."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from rhw.catalog import REPO_ROOT, load_catalog
from rhw.control.serpenoid import MODES, SerpenoidGait
from rhw.robots import load_robot


@pytest.fixture(scope="module")
def s1():
    return load_robot("s1", None, None, load_catalog())


def test_joints_alternate_pitch_and_yaw(s1):
    assert [j.name for j in s1.joints] == [f"j{k:02d}" for k in range(1, 11)]
    for k, j in enumerate(s1.joints, start=1):
        axis = np.abs(np.asarray(j.axis))
        assert axis[1 if k % 2 else 2] == pytest.approx(1.0), j.name  # odd joints pitch (y), even yaw (z)
    snake = s1.meta["snake"]
    assert len(snake["pitch"]) == len(snake["yaw"]) == 5
    assert s1.root == "head" and s1.meta["hardware"]["joints"]["j10"]["id"] == 10


def test_gait_limits_direction_and_fade_in(s1):
    for mode in MODES:
        g = SerpenoidGait(s1, mode)
        assert all(v == 0.0 for v in g.joint_targets(0.0).values())  # starts straight
        for t in np.linspace(0, 3 * g.period, 37):
            assert all(abs(v) <= g.limit + 1e-12 for v in g.joint_targets(t).values())
        # reversing the direction mirrors the wave in time
        fwd, back = SerpenoidGait(s1, mode, 1), SerpenoidGait(s1, mode, -1)
        assert fwd.joint_targets(g.period + 0.3) != back.joint_targets(g.period + 0.3)
    side = SerpenoidGait(s1, "vertical").joint_targets(2.3)
    assert all(side[j] == 0.0 for j in s1.meta["snake"]["yaw"])  # the vertical wave uses pitch joints only
    with pytest.raises(ValueError):
        SerpenoidGait(s1, "slither")


@pytest.mark.slow
def test_crawl_gaits_move_the_intended_way(tmp_path_factory):
    """The design check (rhw build s1): every gait moves the body > 5 cm its intended way, both directions."""
    from rhw.control.serpenoid import crawl_test
    from rhw.pipeline import run
    from rhw.sim import load_scene

    out = tmp_path_factory.mktemp("build_s1")
    rep = run("s1", out_root=out, step=False, sim=True, interference=False, ros2=False)
    crawl = {c["id"]: c["status"] for c in rep["checks"] if c["id"].startswith("sim.crawl.")}
    assert crawl == {f"sim.crawl.{m}": "pass" for m in MODES}
    m = load_scene(out / "s1")
    robot = load_robot("s1", None, None, load_catalog())
    force0 = m.actuator_forcerange.copy()
    for mode in MODES:
        r = crawl_test(m, robot, mode, direction=-1, duration=6.0)
        assert r["progress_m"] > 0.05, (mode, r)
    assert np.array_equal(m.actuator_forcerange, force0)  # the torque-limit scaling is undone


@pytest.fixture(scope="module")
def s1_build(tmp_path_factory):
    from rhw.pipeline import run

    out = tmp_path_factory.mktemp("build_s1_fast")
    run("s1", out_root=out, step=False, sim=False, interference=False, ros2=False)
    return out / "s1"


@pytest.mark.slow
def test_websim_tables_are_the_python_gaits(s1, s1_build):
    from rhw.export.websim import SNAKE_COMMANDS

    cfg = json.loads((s1_build / "websim.json").read_text())
    robot_json = json.loads((s1_build / "robot.json").read_text())
    assert robot_json["kind"] == "snake" and robot_json["label"].startswith("🐍") and robot_json["simulate"]
    assert cfg["base_body"] == "head" and cfg["vx_labels"] == [c[2] for c in SNAKE_COMMANDS]
    assert cfg["policies"] == [] and cfg["fall_tilt_deg"] == 180.0
    for i, (mode, direction, _) in enumerate(SNAKE_COMMANDS):
        g = SerpenoidGait(s1, mode, direction)
        assert len(cfg["trot"][i]) == round(g.period / cfg["control_dt"])
        for k, row in enumerate(cfg["trot"][i]):
            q = g.joint_targets(5 * g.period + k * cfg["control_dt"])  # after the fade-in
            assert np.allclose(row, [q[n] for n in cfg["joints"]], atol=1e-6)


NODE_SCRIPT = """
import loadMujoco from '{pkg}/mujoco.js';
import {{ readFileSync }} from 'fs';
import {{ loadSceneFiles, loadModel, WebSim }} from '{sim}';
const B = '{build}/';
const mj = await loadMujoco();
const files = await loadSceneFiles(async p => readFileSync(B + p, 'utf8'), async p => new Uint8Array(readFileSync(B + p)));
const cfg = JSON.parse(readFileSync(B + 'websim.json'));
const model = loadModel(mj, files);
const sim = new WebSim(mj, model, cfg, null);
sim.reset({cmd}, 0);
for (let i = 0; i < {steps}; i++) sim.step();
console.log(JSON.stringify(Array.from(sim.d.qpos)));
"""


@pytest.mark.slow
@pytest.mark.skipif(
    not (os.environ.get("MUJOCO_WASM_DIR") and shutil.which("node")),
    reason="needs node and MUJOCO_WASM_DIR (unpacked @mujoco/mujoco)",
)
@pytest.mark.parametrize("cmd", [0, 2])
def test_browser_sim_matches_crawl_test(s1, s1_build, tmp_path, cmd):
    """viewer/sim.js runs the snake as crawl_test does (settle, torque limit, rate clamp, fade-in)."""
    from rhw.control.serpenoid import crawl_test
    from rhw.export.websim import SNAKE_COMMANDS
    from rhw.sim import load_scene

    steps = 60
    script = tmp_path / "snake.mjs"
    script.write_text(
        NODE_SCRIPT.format(
            pkg=Path(os.environ["MUJOCO_WASM_DIR"]).resolve().as_posix(),
            sim=(REPO_ROOT / "viewer" / "sim.js").as_posix(),
            build=s1_build.as_posix(),
            steps=steps,
            cmd=cmd,
        )
    )
    js = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    mode, direction, _ = SNAKE_COMMANDS[cmd]
    r = crawl_test(load_scene(s1_build), s1, mode, direction, duration=steps * 0.02 - 1e-9)
    np.testing.assert_allclose(js, r["qpos"], atol=1e-5)


def test_runtime_refuses_a_snake():
    from rhw.cli import main

    with pytest.raises(SystemExit, match="snake"):
        main(["run", "s1", "missing.json", "--emulate"])


@pytest.mark.slow
def test_bay_fit_catches_a_short_head(tmp_path):
    from rhw.pipeline import run

    ok = run("s1", out_root=tmp_path / "a", step=False, sim=False, interference=False, ros2=False)
    short = run(
        "s1",
        out_root=tmp_path / "b",
        overrides={"head.length": 94.0},
        step=False,
        sim=False,
        interference=False,
        ros2=False,
    )
    status = lambda rep: {c["id"]: c["status"] for c in rep["checks"] if c["id"].startswith("s1.bay_fit")}  # noqa: E731
    assert status(ok) == {"s1.bay_fit.head": "pass", "s1.bay_fit.tail": "pass"}
    assert status(short)["s1.bay_fit.head"] == "fail"  # the IMU no longer fits beside the computer
