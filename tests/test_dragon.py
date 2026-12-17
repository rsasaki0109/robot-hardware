# SPDX-License-Identifier: Apache-2.0
"""D1 dragon: Q1's legs with an S1-module neck and tail; stand pose, checks, and the browser walk under the
runtime torque limit (one MuJoCo model shared by many WebSims, as in the viewer)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from rhw.catalog import REPO_ROOT, load_catalog
from rhw.robots import load_robot


@pytest.fixture(scope="module")
def d1():
    return load_robot("d1", None, None, load_catalog())


def test_q1_legs_with_a_neck_and_a_tail(d1):
    q1 = load_robot("q1", None, None, load_catalog())
    assert d1.meta["legs"] == q1.meta["legs"]
    assert [j.name for j in d1.joints if j.name.startswith(("neck", "tail"))] == [
        *(f"neck{k}" for k in (1, 2, 3)),
        *(f"tail{k}" for k in (1, 2, 3)),
    ]
    pitch = {j.name for j in d1.joints if j.name.startswith(("neck", "tail")) and abs(j.axis[2]) < 0.5}
    assert pitch == {"neck1", "neck3", "tail2"}  # the neck starts with a pitch joint, the tail with a yaw
    assert len([j for j in d1.joints if j.actuator]) == 18
    assert "calib" not in d1.poses and not d1.fixtures  # no jig for the neck and tail yet
    hw = d1.meta["hardware"]["joints"]
    assert sorted(v["id"] for v in hw.values()) == list(range(1, 19))


@pytest.fixture(scope="module")
def d1_build(tmp_path_factory):
    from rhw.pipeline import run

    out = tmp_path_factory.mktemp("build_d1")
    rep = run("d1", out_root=out, step=False, interference=False, ros2=False)
    return out / "d1", rep


@pytest.mark.slow
def test_stand_lifts_the_neck_and_levels_the_head(d1, d1_build):
    import mujoco

    out, _ = d1_build
    m = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    d = mujoco.MjData(m)

    def head(pose):
        d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        for n, v in d1.poses[pose].items():
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
        mujoco.mj_kinematics(m, d)
        b = d.body("neck3_link")
        return b.xpos.copy(), b.xmat.reshape(3, 3).copy()

    p0, _ = head("zero")
    p1, R1 = head("stand")
    assert p0[0] > 0.2 and p1[2] > p0[2] + 0.03  # in front of the body, raised
    assert abs(R1[2, 0]) < 1e-6  # the head's long axis is horizontal again


@pytest.mark.slow
def test_report_walks_and_passes(d1_build):
    out, rep = d1_build
    assert rep["summary"]["fail"] == 0
    status = {c["id"]: c["status"] for c in rep["checks"]}
    assert status["sim.walk"] == "pass" and status["sim.stand.contacts"] == "pass"
    assert status["d1.legs.pitch_sweep_clearance"] == "pass"
    assert rep["metrics"]["dof"] == 18 and rep["metrics"]["body_size_mm"][0] > 600
    robot_json = json.loads((out / "robot.json").read_text())
    assert robot_json["kind"] == "dragon" and robot_json["label"].startswith("🐉")
    cfg = json.loads((out / "websim.json").read_text())
    assert max(cfg["vx_grid"]) == pytest.approx(0.1) and cfg["policies"] == []


NODE_SCRIPT = """
import loadMujoco from '{pkg}/mujoco.js';
import {{ readFileSync }} from 'fs';
import {{ loadSceneFiles, loadModel, WebSim }} from '{sim}';
const B = '{build}/';
const mj = await loadMujoco();
const files = await loadSceneFiles(async p => readFileSync(B + p, 'utf8'), async p => new Uint8Array(readFileSync(B + p)));
const cfg = JSON.parse(readFileSync(B + 'websim.json'));
const model = loadModel(mj, files);  // one model for every run, as the viewer keeps it across resets
const out = [];
for (const yaw of cfg.yaw_grid) for (const vx of cfg.vx_grid) {{
  const sim = new WebSim(mj, model, cfg, null);
  sim.reset(vx, yaw);
  for (let i = 0; i < {steps}; i++) sim.step();
  out.push({{vx, yaw, fallen: sim.fallen, force: Array.from(model.actuator_forcerange)}});
  sim.delete();
}}
console.log(JSON.stringify(out));
"""


@pytest.mark.slow
@pytest.mark.skipif(
    not (os.environ.get("MUJOCO_WASM_DIR") and shutil.which("node")),
    reason="needs node and MUJOCO_WASM_DIR (unpacked @mujoco/mujoco)",
)
def test_browser_trot_holds_every_command_under_the_torque_limit(d1_build, tmp_path):
    import mujoco

    out, _ = d1_build
    script = tmp_path / "dragon.mjs"
    script.write_text(
        NODE_SCRIPT.format(
            pkg=Path(os.environ["MUJOCO_WASM_DIR"]).resolve().as_posix(),
            sim=(REPO_ROOT / "viewer" / "sim.js").as_posix(),
            build=out.as_posix(),
            steps=400,
        )
    )
    runs = json.loads(
        subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout
    )
    cfg = json.loads((out / "websim.json").read_text())
    assert len(runs) == len(cfg["vx_grid"]) * len(cfg["yaw_grid"])
    assert [(r["vx"], r["yaw"]) for r in runs if r["fallen"]] == []
    # the torque limit is applied once, not once per WebSim built on the shared model
    f0 = mujoco.MjModel.from_xml_path(str(out / "scene.xml")).actuator_forcerange.ravel()
    for r in runs:
        np.testing.assert_allclose(r["force"], f0 * cfg["torque_limit"], rtol=1e-12)


def test_runtime_refuses_without_a_calibration_pose():
    from rhw.cli import main

    with pytest.raises(SystemExit, match="calibration"):
        main(["run", "d1", "missing.json", "--emulate"])
