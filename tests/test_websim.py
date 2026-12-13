# SPDX-License-Identifier: Apache-2.0
"""The viewer's in-browser simulation (viewer/sim.js + websim.json) runs the training controller.

The node test needs MuJoCo's WebAssembly package unpacked somewhere (``npm pack @mujoco/mujoco@4.1.0``) and
its directory in ``MUJOCO_WASM_DIR``; CI does that, locally it is skipped otherwise.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from rhw.catalog import REPO_ROOT
from rhw.control.gait import TrotGait
from rhw.control.leg3 import legs_from_robot
from rhw.export.websim import VX_GRID, websim_json

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def q1_build(tmp_path_factory):
    from rhw.pipeline import run

    out = tmp_path_factory.mktemp("build")
    run("q1", out_root=out, step=False, sim=False, interference=False, ros2=False)
    return out / "q1"


def test_trot_table_is_the_python_gait(q1_build):
    from rhw.catalog import load_catalog
    from rhw.robots import load_robot

    robot = load_robot("q1", None, None, load_catalog())
    cfg = json.loads((q1_build / "websim.json").read_text())
    gait = TrotGait(legs_from_robot(robot), robot.poses["stand"], period=cfg["period"])
    assert cfg["vx_grid"] == list(VX_GRID) and 0.15 in VX_GRID
    for iv in (0, 6, len(VX_GRID) - 1):
        for k in range(len(cfg["trot"][iv])):
            q = gait.joint_targets(k * cfg["control_dt"], VX_GRID[iv])
            assert np.allclose(cfg["trot"][iv][k], [q[n] for n in cfg["joints"]], atol=1e-6)
    names = [p["name"] for p in cfg["policies"]]
    assert "ppo_walk" in names
    for p in cfg["policies"]:
        assert (q1_build / p["file"]).exists()
    assert "UNVERIFIED" in cfg["status"]


def test_fixed_base_robot_has_no_websim(tmp_path):
    from rhw.catalog import load_catalog
    from rhw.robots import load_robot

    assert websim_json(load_robot("bench1", None, None, load_catalog()), tmp_path) is None
    assert not (tmp_path / "websim.json").exists()


NODE_SCRIPT = """
import loadMujoco from '{pkg}/mujoco.js';
import {{ readFileSync }} from 'fs';
import {{ loadSceneFiles, loadModel, WebSim }} from '{sim}';
const B = '{build}/';
const mj = await loadMujoco();
const files = await loadSceneFiles(async p => readFileSync(B + p, 'utf8'), async p => new Uint8Array(readFileSync(B + p)));
const cfg = JSON.parse(readFileSync(B + 'websim.json'));
const out = {{}};
for (const pol of {policies}) {{
  const model = loadModel(mj, files);
  const sim = new WebSim(mj, model, cfg, pol ? JSON.parse(readFileSync(B + pol)) : null);
  sim.reset({vx}, {yaw});
  for (let i = 0; i < {steps}; i++) sim.step();
  out[pol || 'trot'] = Array.from(sim.d.qpos);
  sim.delete(); model.delete();
}}
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(
    not (os.environ.get("MUJOCO_WASM_DIR") and shutil.which("node")),
    reason="needs node and MUJOCO_WASM_DIR (unpacked @mujoco/mujoco)",
)
def test_browser_sim_matches_python_env(q1_build, tmp_path):
    from rhw.rl.env import EnvConfig, LocomotionEnv
    from rhw.rl.policy import load_policy

    steps = 10  # contact dynamics amplify float differences; short horizons compare the implementations
    script = tmp_path / "parity.mjs"
    script.write_text(
        NODE_SCRIPT.format(
            pkg=Path(os.environ["MUJOCO_WASM_DIR"]).resolve().as_posix(),
            sim=(REPO_ROOT / "viewer" / "sim.js").as_posix(),
            build=q1_build.as_posix(),
            steps=steps,
            policies="[null, 'policies/ppo_walk.json']",
            vx=0.15,
            yaw=0,
        )
    )
    js = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)

    from rhw.catalog import load_catalog
    from rhw.robots import load_robot

    cat = load_catalog()
    robot = load_robot("q1", None, None, cat)
    for key in ("trot", "policies/ppo_walk.json"):
        env = LocomotionEnv(q1_build / "scene.xml", robot, cat, EnvConfig(randomize=False))
        pol = None
        if key != "trot":
            pol, spec = load_policy((q1_build / key).read_text())
            env.q_nom = np.array(spec["q_nominal"])  # as rhw.runtime: the policy's own nominal pose
        obs, _ = env.reset(seed=0, command_vx=0.15)
        for _ in range(steps):
            obs, *_ = env.step(pol(obs) if pol else np.zeros(env.act_dim))
        np.testing.assert_allclose(js[key], env.d.qpos, atol=1e-5, err_msg=key)


def test_turn_tables_are_the_python_gait(q1_build):
    from rhw.catalog import load_catalog
    from rhw.export.websim import YAW_GRID
    from rhw.robots import load_robot

    robot = load_robot("q1", None, None, load_catalog())
    cfg = json.loads((q1_build / "websim.json").read_text())
    gait = TrotGait(legs_from_robot(robot), robot.poses["stand"], period=cfg["period"])
    assert cfg["yaw_grid"] == list(YAW_GRID) and 0.0 in YAW_GRID
    iv = VX_GRID.index(0.15)
    for iw, wz in enumerate(YAW_GRID):
        tab = cfg["trot_yaw"][iw][iv]
        for k in range(0, len(tab), 7):
            q = gait.joint_targets(k * cfg["control_dt"], 0.15, wz=wz)
            assert np.allclose(tab[k], [q[n] for n in cfg["joints"]], atol=1e-6)


@pytest.mark.skipif(
    not (os.environ.get("MUJOCO_WASM_DIR") and shutil.which("node")),
    reason="needs node and MUJOCO_WASM_DIR (unpacked @mujoco/mujoco)",
)
def test_browser_sim_matches_python_env_turning(q1_build, tmp_path):
    """A (random, small) linear policy trained with turning: the yaw command, the turning heading reference
    and the turning trot table agree between the browser and the training env."""
    from rhw.catalog import load_catalog
    from rhw.rl.env import EnvConfig, LocomotionEnv
    from rhw.rl.policy import load_policy
    from rhw.robots import load_robot

    cat = load_catalog()
    robot = load_robot("q1", None, None, cat)
    ecfg = EnvConfig(randomize=False, command_yaw=(-0.6, 0.6))
    env = LocomotionEnv(q1_build / "scene.xml", robot, cat, ecfg)
    rng = np.random.default_rng(0)
    spec = {
        "type": "linear_residual",
        "robot": "q1",
        "actuators": env.act_names,
        "q_nominal": env.q_nom.tolist(),
        "env": {
            "control_dt": ecfg.control_dt,
            "period": ecfg.period,
            "step_height": ecfg.step_height,
            "action_scale": ecfg.action_scale,
            "observe_heading": ecfg.observe_heading,
            "command_yaw": list(ecfg.command_yaw),
        },
        "M": (0.05 * rng.standard_normal((env.act_dim, env.obs_dim))).tolist(),
        "mu": np.zeros(env.obs_dim).tolist(),
        "sd": np.ones(env.obs_dim).tolist(),
    }
    (q1_build / "turn_test.json").write_text(json.dumps(spec))
    steps = 10
    script = tmp_path / "parity_turn.mjs"
    script.write_text(
        NODE_SCRIPT.format(
            pkg=Path(os.environ["MUJOCO_WASM_DIR"]).resolve().as_posix(),
            sim=(REPO_ROOT / "viewer" / "sim.js").as_posix(),
            build=q1_build.as_posix(),
            steps=steps,
            policies="['turn_test.json']",
            vx=0.15,
            yaw=0.3,
        )
    )
    js = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    pol, _ = load_policy((q1_build / "turn_test.json").read_text())
    obs, _ = env.reset(seed=0, command_vx=0.15, command_yaw=0.3)
    for _ in range(steps):
        obs, *_ = env.step(pol(obs))
    np.testing.assert_allclose(js["turn_test.json"], env.d.qpos, atol=1e-5)


@pytest.fixture(scope="module")
def hm1_build(tmp_path_factory):
    from rhw.pipeline import run

    out = tmp_path_factory.mktemp("build_hm1")
    run("hm1", out_root=out, step=False, sim=False, interference=False, ros2=False)
    return out / "hm1"


def test_biped_table_is_the_python_gait(hm1_build):
    import mujoco

    from rhw.catalog import load_catalog
    from rhw.control.gait import make_gait
    from rhw.robots import load_robot

    robot = load_robot("hm1", None, None, load_catalog())
    cfg = json.loads((hm1_build / "websim.json").read_text())
    gait = make_gait(robot, mujoco.MjModel.from_xml_path(str(hm1_build / "scene.xml")))
    assert cfg["period"] == gait.period and cfg["ramp_s"] == gait.params.ramp_s > 0
    assert cfg["vx_grid"] == gait.vx_grid.tolist()
    assert len(cfg["trot"][0]) == round(gait.period / cfg["control_dt"])
    for iv, vx in enumerate(cfg["vx_grid"]):
        for k in range(len(cfg["trot"][iv])):
            q = gait.joint_targets(10 * gait.period + k * cfg["control_dt"], vx)  # after the start-up
            assert np.allclose(cfg["trot"][iv][k], [q[n] for n in cfg["joints"]], atol=1e-6)
    assert cfg["fall_height_m"] == robot.meta["fall_height"]


@pytest.mark.skipif(
    not (os.environ.get("MUJOCO_WASM_DIR") and shutil.which("node")),
    reason="needs node and MUJOCO_WASM_DIR (unpacked @mujoco/mujoco)",
)
def test_browser_sim_matches_python_env_biped(hm1_build, tmp_path):
    """The biped start-up (fade-in, speed ramp interpolated between tabulated speeds) is the same in JS."""
    from rhw.catalog import load_catalog
    from rhw.rl.env import EnvConfig, LocomotionEnv
    from rhw.robots import load_robot

    steps = 25
    script = tmp_path / "parity.mjs"
    script.write_text(
        NODE_SCRIPT.format(
            pkg=Path(os.environ["MUJOCO_WASM_DIR"]).resolve().as_posix(),
            sim=(REPO_ROOT / "viewer" / "sim.js").as_posix(),
            build=hm1_build.as_posix(),
            steps=steps,
            policies="[null]",
            vx=0.1,
            yaw=0,
        )
    )
    js = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    cat = load_catalog()
    env = LocomotionEnv(
        hm1_build / "scene.xml", load_robot("hm1", None, None, cat), cat, EnvConfig(randomize=False)
    )
    env.reset(seed=0, command_vx=0.1)
    for _ in range(steps):
        env.step(np.zeros(env.act_dim))
    np.testing.assert_allclose(js["trot"], env.d.qpos, atol=1e-5)
