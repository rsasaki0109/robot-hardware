# SPDX-License-Identifier: Apache-2.0
"""Velocity-tracking locomotion environment on the generated MJCF (MuJoCo, numpy only).

The policy outputs a *residual* on top of the open-loop trot (``rhw.control.gait``): action 0 is exactly
the baseline gait, so training starts from something that already walks and the baseline is the
reference every policy is compared against.

Observations use only signals the real robot has: IMU (gravity direction, gyro), joint positions and
velocities from the servo bus, the last action, the gait phase and the velocity command.

Domain randomization ranges come from the catalog: actuator gains/damping/armature/friction and the
command delay are randomized widely (+-30 %, 0-20 ms) while the actuator model is a guess, and narrowly
once ``catalog/sysid`` holds a hardware identification. This ties RL to the sim2real loop.

The API follows Gymnasium (reset -> (obs, info), step -> (obs, reward, terminated, truncated, info)) without
depending on it. The MJCF is MJX compatible, so the same task can be ported to MuJoCo Playground for GPU
training; that port is not done yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from ..control.gait import TrotGait
from ..control.leg3 import legs_from_robot
from ..model import Robot


@dataclass
class Randomization:
    kp: tuple[float, float] = (0.7, 1.3)  # multiplicative
    damping: tuple[float, float] = (0.7, 1.3)
    armature: tuple[float, float] = (0.7, 1.3)
    frictionloss: tuple[float, float] = (0.5, 1.5)
    delay_s: tuple[float, float] = (0.0, 0.02)
    foot_friction: tuple[float, float] = (0.5, 1.1)
    base_mass: tuple[float, float] = (0.9, 1.15)
    obs_noise: float = 0.02
    source: str = "catalog guess"


def randomization_for(robot: Robot, catalog) -> Randomization:
    """Wide ranges while the actuator model is a guess; narrow ranges after hardware identification."""
    acts = {j.actuator for j in robot.joints if j.actuator}
    ident = [catalog[a].data.get("sim_identified") for a in acts]
    if ident and all(ident):
        delays = [i.get("delay_s") or 0.0 for i in ident]
        d = max(delays)
        return Randomization(
            kp=(0.9, 1.1),
            damping=(0.85, 1.15),
            armature=(0.85, 1.15),
            frictionloss=(0.8, 1.2),
            delay_s=(max(0.0, d - 0.005), d + 0.005),
            source="hardware identification (catalog/sysid)",
        )
    return Randomization()


@dataclass
class EnvConfig:
    control_dt: float = 0.02
    episode_s: float = 6.0
    action_scale: float = 0.25  # rad per unit action, residual on the trot targets
    command_vx: tuple[float, float] = (0.05, 0.25)
    period: float = 0.4
    step_height: float = 0.02
    randomize: bool = True
    weights: dict = field(
        default_factory=lambda: {
            "track_vx": 1.0,
            "track_lat": 0.3,
            "alive": 0.2,
            "tilt": -1.0,
            "torque": -0.002,
            "action_rate": -0.02,
            "fall": -2.0,  # once, on termination
        }
    )


def _tilt(gravity_body: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(-gravity_body[2], -1, 1))))


class LocomotionEnv:
    def __init__(self, scene_xml: Path | str, robot: Robot, catalog=None, cfg: EnvConfig | None = None):
        self.cfg = cfg or EnvConfig()
        self.robot = robot
        self.m = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.d = mujoco.MjData(self.m)
        self.rand = randomization_for(robot, catalog) if catalog is not None else Randomization()
        m = self.m
        self.act_names = [m.actuator(i).name for i in range(m.nu)]
        self.act_dof = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        self.act_qpos = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        self.ctrl_lo, self.ctrl_hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
        self.key = m.key("stand").id
        self.q_nom = np.array([robot.poses["stand"][n] for n in self.act_names])
        self.gait = TrotGait(
            legs_from_robot(robot),
            robot.poses["stand"],
            period=self.cfg.period,
            step_height=self.cfg.step_height,
        )
        self.substeps = max(1, int(round(self.cfg.control_dt / m.opt.timestep)))
        self.base_body = m.body("base").id
        self.foot_geoms = [i for i in range(m.ngeom) if m.geom(i).name.endswith("_foot")]
        self.imu = m.site("imu").id
        # nominal values to randomize around
        self._nom = {
            "gain": m.actuator_gainprm[:, 0].copy(),
            "bias": m.actuator_biasprm[:, 1].copy(),
            "damping": m.dof_damping.copy(),
            "armature": m.dof_armature.copy(),
            "frictionloss": m.dof_frictionloss.copy(),
            "friction": m.geom_friction[:, 0].copy(),
            "mass": float(m.body_mass[self.base_body]),
        }
        self.obs_dim = 3 + 3 + 1 + 3 * m.nu + 2
        # lower bound for observation normalisation: signals that are ~constant under the baseline (e.g. the
        # last action, which is 0) must not be amplified into a feedback loop once the policy acts
        self.obs_sd_floor = np.full(self.obs_dim, 0.05)
        self.obs_sd_floor[7 : 7 + m.nu] = 0.1  # joint position residuals (rad)
        self.obs_sd_floor[7 + 2 * m.nu : 7 + 3 * m.nu] = 0.3
        self.act_dim = m.nu
        self.rng = np.random.default_rng()

    # ----------------------------------------------------------------------------------------- API
    def reset(self, seed: int | None = None, command_vx: float | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._randomize()
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.key)
        mujoco.mj_forward(self.m, self.d)
        lo, hi = self.cfg.command_vx
        self.cmd = float(self.rng.uniform(lo, hi)) if command_vx is None else float(command_vx)
        self.t = 0.0
        self.last_action = np.zeros(self.act_dim)
        self.prev_ctrl = self.d.ctrl.copy()
        self.x0 = self.d.qpos[:2].copy()
        return self._obs(), {"command_vx": self.cmd, "delay_s": self.delay_sub * self.m.opt.timestep}

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        base = self.gait.joint_targets(self.t, self.cmd)
        target = np.array([base[n] for n in self.act_names]) + self.cfg.action_scale * a
        target = np.clip(target, self.ctrl_lo, self.ctrl_hi)
        tau2 = 0.0
        for k in range(self.substeps):
            self.d.ctrl[:] = self.prev_ctrl if k < self.delay_sub else target
            mujoco.mj_step(self.m, self.d)
            tau2 += float(np.sum(self.d.actuator_force**2))
        self.prev_ctrl = target
        self.t += self.cfg.control_dt
        obs = self._obs()
        g = self._gravity_body()
        v_world = self.d.qvel[:3]
        yaw = self._yaw()
        vx = np.cos(yaw) * v_world[0] + np.sin(yaw) * v_world[1]
        vy = -np.sin(yaw) * v_world[0] + np.cos(yaw) * v_world[1]
        w = self.cfg.weights
        terms = {
            "track_vx": np.exp(-((vx - self.cmd) ** 2) / 0.01),
            "track_lat": np.exp(-(vy**2 + 0.1 * self.d.qvel[5] ** 2) / 0.01),
            "alive": 1.0,
            "tilt": float(g[0] ** 2 + g[1] ** 2),
            "torque": tau2 / self.substeps,
            "action_rate": float(np.sum((a - self.last_action) ** 2)),
        }
        reward = float(sum(w[k] * v for k, v in terms.items()) * self.cfg.control_dt)
        self.last_action = a
        fallen = _tilt(g) > 45 or self.d.qpos[2] < 0.04
        if fallen:
            reward += w["fall"]
        truncated = self.t >= self.cfg.episode_s - 1e-9
        return obs, reward, bool(fallen), bool(truncated and not fallen), {"vx": vx, "fallen": fallen}

    # ------------------------------------------------------------------------------------ helpers
    def _randomize(self):
        m, n, r = self.m, self._nom, self.rand
        if not self.cfg.randomize:
            u = {k: 1.0 for k in ("kp", "damping", "armature", "frictionloss", "foot_friction", "base_mass")}
            delay = 0.0
        else:
            u = {
                k: float(self.rng.uniform(*getattr(r, k)))
                for k in ("kp", "damping", "armature", "frictionloss", "foot_friction", "base_mass")
            }
            delay = float(self.rng.uniform(*r.delay_s))
        m.actuator_gainprm[:, 0] = n["gain"] * u["kp"]
        m.actuator_biasprm[:, 1] = n["bias"] * u["kp"]
        m.dof_damping[self.act_dof] = n["damping"][self.act_dof] * u["damping"]
        m.dof_armature[self.act_dof] = n["armature"][self.act_dof] * u["armature"]
        m.dof_frictionloss[self.act_dof] = n["frictionloss"][self.act_dof] * u["frictionloss"]
        m.geom_friction[self.foot_geoms, 0] = n["friction"][self.foot_geoms] * u["foot_friction"]
        m.body_mass[self.base_body] = n["mass"] * u["base_mass"]
        self.delay_sub = min(self.substeps, int(round(delay / m.opt.timestep)))
        self.params = {**u, "delay_s": self.delay_sub * m.opt.timestep}

    def _gravity_body(self) -> np.ndarray:
        R = self.d.xmat[self.base_body].reshape(3, 3)
        return R.T @ np.array([0.0, 0.0, -1.0])

    def _yaw(self) -> float:
        R = self.d.xmat[self.base_body].reshape(3, 3)
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def _obs(self) -> np.ndarray:
        d = self.d
        R = d.xmat[self.base_body].reshape(3, 3)
        gyro = R.T @ d.qvel[3:6]
        q = d.qpos[self.act_qpos] - self.q_nom
        dq = d.qvel[self.act_dof] * 0.1
        ph = 2 * np.pi * (self.t / self.cfg.period)
        o = np.concatenate(
            [
                self._gravity_body(),
                gyro * 0.25,
                [self.cmd * 4],
                q,
                dq,
                self.last_action,
                [np.sin(ph), np.cos(ph)],
            ]
        )
        if self.cfg.randomize and self.rand.obs_noise:
            o[:-2] += self.rng.normal(0, self.rand.obs_noise, o.size - 2)
        return o


def make_env(
    name: str, variant: str | None = None, out_root=None, cfg: EnvConfig | None = None
) -> LocomotionEnv:
    """Environment for a built robot (builds it without STEP/sim/interference if needed)."""
    from ..catalog import load_catalog
    from ..pipeline import DEFAULT_OUT, run
    from ..robots import load_robot

    cat = load_catalog()
    robot = load_robot(name, variant, None, cat)
    out = Path(out_root or DEFAULT_OUT) / robot.name
    if not (out / "scene.xml").exists():
        run(
            name,
            variant,
            out_root=out_root or DEFAULT_OUT,
            step=False,
            sim=False,
            interference=False,
            ros2=False,
        )
    return LocomotionEnv(out / "scene.xml", robot, cat, cfg)
