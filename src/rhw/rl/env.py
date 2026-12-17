# SPDX-License-Identifier: Apache-2.0
"""Velocity-tracking locomotion environment on the generated MJCF (MuJoCo, numpy only).

The policy outputs a *residual* on top of the open-loop gait (``rhw.control.gait.make_gait``: the trot for
quadrupeds, the tabulated LIPM walk of ``rhw.control.biped`` for bipeds): action 0 is exactly
the baseline gait, so training starts from something that already walks and the baseline is the
reference every policy is compared against.

Observations use only signals the real robot has (``rhw.rl.obs``): IMU (gravity direction, gyro), joint
positions quantized to encoder ticks and finite-difference velocities, the last action, the gait phase and the velocity command.

Domain randomization ranges come from the catalog: actuator gains/damping/armature/friction and the
command delay are randomized over ``rhw.sysid.PRIOR_UNCERTAINTY`` (the same ranges as the emulator's hidden truth) while the actuator model is a guess, and narrowly
once ``catalog/sysid`` holds a hardware identification. This ties RL to the sim2real loop.

The API follows Gymnasium (reset -> (obs, info), step -> (obs, reward, terminated, truncated, info)) without
depending on it. ``rhw.rl.warp_env`` runs the same task batched on MuJoCo Warp for GPU training.
Disturbances (``terrain_m``, ``push_dv``; ``rhw.terrain``) are off by default.
"""

from __future__ import annotations

import dataclasses
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from ..control.gait import make_gait
from ..model import Robot
from ..sysid import PRIOR_UNCERTAINTY
from ..terrain import Pushes, floor_height, rough_floor
from .obs import (
    GYRO_OBS_SCALE,
    HEADING_DRIFT_DEG_PER_MIN,
    IMU_FUSION_TILT_DEG,
    IMU_MOUNT_ERROR_DEG,
    observation,
    quantize,
    wrap,
)


@dataclass
class Randomization:
    kp: tuple[float, float] = PRIOR_UNCERTAINTY["kp"]  # multiplicative
    damping: tuple[float, float] = PRIOR_UNCERTAINTY["damping"]
    armature: tuple[float, float] = PRIOR_UNCERTAINTY["armature"]
    frictionloss: tuple[float, float] = PRIOR_UNCERTAINTY["frictionloss"]
    delay_s: tuple[float, float] = PRIOR_UNCERTAINTY["delay"]
    foot_friction: tuple[float, float] = (0.5, 1.1)
    base_mass: tuple[float, float] = (0.9, 1.15)
    obs_noise: float = 0.02
    imu_tilt_deg: float = IMU_FUSION_TILT_DEG + IMU_MOUNT_ERROR_DEG  # constant per episode, random axis
    source: str = "catalog guess (rhw.sysid.PRIOR_UNCERTAINTY)"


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
    episode_s: float = 10.0
    action_scale: float = 0.25  # rad per unit action, residual on the trot targets
    command_vx: tuple[float, float] = (0.05, 0.25)
    # yaw-rate command range (rad/s); (0, 0) = walk straight, and the observation has no yaw command (the
    # layout of policies trained before turning)
    command_yaw: tuple[float, float] = (0.0, 0.0)
    period: float = 0.4
    step_height: float = 0.02
    randomize: bool = True
    observe_heading: bool = True  # IMU relative yaw (drifting), lets the policy walk straight
    settle_s: float = 1.0  # hold the stand pose before the gait starts, as the runtime does after its ramp
    terrain_m: float = 0.0  # rough floor (rhw.terrain), local relief uniform in [0, terrain_m] per episode
    push_dv: float = 0.0  # base velocity kicks (m/s), see rhw.terrain.Pushes; 0 = none
    # calibration error: per episode, each joint's zero is off by a random amount within calib_scale x the
    # calibration jig's worst-case error for that joint (rhw.bringup.jig_seat_errors; the gate uses 1.0)
    calib_scale: float = 0.0
    torque_limit: float | None = None  # fraction of stall torque; None = hardware.yaml safety.torque_limit
    max_goal_step: float | None = None  # rad per command, driver rate clamp; None = hardware.yaml
    weights: dict = field(
        default_factory=lambda: {
            "track_vx": 1.0,
            "track_lat": 0.3,
            "heading": 0.3,
            "alive": 0.2,
            "tilt": -1.0,
            "torque": -0.002,
            "action_rate": -0.02,
            "fall": -2.0,  # once, on termination
        }
    )


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / (np.linalg.norm(a) or 1.0)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def _tilt(gravity_body: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(-gravity_body[2], -1, 1))))


class LocomotionEnv:
    def __init__(self, scene_xml: Path | str, robot: Robot, catalog=None, cfg: EnvConfig | None = None):
        self.cfg = cfg or EnvConfig()
        self.robot = robot
        scene_xml = Path(scene_xml)
        if self.cfg.terrain_m > 0 and scene_xml.name == "scene.xml":
            scene_xml = scene_xml.with_name("scene_rough.xml")
        self.m = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.d = mujoco.MjData(self.m)
        self.rough = scene_xml.name == "scene_rough.xml"
        self.pushes = Pushes(self.cfg.push_dv)
        rw = robot.meta.get("rl_weights")  # per-robot reward weights (recorded in the policy's env config)
        if rw:
            self.cfg = dataclasses.replace(self.cfg, weights={**self.cfg.weights, **rw})
        self.rand = randomization_for(robot, catalog) if catalog is not None else Randomization()
        m = self.m
        self.act_names = [m.actuator(i).name for i in range(m.nu)]
        self.act_dof = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        self.act_qpos = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        self.ctrl_lo, self.ctrl_hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
        self.key = m.key("stand").id
        self.q_nom = np.array([robot.poses["stand"][n] for n in self.act_names])
        self.gait = make_gait(robot, m, period=self.cfg.period, step_height=self.cfg.step_height)
        if robot.meta.get("biped"):  # the tabulated gait fixes the period and the speed range
            p = self.gait.params
            self.cfg = dataclasses.replace(
                self.cfg,
                period=p.period,
                step_height=p.step_height,
                command_vx=(min(self.cfg.command_vx[0], p.vx_max), min(self.cfg.command_vx[1], p.vx_max)),
            )
        self.fall_height = float(robot.meta.get("fall_height", 0.04))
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
        # the servos run with the torque-limit register the runtime writes (hardware.yaml): train with it
        tl = self.cfg.torque_limit
        if tl is None:
            tl = robot.meta.get("hardware", {}).get("safety", {}).get("torque_limit", 1.0)
        self.torque_limit = float(tl)
        ms = self.cfg.max_goal_step
        if ms is None:
            ms = robot.meta.get("hardware", {}).get("safety", {}).get("max_goal_step", np.inf)
        self.max_goal_step = float(ms)
        m.actuator_forcerange[:] *= self.torque_limit
        if self.observe_yaw and robot.meta.get("biped"):
            raise NotImplementedError("turning commands: the biped gait table has no turning")
        self.obs_dim = 3 + 3 + 1 + int(self.observe_yaw) + 3 * m.nu + 2 + int(self.cfg.observe_heading)
        # lower bound for observation normalisation: signals that are ~constant under the baseline (e.g. the
        # last action, which is 0) must not be amplified into a feedback loop once the policy acts
        self.obs_sd_floor = np.full(self.obs_dim, 0.05)
        j0 = 7 + int(self.observe_yaw)  # first joint position residual
        self.obs_sd_floor[j0 : j0 + m.nu] = 0.1  # joint position residuals (rad)
        self.obs_sd_floor[j0 + 2 * m.nu : j0 + 3 * m.nu] = 0.3
        self.act_dim = m.nu
        self.rng = np.random.default_rng()
        self.calib_bound = np.zeros(m.nu)
        if self.cfg.calib_scale > 0:
            from ..bringup import jig_seat_errors

            e = jig_seat_errors(robot)
            self.calib_bound = self.cfg.calib_scale * np.array([e.get(n, 0.0) for n in self.act_names])
        self.calib_off = np.zeros(m.nu)

    @property
    def observe_yaw(self) -> bool:
        return tuple(self.cfg.command_yaw) != (0.0, 0.0)

    # ----------------------------------------------------------------------------------------- API
    def reset(
        self, seed: int | None = None, command_vx: float | None = None, command_yaw: float | None = None
    ):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._randomize()
        # true joint angle = what the controller believes + calib_off (targets and readings alike)
        self.calib_off = (
            self.rng.uniform(-self.calib_bound, self.calib_bound)
            if self.cfg.randomize
            else 0 * self.calib_bound
        )
        if self.rough:
            h = self.rng.uniform(0, self.cfg.terrain_m) if self.cfg.randomize else 0.0
            rough_floor(self.m, self.rng, h)
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.key)
        mujoco.mj_forward(self.m, self.d)
        for _ in range(int(round(self.cfg.settle_s / self.m.opt.timestep))):
            mujoco.mj_step(self.m, self.d)
        lo, hi = self.cfg.command_vx
        self.cmd = float(self.rng.uniform(lo, hi)) if command_vx is None else float(command_vx)
        lo_w, hi_w = self.cfg.command_yaw
        self.cmd_yaw = float(self.rng.uniform(lo_w, hi_w)) if command_yaw is None else float(command_yaw)
        if self.cmd_yaw and not self.observe_yaw:
            raise ValueError("a yaw command needs EnvConfig.command_yaw (the policy must observe it)")
        self.t = 0.0
        self.last_action = np.zeros(self.act_dim)
        self.last_target = self.d.ctrl.copy()
        self.pending: deque = deque()
        self.substep = 0
        self.q_prev = None
        self.x0 = self.d.qpos[:2].copy()
        self.yaw0 = self._yaw()
        lo_d, hi_d = HEADING_DRIFT_DEG_PER_MIN if self.cfg.randomize else (0.0, 0.0)
        self.heading_drift = np.radians(self.rng.uniform(lo_d, hi_d)) / 60.0  # rad/s
        tilt = np.radians(self.rng.uniform(0, self.rand.imu_tilt_deg)) if self.cfg.randomize else 0.0
        self.imu_tilt = _axis_angle(self.rng.normal(size=3), tilt)  # IMU orientation error (fusion + mount)
        self.pushes.dv_mps = self.cfg.push_dv if self.cfg.randomize else 0.0
        self.pushes.start(self.rng, 0.0)
        info = {"command_vx": self.cmd, "command_yaw": self.cmd_yaw}
        return self._obs(), {**info, "delay_s": self.delay_sub * self.m.opt.timestep}

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        kw = {"wz": self.cmd_yaw} if self.cmd_yaw else {}
        base = self.gait.joint_targets(self.t, self.cmd, imu=self.imu, **kw)
        target = np.array([base[n] for n in self.act_names]) + self.cfg.action_scale * a
        target = np.clip(target, self.ctrl_lo, self.ctrl_hi)
        # same clamp as FeetechBus.safe_targets: the runtime cannot send larger steps either
        target = np.clip(target, self.last_target - self.max_goal_step, self.last_target + self.max_goal_step)
        self.last_target = target
        self.pushes.maybe_push(self.d, self.t)
        tau2 = 0.0
        self.pending.append((self.substep + self.delay_sub, target))
        for _ in range(self.substeps):
            while self.pending and self.pending[0][0] <= self.substep:
                self.d.ctrl[:] = self.pending.popleft()[1] + self.calib_off
            mujoco.mj_step(self.m, self.d)
            self.substep += 1
            tau2 += float(np.sum(self.d.actuator_force**2))
        self.t += self.cfg.control_dt
        obs = self._obs()
        g = self._gravity_body()
        # the command is "walk along the reference heading": the start heading (world x) turning at the yaw
        # command, psi_ref = cmd_yaw * t. Velocities in that reference frame (not the body frame, which let
        # early policies drift in yaw), so turning away from it is penalised
        psi = self.cmd_yaw * self.t
        c, s_ = np.cos(psi), np.sin(psi)
        vx = float(c * self.d.qvel[0] + s_ * self.d.qvel[1])
        vy = float(-s_ * self.d.qvel[0] + c * self.d.qvel[1])
        yaw = wrap(self._yaw() - psi)
        w = self.cfg.weights
        terms = {
            "track_vx": np.exp(-((vx - self.cmd) ** 2) / 0.01),
            "track_lat": np.exp(-(vy**2 + 0.1 * (self.d.qvel[5] - self.cmd_yaw) ** 2) / 0.01),
            "heading": np.exp(-(yaw**2) / 0.02),
            "alive": 1.0,
            "tilt": float(g[0] ** 2 + g[1] ** 2),
            "torque": tau2 / self.substeps,
            "action_rate": float(np.sum((a - self.last_action) ** 2)),
        }
        reward = float(sum(w[k] * v for k, v in terms.items()) * self.cfg.control_dt)
        self.last_action = a
        fallen = _tilt(g) > 45 or self.d.qpos[2] - floor_height(self.m, *self.d.qpos[:2]) < self.fall_height
        if fallen:
            reward += w["fall"]
        truncated = self.t >= self.cfg.episode_s - 1e-9
        return (
            obs,
            reward,
            bool(fallen),
            bool(truncated and not fallen),
            {"vx": vx, "fallen": fallen, "y": float(self.d.qpos[1] - self.x0[1])},
        )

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
        self.delay_sub = int(round(delay / m.opt.timestep))
        self.params = {**u, "delay_s": self.delay_sub * m.opt.timestep}

    def _gravity_body(self) -> np.ndarray:
        R = self.d.xmat[self.base_body].reshape(3, 3)
        return R.T @ np.array([0.0, 0.0, -1.0])

    def _yaw(self) -> float:
        R = self.d.xmat[self.base_body].reshape(3, 3)
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def _obs(self) -> np.ndarray:
        d = self.d
        gyro = d.qvel[3:6].copy()  # freejoint angular velocity is already in the body frame (= IMU gyro)
        q = quantize(d.qpos[self.act_qpos] - self.calib_off)
        dq = (q - self.q_prev) / self.cfg.control_dt if self.q_prev is not None else np.zeros_like(q)
        self.q_prev = q
        heading = None
        if self.cfg.observe_heading:
            heading = wrap(self._yaw() - self.yaw0 - self.cmd_yaw * self.t + self.heading_drift * self.t)
        o = observation(
            self.imu_tilt @ self._gravity_body(),  # what the IMU reports; rewards use the true one
            gyro,
            self.cmd,
            q,
            dq,
            self.last_action,
            self.t,
            self.cfg.period,
            self.q_nom,
            heading,
            self.cmd_yaw if self.observe_yaw else None,
        )
        if self.cfg.randomize and self.rand.obs_noise:
            o[:-2] += self.rng.normal(0, self.rand.obs_noise, o.size - 2)
        self.imu = (
            o[0:3].copy(),
            o[3:6] / GYRO_OBS_SCALE,
        )  # the IMU reading, for the gait's balance feedback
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
    if not (out / "scene_rough.xml").exists():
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
