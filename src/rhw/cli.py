# SPDX-License-Identifier: Apache-2.0
"""Command line: `rhw build|check|sweep|list|site|view`."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .catalog import REPO_ROOT


def _overrides(pairs: list[str] | None) -> dict:
    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        if not _:
            raise SystemExit(f"--set expects key=value, got {p!r}")
        out[k] = v
    return out


def cmd_build(a) -> int:
    from .pipeline import run

    rep = run(
        a.robot,
        a.variant,
        _overrides(a.set),
        a.out,
        step=not a.fast,
        sim=not a.no_sim,
        interference=not a.fast,
        ros2=not a.fast,
    )
    s = rep["summary"]
    print(json.dumps({"robot": rep["robot"], "summary": s, "metrics": rep["metrics"]}, indent=2))
    for c in rep["checks"]:
        if c["status"] != "pass":
            print(f"[{c['status'].upper()}] {c['id']}: {c['message']}")
    print(f"-> {Path(a.out) / rep['robot']}/report.md")
    return 0 if (s["ok"] or not a.strict) else 1


def cmd_sweep(a) -> int:
    """Evaluate the design across parameter values (one parameter, comma-separated values)."""
    from .pipeline import run

    key, _, values = a.param.partition("=")
    rows = []
    for v in values.split(","):
        ov = _overrides(a.set)
        ov[key] = v
        rep = run(
            a.robot,
            a.variant,
            ov,
            Path(a.out) / "sweep" / f"{key}={v}",
            step=False,
            sim=not a.no_sim,
            interference=a.interference,
            ros2=False,
        )
        rows.append(
            {"value": v, **rep["metrics"], "fails": rep["summary"]["fail"], "warns": rep["summary"]["warn"]}
        )
    cols = list(rows[0].keys())
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))
    return 0


def cmd_list(a) -> int:
    from .robots import list_robots, list_variants

    for r in list_robots():
        print(r, *(f"(variant: {v})" for v in list_variants(r)))
    return 0


def cmd_site(a) -> int:
    """Assemble a static site: viewer + build outputs of every robot in build/."""
    site = Path(a.site)
    if site.exists():
        shutil.rmtree(site)
    shutil.copytree(REPO_ROOT / "viewer", site)
    robots = []
    for d in sorted(Path(a.out).iterdir()):
        if (d / "robot.json").exists():
            shutil.copytree(
                d, site / "robots" / d.name, ignore=shutil.ignore_patterns("*.step", "ros2", "sweep")
            )
            meta = json.loads((d / "robot.json").read_text())
            bom = d / "bom.json"
            summary = json.loads(bom.read_text())["summary"] if bom.exists() else {}
            robots.append(
                {
                    "name": d.name,
                    "label": meta.get("label", d.name),
                    "kind": meta.get("kind", ""),
                    "actuated_dof": sum(bool(j.get("actuator")) for j in meta["joints"]),
                    "total_usd": summary.get("total_usd"),
                    "total_mass_kg": summary.get("total_mass_kg"),
                    "print": sorted(f.name for f in (d / "print").glob("*.stl")),
                }
            )
    # walking robots first, a design before its variants, the test stand last
    order = {
        "quadruped": 0,
        "humanoid": 1,
        "hexapod": 2,
        "snake": 3,
        "crawler": 4,
        "dragon": 5,
        "ROV": 6,
        "drone": 7,
        "robot": 8,
        "test stand": 9,
    }
    robots.sort(key=lambda r: (order.get(r["kind"], 3), "_" in r["name"], r["name"]))
    (site / "robots" / "index.json").write_text(json.dumps(robots, ensure_ascii=False))
    print(f"site with {[r['name'] for r in robots]} -> {site}")
    return 0


def cmd_view(a) -> int:
    import mujoco
    import mujoco.viewer

    m = mujoco.MjModel.from_xml_path(str(Path(a.out) / a.robot / "scene.xml"))
    d = mujoco.MjData(m)
    keys = [m.key(i).name for i in range(m.nkey)]
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand" if "stand" in keys else keys[0]).id)
    mujoco.viewer.launch(m, d)
    return 0


# ------------------------------------------------------------------------------- hardware bring-up
HW_ACK = "--i-understand-this-moves-hardware"


def _session(a, keyframe=None):
    from .hw import open_session
    from .robots import load_robot

    robot = load_robot(a.robot)
    build_dir = Path(a.out) / robot.name
    if a.emulate and not (build_dir / "scene.xml").exists():
        raise SystemExit(f"run `rhw build {a.robot}` first (emulator needs {build_dir}/scene.xml)")
    return robot, build_dir, open_session(robot, build_dir, a.emulate, a.port, a.seed, keyframe)


def cmd_hw_scan(a) -> int:
    from .hw import scan

    robot, _, sess = _session(a)
    found = scan(sess.bus, range(1, a.max_id + 1))
    expected = sorted(j.id for j in sess.bus.joints.values())
    volts = {i: sess.bus.read_voltage(i) for i in found}  # supply voltage as each servo measures it
    print(
        json.dumps(
            {
                "found": found,
                "expected": expected,
                "missing": sorted(set(expected) - set(found)),
                "voltage_v": volts,
            }
        )
    )
    return 0 if set(expected) <= set(found) else 1


def cmd_hw_read(a) -> int:
    _, _, sess = _session(a, keyframe=a.pose)
    print(json.dumps({k: round(v, 4) for k, v in sess.bus.read_positions().items()}, indent=1))
    return 0


def cmd_hw_emulate_bus(a) -> int:
    from .drivers import feetech as ft
    from .hw import serve_bus

    robot, _, sess = _session(a, keyframe=a.pose)
    if not sess.emulated:
        raise SystemExit("emulate-bus needs --emulate")
    if not a.offset_errors:  # as if hardware.yaml were calibrated: the emulated servos sit where it says
        plant = sess.plant
        for sid, m in plant.maps.items():
            name = next(n for n, j in sess.bus.joints.items() if j.id == sid)
            plant.maps[sid] = ft.JointMap(sid, m.sign, sess.bus.joints[name].offset)
    if a.soc is not None:
        from .hw import emulated_battery

        sess.plant.battery = emulated_battery(robot, a.seed, a.soc)
    print(
        f"emulated {robot.name} bus on {a.link} (Ctrl-C to stop). EMULATOR ONLY: not evidence about hardware"
    )
    out = serve_bus(sess.plant, Path(a.link), duration=a.duration, log=lambda s: print(s, flush=True))
    if a.report:
        Path(a.report).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("base_z")}))
    return 0


def cmd_hw_calibrate(a) -> int:
    from .hw import calibrate, write_offsets
    from .robots import ROBOTS_DIR

    robot, _, sess = _session(a, keyframe=a.pose)
    if sess.emulated and robot.meta.get("fixed_base"):
        # torque is off: a pendulum bench settles in its gravity pose (floating robots are held in a jig)
        sess.plant.advance_to(1.0)
    pose = robot.poses[a.pose]
    new = calibrate(sess.bus, pose)
    old = {n: j.offset for n, j in sess.bus.joints.items()}
    for n in new:
        print(f"{n:12s} offset {old[n]:+.4f} -> {new[n]:+.4f} rad")
    if a.write:
        if sess.emulated:
            raise SystemExit("refusing to write offsets measured on the emulator into hardware.yaml")
        write_offsets(ROBOTS_DIR / a.robot / "hardware.yaml", new)
        print("hardware.yaml updated")
    return 0


def cmd_hw_log(a) -> int:
    from .hw import run_excitation
    from .sysid import excitation

    if not a.emulate and not getattr(a, "ack", False):
        raise SystemExit(f"this moves real hardware. Read SAFETY.md, clamp the bench, then add {HW_ACK}")
    robot, _, sess = _session(a, keyframe="zero")
    j = robot.joint(a.joint)
    t, q = excitation(duration=a.duration, lower=max(j.lower, -2.0), upper=min(j.upper, 2.0), seed=a.seed)
    tl = robot.meta["hardware"].get("safety", {}).get("torque_limit", 0.8)
    log = run_excitation(
        sess, a.joint, t, q, {"robot": robot.name, "joint": a.joint, "actuator": j.actuator}, torque_limit=tl
    )
    Path(a.output).write_text(log.to_csv())
    print(f"{len(log.t_meas)} samples ({log.meta['source']}) -> {a.output}")
    return 0


def cmd_hw_imu(a) -> int:
    """Read-only IMU bench check: axes, level error, gyro bias, heading drift. No motion."""
    import numpy as np

    from .drivers import bno08x as bno
    from .hw import WallClock, hidden_truth, imu_bench
    from .robots import load_robot
    from .runtime import write_log

    robot = load_robot(a.robot)
    cfg = bno.ImuConfig.from_hardware_yaml(robot.meta["hardware"])
    build_dir = Path(a.out) / robot.name
    truth = None
    if a.emulate:
        if not (build_dir / "scene.xml").exists():
            raise SystemExit(f"run `rhw build {a.robot}` first (emulator needs {build_dir}/scene.xml)")
        from .drivers.emulator import EmulatedBno08x, EmulatedPlant, SimClock

        params, _ = hidden_truth(robot, a.seed)
        hwj = robot.meta["hardware"]["joints"]
        plant = EmulatedPlant(
            build_dir / "scene.xml",
            params,
            {j["id"]: None for j in hwj.values()},
            {j["id"]: n for n, j in hwj.items()},
            keyframe="stand",
        )
        for sid in plant.act:  # emulator only: hold the stand pose so the robot sits still on the floor
            plant.set_torque_enable(sid, True)
        dev = EmulatedBno08x(plant, robot.root, mount=cfg.mount, seed=a.seed)
        clock = SimClock(plant)
        imu = bno.Bno08x(dev, clock, cfg.mount, cfg.rate_hz)
        imu.start()
        truth = {"heading_drift_deg_per_min": round(float(np.degrees(dev.heading_drift) * 60), 3)}
    else:
        imu = bno.open_real(cfg, WallClock())
    summary, rows = imu_bench(imu, imu.clock, a.duration)
    source = "emulator" if a.emulate else "hardware"
    out = {"source": source, **summary}
    if truth:
        out["emulator_hidden_truth"] = truth
    print(json.dumps(out, indent=1))
    log = build_dir / "runs" / f"imu_{source}.csv"
    write_log(log, rows, {"source": source, "robot": robot.name, **summary})
    print(f"-> {log}")
    print(
        "axis check (hardware): tip the nose down -> gravity x grows positive; roll left side down -> gravity y "
        "grows positive; turn left (counter-clockwise from above) -> heading increases"
    )
    return 0


def cmd_sysid_fit(a) -> int:
    import mujoco

    from .catalog import load_catalog
    from .robots import load_robot
    from .sysid import Log, ServoParams, fit, result_yaml

    robot = load_robot(a.robot)
    log = Log.from_csv(Path(a.log).read_text())
    joint = log.meta.get("joint", robot.joints[0].name)
    act = robot.joint(joint).actuator
    it = load_catalog()[act]
    prior = ServoParams(*(it.get(f"sim.{k}") for k in ("kp", "damping", "armature", "frictionloss")))
    m = mujoco.MjModel.from_xml_path(str(Path(a.out) / robot.name / "scene.xml"))
    res = fit(m, log, joint, prior)
    text = result_yaml(act, res, log, robot.name)
    print(text)
    if res.rmse_test > res.rmse_prior:
        print("WARNING: identified model is worse than the prior on held-out data; do not apply")
    if a.output:
        Path(a.output).write_text(text)
    return 0


def cmd_sysid_apply(a) -> int:
    import yaml

    from .catalog import CATALOG_DIR

    doc = yaml.safe_load(Path(a.result).read_text())
    if doc.get("provenance", {}).get("source") != "hardware":
        raise SystemExit("only results identified from real hardware logs can be applied to the catalog")
    if doc["quality"]["rmse_test_rad"] > doc["quality"]["rmse_prior_rad"]:
        raise SystemExit("identified model is worse than the prior on held-out data; refusing")
    dst = CATALOG_DIR / "sysid" / f"{doc['actuator']}.yaml"
    dst.write_text(Path(a.result).read_text())
    print(f"-> {dst} (commit it together with the raw log)")
    return 0


def cmd_sysid_demo(a) -> int:
    """Full rehearsal on the emulator: calibrate -> excite -> log -> fit, then compare with hidden truth."""
    import mujoco

    from .catalog import load_catalog
    from .drivers import feetech as ft
    from .hw import calibrate, hidden_truth, open_session, run_excitation
    from .pipeline import run
    from .robots import load_robot
    from .sysid import ServoParams, excitation, fit

    run("bench1", out_root=a.out, step=False, sim=False, interference=False, ros2=False)
    robot = load_robot("bench1")
    build_dir = Path(a.out) / "bench1"
    sess = open_session(robot, build_dir, True, seed=a.seed, keyframe="zero")
    sess.plant.advance_to(1.0)
    off = calibrate(sess.bus, robot.poses["zero"])["shaft"]
    j = sess.bus.joints["shaft"]
    sess.bus.joints["shaft"] = ft.JointMap(j.id, j.sign, off)
    t, q = excitation(seed=a.seed)
    log = run_excitation(sess, "shaft", t, q, {"robot": "bench1", "joint": "shaft"})
    it = load_catalog()[robot.joints[0].actuator]
    prior = ServoParams(*(it.get(f"sim.{k}") for k in ("kp", "damping", "armature", "frictionloss")))
    res = fit(mujoco.MjModel.from_xml_path(str(build_dir / "scene.xml")), log, "shaft", prior)
    truth, off_true = hidden_truth(robot, a.seed)
    print(f"calibration offset error: {off - (j.offset + off_true['shaft']):+.5f} rad")
    print(f"{'param':14s}{'prior':>10s}{'hidden truth':>14s}{'identified':>12s}")
    for k in ("kp", "damping", "armature", "frictionloss", "delay"):
        print(
            f"{k:14s}{getattr(prior, k):10.4f}{getattr(truth, k):14.4f}{float(getattr(res.params, k)):12.4f}"
        )
    print(f"held-out RMSE: prior {res.rmse_prior:.4f} rad -> identified {res.rmse_test:.4f} rad")
    return 0


def cmd_run(a) -> int:
    """Run a trained policy through the real driver stack: guided bring-up on hardware, or the emulator."""
    from .robots import load_robot
    from .runtime import DEFAULT_STRESS, Stress, rehearse, standard_stress

    target = load_robot(a.robot)
    if target.meta.get("snake"):
        raise SystemExit(
            f"{a.robot} is a snake: the runtime runs legged policies only (snake gaits are sim-only)"
        )
    if target.meta.get("aerial"):
        raise SystemExit(
            f"{a.robot} is a drone: rhw has no runtime for it and never arms it. A person flies it with its "
            "flight firmware (Betaflight) and a transmitter; see SAFETY.md"
        )
    if target.meta.get("tracked"):
        raise SystemExit(f"{a.robot} is tracked: it has no policy. Drive it with `rhw drive {a.robot} ...`")
    if "calib" not in target.poses:
        raise SystemExit(
            f"{a.robot} has no calibration pose and jig yet: the runtime starts by seating the robot on one"
        )
    if not a.emulate:
        if not a.ack:
            raise SystemExit(f"this moves real hardware. Read SAFETY.md, then add {HW_ACK}")
        return _run_hardware(a)
    robot = load_robot(a.robot)
    if a.vx is None:
        a.vx = float(robot.meta.get("eval_vx", 0.15))
    build_dir = Path(a.out) / robot.name
    if not (build_dir / "scene.xml").exists():
        raise SystemExit(f"run `rhw build {a.robot}` first (emulator needs {build_dir}/scene.xml)")
    if a.guided:  # rehearse the operator dialogue, with the same gate requirements as hardware
        from .bringup import EmulatedOperator
        from .runtime import rehearse_once

        class Printing(EmulatedOperator):
            def say(self, msg):
                print(msg)

            def confirm(self, step, msg):
                ok = super().confirm(step, msg)
                print(f"\n[{step}] {msg}\n  (emulated operator: {'yes' if ok else 'no'})")
                return ok

        import functools

        out = rehearse_once(
            robot,
            build_dir,
            Path(a.policy).read_text(),
            a.seed,
            a.vx,
            a.duration,
            a.torque_limit,
            require_gate=True,
            operator=functools.partial(Printing, decline=a.decline),
            command_yaw=a.yaw,
        )
        print(json.dumps(out, indent=1))
        return 0 if out["stopped"] == "completed" else 1
    text = Path(a.policy).read_text()
    seeds = list(range(a.seed, a.seed + a.seeds))
    out = rehearse(
        robot,
        build_dir,
        text,
        seeds,
        a.vx,
        a.duration,
        a.torque_limit,
        baseline=a.baseline,
        stress=None
        if a.no_stress
        else "standard"
        if a.stress_terrain is None and a.stress_push is None
        else Stress(
            DEFAULT_STRESS.terrain_m if a.stress_terrain is None else a.stress_terrain,
            standard_stress(robot, build_dir)[0].push_dv if a.stress_push is None else a.stress_push,
        ),
    )
    print(json.dumps(out if len(seeds) > 1 else out["runs"][0], indent=1))
    if "gate" in out and a.record:  # store the emulator gate result in the policy file itself
        spec = json.loads(text)
        spec["gate"] = {
            **out["gate"],
            "seeds": seeds,
            "command_vx": a.vx,
            "turn_yaw": (out.get("turn") or {}).get("command_yaw", 0.0),
            "duration_s": a.duration,
            "policy": out["policy"],
            "open_loop_trot": out["open_loop_trot"],
            "stress": out.get("stress"),
        }
        Path(a.policy).write_text(json.dumps(spec))
        print(f"gate result recorded in {a.policy}")
    if "gate" in out:
        print(
            f"gate: {'PASS' if out['gate']['pass'] else 'FAIL'} (emulator only; not evidence about hardware)"
        )
        return 0 if out["gate"]["pass"] else 1
    return 0 if out["policy"]["completed"] == len(seeds) else 1


def cmd_drive(a) -> int:
    """Skid-steering commands on a tracked robot through the driver stack (wheel mode): guided bring-up on
    hardware, or the emulator."""
    from .bringup import EmulatedOperator
    from .robots import load_robot
    from .runtime import rehearse_drive

    robot = load_robot(a.robot)
    if not robot.meta.get("tracked"):
        raise SystemExit(f"{a.robot} is not a tracked robot: `rhw drive` runs wheel-mode skid steering only")
    build_dir = Path(a.out) / robot.name
    if not a.emulate:
        if not a.ack:
            raise SystemExit(f"this moves real hardware. Read SAFETY.md, then add {HW_ACK}")
        return _drive_hardware(a, robot, build_dir)
    if not (build_dir / "scene.xml").exists():
        raise SystemExit(f"run `rhw build {a.robot}` first (emulator needs {build_dir}/scene.xml)")
    op = None
    if a.guided:
        import functools

        class Printing(EmulatedOperator):
            def say(self, msg):
                print(msg)

            def confirm(self, step, msg):
                ok = super().confirm(step, msg)
                print(f"\n[{step}] {msg}\n  (emulated operator: {'yes' if ok else 'no'})")
                return ok

        op = functools.partial(Printing, decline=a.decline)
    runs = [
        rehearse_drive(robot, build_dir, a.command, s, a.duration, a.torque_limit, op)
        for s in range(a.seed, a.seed + a.seeds)
    ]
    print(json.dumps(runs if len(runs) > 1 else runs[0], indent=1))
    print("emulator only; not evidence about hardware")
    return 0 if all(r["stopped"] == "completed" for r in runs) else 1


def _drive_hardware(a, robot, build_dir) -> int:
    """Guided drive on the real robot. A person confirms every physical step; see rhw.bringup.guided_drive."""
    from .bringup import ConsoleOperator, drive_checks, guided_drive
    from .drivers import bno08x as bno
    from .hw import open_session
    from .runtime import write_log

    rp = build_dir / "report.json"
    report = json.loads(rp.read_text()) if rp.exists() else None
    failed = [k for k, v in drive_checks(robot, report).items() if not v]
    if failed:
        raise SystemExit(f"refusing: {failed}. Build and check this design first: rhw check {a.robot}")
    hw = robot.meta["hardware"]
    cfg = bno.ImuConfig.from_hardware_yaml(hw)
    if not cfg.int_gpio:
        raise SystemExit(
            "refusing: hardware.yaml imu.int_gpio is not set (BNO085 H_INTN line), see bringup.md"
        )
    sess = open_session(robot, build_dir, emulate=False, port=a.port)
    imu = bno.open_real(cfg, sess.clock)
    tl = a.torque_limit if a.torque_limit is not None else hw["safety"]["torque_limit"]
    res = guided_drive(robot, sess.bus, imu, sess.clock, ConsoleOperator(), a.command, a.duration, tl)
    import datetime

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log = build_dir / "runs" / f"drive_hardware_{stamp}.csv"
    meta = {"source": "hardware", "stopped": res.stopped, "stage": res.stage, "checks": res.checks}
    write_log(log, res.walk.rows if res.walk else [], {**meta, "command": a.command})
    print(json.dumps(meta, indent=1))
    print(f"-> {log} (not written to the catalog or hardware.yaml)")
    return 0 if res.ok else 1


def _run_hardware(a) -> int:
    """Guided bring-up on the real robot. A person confirms every physical step; see rhw.bringup."""
    from .bringup import ConsoleOperator, guided_run
    from .drivers import bno08x as bno
    from .hw import open_session
    from .robots import load_robot
    from .runtime import write_log

    robot = load_robot(a.robot)
    if a.vx is None:
        a.vx = float(robot.meta.get("eval_vx", 0.15))
    hw = robot.meta["hardware"]
    text = Path(a.policy).read_text()
    if "calib" not in robot.poses or not robot.fixtures:
        raise SystemExit(f"{robot.name} has no calibration pose/jig: the guided bring-up needs one")
    # file-only checks first: nothing is opened if the policy or the configuration is not ready
    from .bringup import check_gate

    failed = [k for k, v in check_gate(json.loads(text), robot, a.vx, a.duration, a.yaw).items() if not v]
    if failed:
        raise SystemExit(
            f"refusing: {failed}. Only a policy that passed the emulator gate for this design, speed and "
            "duration may move hardware: rhw run <robot> <policy> --emulate --seeds 10 --baseline --record"
        )
    cfg = bno.ImuConfig.from_hardware_yaml(hw)
    if not cfg.int_gpio:
        raise SystemExit(
            "refusing: hardware.yaml imu.int_gpio is not set (BNO085 H_INTN line), see bringup.md"
        )
    sess = open_session(robot, Path(a.out) / robot.name, emulate=False, port=a.port)
    imu = bno.open_real(cfg, sess.clock)
    tl = a.torque_limit if a.torque_limit is not None else hw["safety"]["torque_limit"]
    res = guided_run(
        robot, text, sess.bus, imu, sess.clock, ConsoleOperator(), a.vx, a.duration, tl, command_yaw=a.yaw
    )
    import datetime

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log = Path(a.out) / robot.name / "runs" / f"hardware_{stamp}.csv"
    rows = res.walk.rows if res.walk else []
    meta = {"source": "hardware", "stopped": res.stopped, "stage": res.stage, "checks": res.checks}
    write_log(log, rows, {**meta, "offsets_used": res.offsets, "policy": a.policy})
    print(json.dumps(meta, indent=1))
    print(f"-> {log} (not written to the catalog or hardware.yaml)")
    return 0 if res.ok else 1


def _rl_factory(a):
    import dataclasses
    from functools import partial

    from .rl.env import EnvConfig, make_env

    cfg = EnvConfig(
        terrain_m=getattr(a, "terrain", 0.0),
        push_dv=getattr(a, "push", 0.0),
        calib_scale=getattr(a, "calib", 0.0),
        command_yaw=(-abs(getattr(a, "yaw", 0.0)), abs(getattr(a, "yaw", 0.0))),
    )
    if getattr(a, "action_scale", None) is not None:
        cfg = dataclasses.replace(cfg, action_scale=a.action_scale)
    return partial(make_env, a.robot, a.variant, a.out, cfg)


def cmd_rl_train(a) -> int:
    import dataclasses

    from .rl.ars import ARSConfig, evaluate, save_policy
    from .rl.policy import LinearPolicy

    factory = _rl_factory(a)
    env = factory()  # builds the robot if needed
    print(f"randomization: {env.rand.source}")
    if a.algo == "ppo":
        from .rl.ppo import PPOConfig
        from .rl.ppo import train as train_ppo

        cfg = PPOConfig(
            total_steps=a.steps,
            seed=a.seed,
            workers=a.workers,
            init_log_std=a.init_log_std,
            init_from=a.init or "",
        )
        vec = None
        if a.backend == "warp":  # batched MuJoCo Warp simulation (GPU); validation stays on the reference env
            from .catalog import load_catalog
            from .rl.warp_env import WarpVecEnv

            cfg = dataclasses.replace(cfg, horizon=24, minibatch=max(1024, a.nworld * 24 // 4))
            scene = Path(a.out) / env.robot.name / "scene.xml"
            vec = WarpVecEnv(scene, env.robot, load_catalog(), env.cfg, a.nworld, a.device, a.seed)
        pol, hist = train_ppo(factory, cfg, vec=vec)
    else:
        from .rl.ars import train as train_ars

        cfg = ARSConfig(
            iterations=a.iters,
            directions=a.directions,
            top=max(1, a.directions // 2),
            seed=a.seed,
            workers=a.workers,
        )
        pol, hist = train_ars(factory, cfg)
    evx = float(env.robot.meta.get("eval_vx", 0.15))
    base = evaluate(factory, LinearPolicy.zeros(env.obs_dim, env.act_dim), command_vx=evx, workers=a.workers)
    ev = evaluate(factory, pol, command_vx=evx, workers=a.workers)
    out = Path(a.output or Path(a.out) / env.robot.name / "rl" / "policy.json")
    meta = {a.algo: dataclasses.asdict(cfg), "eval": ev, "baseline_eval": base}
    if a.algo == "ppo":
        meta["backend"] = {
            "name": a.backend,
            **({"nworld": a.nworld, "device": a.device} if a.backend == "warp" else {}),
        }
    save_policy(out, pol, env, meta)
    (out.with_suffix(".history.json")).write_text(json.dumps(hist, default=float))
    _print_eval(base, ev)
    print(f"-> {out}")
    return 0


def _print_eval(base, ev):
    print(f"{'':18s}{'open-loop trot':>16s}{'policy':>10s}")
    for k in ("mean_vx", "vx_tracking_rmse", "lateral_drift_rms_m", "fall_rate", "return_mean"):
        print(f"{k:18s}{base[k]:16.3f}{ev[k]:10.3f}")


def cmd_rl_eval(a) -> int:
    import json

    from .rl.ars import evaluate
    from .rl.policy import LinearPolicy, load_policy

    text = Path(a.policy).read_text()
    a.action_scale = json.loads(text).get("env", {}).get("action_scale")  # the scale it was trained with
    factory = _rl_factory(a)
    env = factory()
    if a.vx is None:
        a.vx = float(env.robot.meta.get("eval_vx", 0.15))
    pol, _ = load_policy(text)
    kw = dict(episodes=a.episodes, command_vx=a.vx, workers=a.workers)
    _print_eval(
        evaluate(factory, LinearPolicy.zeros(env.obs_dim, env.act_dim), **kw), evaluate(factory, pol, **kw)
    )
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="rhw", description="robot-hardware toolkit")
    p.add_argument("--out", default=str(REPO_ROOT / "build"))
    sub = p.add_subparsers(dest="cmd", required=True)

    def robot_args(sp):
        sp.add_argument("robot")
        sp.add_argument("--variant")
        sp.add_argument(
            "--set", action="append", metavar="KEY=VALUE", help="override a parameter (dotted path)"
        )
        sp.add_argument("--no-sim", action="store_true")

    b = sub.add_parser("build", help="generate everything + run checks")
    robot_args(b)
    b.add_argument("--fast", action="store_true", help="skip STEP, interference sweep and ROS 2 package")
    b.add_argument("--strict", action="store_true", help="exit 1 if any check fails")
    b.set_defaults(fn=cmd_build)
    c = sub.add_parser("check", help="= build --strict")
    robot_args(c)
    c.add_argument("--fast", action="store_true")
    c.set_defaults(fn=cmd_build, strict=True)
    s = sub.add_parser("sweep", help="evaluate a parameter sweep, e.g. leg.thigh_length=60,80,100")
    robot_args(s)
    s.add_argument("param")
    s.add_argument("--interference", action="store_true")
    s.add_argument("--json")
    s.set_defaults(fn=cmd_sweep)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    st = sub.add_parser("site", help="assemble static viewer site from build outputs")
    st.add_argument("--site", default=str(REPO_ROOT / "site"))
    st.set_defaults(fn=cmd_site)
    v = sub.add_parser("view", help="open the MuJoCo viewer (needs a display)")
    v.add_argument("robot")
    v.set_defaults(fn=cmd_view)
    hw = sub.add_parser("hw", help="hardware bring-up (real bus or --emulate)").add_subparsers(
        dest="hwcmd", required=True
    )

    def hw_args(sp):
        sp.add_argument("robot")
        sp.add_argument("--emulate", action="store_true", help="use the MuJoCo-backed bus emulator")
        sp.add_argument("--port", help="serial device (default: hardware.yaml)")
        sp.add_argument("--seed", type=int, default=0, help="emulator hidden-truth seed")

    h = hw.add_parser("scan", help="ping servo IDs and compare with hardware.yaml")
    hw_args(h)
    h.add_argument("--max-id", type=int, default=20)
    h.set_defaults(fn=cmd_hw_scan)
    h = hw.add_parser("read", help="read joint angles (model convention)")
    hw_args(h)
    h.add_argument("--pose", default="zero", help="emulator start pose")
    h.set_defaults(fn=cmd_hw_read)
    h = hw.add_parser(
        "emulate-bus", help="serve the bus emulator on a pseudo-terminal (for the ros2_control plugin)"
    )
    hw_args(h)
    h.add_argument("--link", default="/tmp/rhw_bus", help="symlink to create for the pty")
    h.add_argument("--pose", default="stand", help="emulator start pose (keyframe)")
    h.add_argument("--duration", type=float, default=0.0, help="seconds (0 = until Ctrl-C)")
    h.add_argument("--offset-errors", action="store_true", help="keep the hidden mounting offset errors")
    h.add_argument("--report", help="write ground truth (base height, packets) as JSON")
    h.add_argument("--soc", type=float, help="battery state of charge 0..1 (default: hidden, 60-100 %%)")
    h.set_defaults(fn=cmd_hw_emulate_bus)
    h = hw.add_parser("calibrate", help="hold the robot in a named pose (torque off) and compute offsets")
    hw_args(h)
    h.add_argument("--pose", default="zero")
    h.add_argument("--write", action="store_true", help="update hardware.yaml")
    h.set_defaults(fn=cmd_hw_calibrate)
    h = hw.add_parser("log", help="run the sysid excitation on one joint and log it")
    hw_args(h)
    h.add_argument("--joint", default="shaft")
    h.add_argument("--duration", type=float, default=12.0)
    h.add_argument("-o", "--output", default="bench_log.csv")
    h.add_argument(HW_ACK, dest="ack", action="store_true")
    h.set_defaults(fn=cmd_hw_log)

    h = hw.add_parser("imu", help="read-only IMU bench check (axes, level error, gyro bias, heading drift)")
    h.add_argument("robot")
    h.add_argument("--emulate", action="store_true", help="byte-level BNO08x emulator")
    h.add_argument("--seed", type=int, default=0, help="emulator hidden-truth seed")
    h.add_argument("--duration", type=float, default=60.0, help="seconds; keep the robot still")
    h.set_defaults(fn=cmd_hw_imu)

    si = sub.add_parser("sysid", help="actuator system identification").add_subparsers(
        dest="sicmd", required=True
    )
    f = si.add_parser("fit", help="fit servo model parameters to a bench log")
    f.add_argument("robot")
    f.add_argument("log")
    f.add_argument("-o", "--output")
    f.set_defaults(fn=cmd_sysid_fit)
    f = si.add_parser("apply", help="store a hardware-identified result in catalog/sysid/")
    f.add_argument("result")
    f.set_defaults(fn=cmd_sysid_apply)
    f = si.add_parser("demo", help="end-to-end rehearsal on the emulator (no hardware)")
    f.add_argument("--seed", type=int, default=1)
    f.set_defaults(fn=cmd_sysid_demo)
    r = sub.add_parser("run", help="run a trained policy through the driver stack (emulated bus)")
    r.add_argument("robot")
    r.add_argument("policy")
    r.add_argument("--emulate", action="store_true", help="use the MuJoCo-backed bus emulator")
    r.add_argument("--port")
    r.add_argument("--seed", type=int, default=0, help="emulator hidden-truth seed (first)")
    r.add_argument("--seeds", type=int, default=1, help="number of emulated robots (seed, seed+1, ...)")
    r.add_argument("--baseline", action="store_true", help="also run the open-loop trot and apply the gate")
    r.add_argument("--record", action="store_true", help="write the gate result into the policy file")
    r.add_argument(
        "--stress-terrain",
        type=float,
        default=None,
        help="gate stress runs: rough floor relief (m); default the standard 0.025. Milder fails the gate",
    )
    r.add_argument(
        "--stress-push",
        type=float,
        default=None,
        help="gate stress runs: push kicks (m/s); default the robot's standard (rhw.terrain.standard_push). "
        "Milder fails the gate",
    )
    r.add_argument(
        "--no-stress", action="store_true", help="skip the stress runs (the gate then fails: stress_tested)"
    )
    r.add_argument("--vx", type=float, help="commanded speed (default: the robot's meta.eval_vx, else 0.15)")
    r.add_argument(
        "--yaw",
        type=float,
        default=0.0,
        help="commanded yaw rate (rad/s), --guided and hardware only: needs a turning policy whose gate turned "
        "at least this fast (the gate's own turn runs are automatic)",
    )
    r.add_argument("--duration", type=float, default=10.0)
    r.add_argument("--torque-limit", type=float, help="fraction of stall torque (default: hardware.yaml)")
    r.add_argument(
        "--guided", action="store_true", help="with --emulate: show the operator steps (one robot)"
    )
    r.add_argument("--decline", help="with --guided: the emulated operator says no at this step")
    r.add_argument(HW_ACK, dest="ack", action="store_true")
    r.set_defaults(fn=cmd_run)
    from .control.skid import COMMANDS

    dv = sub.add_parser(
        "drive", help="tracked robots: a skid-steering command through the driver stack (wheel mode)"
    )
    dv.add_argument("robot")
    dv.add_argument("--command", choices=[c[0] for c in COMMANDS], default="forward")
    dv.add_argument("--duration", type=float, default=5.0, help="s (at most 10)")
    dv.add_argument("--emulate", action="store_true", help="use the MuJoCo-backed bus emulator")
    dv.add_argument("--port")
    dv.add_argument("--seed", type=int, default=0, help="emulator hidden-truth seed (first)")
    dv.add_argument("--seeds", type=int, default=1, help="number of emulated robots")
    dv.add_argument("--torque-limit", type=float, help="fraction of stall torque (default: hardware.yaml)")
    dv.add_argument("--guided", action="store_true", help="with --emulate: show the operator steps")
    dv.add_argument("--decline", help="with --guided: the emulated operator says no at this step")
    dv.add_argument(HW_ACK, dest="ack", action="store_true")
    dv.set_defaults(fn=cmd_drive)
    rl = sub.add_parser(
        "rl", help="locomotion RL in simulation (residual on the open-loop trot)"
    ).add_subparsers(dest="rlcmd", required=True)
    for nm, fn in (("train", cmd_rl_train), ("eval", cmd_rl_eval)):
        f = rl.add_parser(nm)
        f.add_argument("robot")
        f.add_argument("--variant")
        f.add_argument("--workers", type=int, default=0)
        if nm == "train":
            f.add_argument("--algo", choices=("ars", "ppo"), default="ars")
            f.add_argument("--steps", type=int, default=2_000_000, help="PPO environment steps")
            f.add_argument("--iters", type=int, default=60, help="ARS iterations")
            f.add_argument("--directions", type=int, default=16)
            f.add_argument("--seed", type=int, default=0)
            f.add_argument(
                "--backend",
                choices=("cpu", "warp"),
                default="cpu",
                help="PPO experience: CPU workers or MuJoCo Warp",
            )
            f.add_argument("--nworld", type=int, default=4096, help="--backend warp: parallel worlds")
            f.add_argument("--device", default="cuda:0", help="--backend warp: warp device (cuda:0, cpu)")
            f.add_argument("--terrain", type=float, default=0.0, help="rough floor relief (m), rhw.terrain")
            f.add_argument("--push", type=float, default=0.0, help="push velocity kicks (m/s), rhw.terrain")
            f.add_argument(
                "--action-scale", type=float, help="rad per unit action (residual); default EnvConfig (0.25)"
            )
            f.add_argument(
                "--init-log-std", type=float, default=-1.0, help="PPO: initial exploration log std"
            )
            f.add_argument(
                "--init", help="PPO: fine-tune this policy JSON (e.g. under stronger disturbances)"
            )
            f.add_argument("-o", "--output")
        else:
            f.add_argument("policy")
            f.add_argument("--episodes", type=int, default=16)
            f.add_argument("--vx", type=float, help="default: the robot's meta.eval_vx, else 0.15")
            f.add_argument("--terrain", type=float, default=0.0, help="rough floor relief (m), rhw.terrain")
            f.add_argument("--push", type=float, default=0.0, help="push velocity kicks (m/s), rhw.terrain")
        f.add_argument(
            "--calib",
            type=float,
            default=0.0,
            help="calibration error: joint zeros off by up to this x the jig's worst-case error (gate: 1)",
        )
        f.add_argument(
            "--yaw",
            type=float,
            default=0.0,
            help="turning: yaw-rate commands uniform in [-yaw, yaw] rad/s (the policy observes the command; "
            "0 = walk straight). eval: must match the policy",
        )
        f.set_defaults(fn=fn)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
