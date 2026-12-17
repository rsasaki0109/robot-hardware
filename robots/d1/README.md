# D1: dragon

> **Status: UNVERIFIED (L1 Sim).** Not printed or assembled. It stands and walks only in simulation.
> Manufacturability and safety are not guaranteed. See [SAFETY.md](../../SAFETY.md).

![D1 walking in the browser viewer](../../docs/images/d1-viewer.png)

| | |
|---|---|
| Size | about 0.64 m from snout to tail tip (zero pose); Q1's 0.20 × 0.10 m chassis |
| DoF | 18: Q1's four 3-DoF legs, a 3-DoF neck (pitch, yaw, pitch) and a 3-DoF tail (yaw, pitch, yaw) |
| Actuators | Feetech STS3215 (12 V), serial bus, the same servo as the other robots |
| Structure | Q1's chassis, lid and legs, S1's servo modules, and printed neck/tail mounts, head and tail spike (PLA) |
| Compute / sensors | Raspberry Pi 5 and BNO085 IMU on the lid, as on Q1 |
| Power | 3S LiPo 1300 mAh, 15 A fuse, main switch |

Run `rhw build d1` and open `build/d1/report.md` for the current mass, cost, filament and checks.

## Construction

D1 reuses the other robots' parts rather than copying them. `robot.py` builds Q1 from Q1's own code
(`robots/q1/robot.py`, with the same parameter keys in `params.yaml`) and adds two chains of S1 modules
(`robots/s1/robot.py`). A change to Q1's legs or S1's module changes D1 too.

- The **neck mount** and **tail mount** are S1's servo housing on a flange plate. Each is screwed through
  Q1's lid with four M3 screws and nuts (the 3 mm lid is too thin for heat-set inserts). The flange stops at the
  first joint so that the next module's yoke can swing down past the housing. The lid's cable holes are left
  open through the flange, so the servo cables of the neck and tail go down into the chassis there.
- The **neck** is two S1 modules and a printed head (a hollow shell with a snout and two horns, no electronics).
  The **tail** is two S1 modules and a hollow printed spike.
- The Q1 leg rules run again on D1 as `d1.legs.*`.

Joint limits come from the interference sweep. Going further than these limits collides:

| Joint | Limit | What hits beyond it |
|---|---|---|
| `neck1` (raises the neck) | 1.2 up, 0.4 down | at 0.6 down, its module hits the chassis |
| `neck2` (neck yaw) | ±1.0 | at ±1.3 with the neck lowered, the head hits a front leg |
| `neck3` (head pitch) | ±1.5 | no collision found |
| `tail2` (tail pitch) | 1.0 up, 0.4 down | at 0.7 down with the tail swung ±1.3, it hits a rear thigh |
| `tail1`, `tail3` (tail yaw) | ±1.0 | see `tail2` |

In the stand pose, `neck1` raises the neck by 0.6 rad and `neck3` levels the head again.

## Walking (simulation only)

D1 uses Q1's open-loop trot. The neck and tail hold their stand pose. D1 is 0.6 kg heavier than Q1 on the
same legs (1.88 kg).

Under the runtime's torque limit (`hardware.yaml`: 0.6 of the servo's maximum), as the browser viewer runs it,
the trot falls at 0.15 m/s. Up to 0.1 m/s it keeps its feet for every turn command
(`tests/test_dragon.py`). So the viewer offers speeds up to 0.1 m/s (`meta.walk_max_vx`), and the `sim.walk` check
runs at 0.1 m/s. The rear knee servos touch their stall torque for moments while walking (`act.walk_saturation`
warns).

## Not done

- No calibration pose or jig for the neck and tail, so there is no RL policy, emulator gate or `rhw run` (it
  refuses).
- No neck or tail motion while walking (for example, a tail swing to balance the trot).
- The cable routing along the neck and tail and a cover over the deck electronics are not designed.
