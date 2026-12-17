# F1: small indoor quadcopter

> **Status: UNVERIFIED (L1 Sim).** Nothing has been built or flown. It flies only in simulation.
> Manufacturability, strength and safety are not guaranteed. **A spinning propeller cuts skin and eyes.**
> rhw never arms or flies a drone: a person flies it with Betaflight and a transmitter. Read the drone section of
> [SAFETY.md](../../SAFETY.md) first, and the drone laws where you fly.

![F1 flying in the browser viewer](../../docs/images/f1-viewer.png)

| | |
|---|---|
| Size | 97 × 97 × 26 mm (model), 76 mm wheelbase |
| Rotors | 4 × BETAFPV 1102 18000KV motors with Gemfan 1635 40 mm 3-blade propellers, in printed ducts |
| Flight controller | BETAFPV F4 1S 5A AIO: STM32F411, BMI270 IMU, 4-in-1 ESC (5 A, 6 A peak), ExpressLRS 2.4 GHz receiver. Firmware: Betaflight |
| Frame | One FDM PETG part (thin walls, two perimeters). Fits any bed |
| Power | BETAFPV BT2.0 450 mAh 1S LiHV battery, slid between two rails under the frame. No fuse or switch: the plug is the disconnect |
| No camera | No camera and no 5.8 GHz video transmitter (in Japan those need an amateur radio licence) |

Run `rhw build f1` and open `build/f1/report.md` for the current mass, cost and checks. About 49 g take-off
mass (CAD and catalog; weigh the real one) and $87 in parts (catalog prices, December 2026).

## Construction

- The **frame** is a square hub, two diagonal arms and a second spoke across each duct under the motor mount. The
  ducts are 0.8 mm rings around the propellers, 1 mm from the tips. The **motors** screw to the mount discs with
  3 × M1.4 each. Check the screw length against the motor's thread depth before you tighten it: a long screw
  touches the windings.
- The **flight controller** sits on four printed posts, turned 45° about z so that its corners clear the ducts.
  Set Betaflight's board alignment to match (`hardware.yaml: board_alignment_yaw_deg`) and check the sign in the
  Configurator's 3D view.
- The **battery** slides between two rails with lips under the hub and is the lowest part: the drone lands on it.
- Motor order and directions are Betaflight's default "props in" (`hardware.yaml`). FL and RR turn clockwise seen
  from above, FR and RL counter-clockwise. Check them in the Configurator's motor tab **with the propellers off**.

## Model

The motor maker publishes one point: 40.6 g of thrust at full throttle with this propeller on 1S, at 2.11 g/W.
`rhw.thrust` scales thrust with the square of the command (an assumption) and draws current at that efficiency.
That efficiency is the full-throttle one, so part-throttle current is over-estimated. The propeller's drag torque
is an assumed 0.006 N·m per N of thrust, and the spin-up time constant an assumed 30 ms.

**Battery and ground effect.** The simulation puts a rotor model between the controller and MuJoCo
(`rhw.control.fly.RotorPlant`):

- thrust scales with the square of the battery's terminal voltage at the same throttle (rpm ~ kv × voltage);
- the battery (`rhw.battery`) has an open-circuit voltage curve and an internal resistance. Both are
  **assumptions** (`catalog/aerial.yaml: sim`), not published values. The rotors draw power at the published
  efficiency, so the current rises as the voltage sags;
- near the floor each rotor gets the Cheeseman–Bennett ground-effect factor 1 / (1 − (R/4h)²). That is an
  open-rotor result, assumed for these ducts.

The controller does not see the height. It reads the battery voltage, as Betaflight does, and scales the throttle
by (V_ref/V)² (Betaflight's `vbat_sag_compensation`, modelled at 100 %). Without it, a full battery (4.1 V under
load) makes about 25 % more thrust than the reference: the take-off overshoots by 22 cm instead of 3 cm, and the
altitude integrator needs several seconds to take it back.

The design rules (`flight.*`) want:

- **thrust to weight** of at least 2 (now 3.3);
- **hover throttle**: the busiest rotor at 50 % of its thrust or less (now 30 %);
- **mass class**: under 100 g (now about 49 g). In Japan an aircraft under 100 g is not an "unmanned aircraft"
  that must be registered, but other rules still apply (SAFETY.md);
- **endurance**: 3 minutes of hover on the battery model, until 80 % of the capacity or the cell's minimum voltage
  under load (now 3.3 min, 6.0 A at 4.14 V at the start, 7.0 A at 3.50 V at the end; a real whoop flies about
  as long);
- **thrust on a low battery**: thrust-to-weight of at least 1.5 at full throttle at the end of that hover (now 2.3:
  the cell sags to 3.1 V).

The power check flags two things as warnings, on purpose. Full throttle (5.2 A per motor, derived) is above the
ESC's 5 A continuous rating and within its 6 A peak, so full throttle is for short bursts only. The battery rail
has no fuse or switch. That is normal for a 1S whoop, and the reason is written in `electrical.yaml`
(`protection_waiver`).

## Control (simulation only)

On the real drone, Betaflight stabilises it and a person flies it. In simulation, `rhw.control.fly` stands in for
both. It assumes ideal position and velocity, which a real whoop does not measure:

- position and velocity PD with an altitude PID, giving the thrust direction (tilt limited to 25°);
- attitude PD on SO(3) to that direction and the yaw reference;
- the mixer: the inverse of the rotor allocation matrix. Yaw is given up first when a rotor would leave its range.

The design rules fly the MuJoCo model (`sim.fly.*`): take-off to 1 m and hold, forward and sideways at 1 m/s,
a turn at 1.5 rad/s, ±0.5 m climbs, recovery from an 8 rad/s roll kick at hover, a landing at 0.3 m/s through
the ground effect (touchdown at most 0.5 m/s), and a 0.5 m climb on a battery at 20 %. The browser shows the
battery's voltage and charge while it flies. In the browser viewer
(`make serve`, robot "F1 · drone"), the same controller runs in JavaScript (`viewer/sim.js`, compared with Python
in `tests/test_aerial.py`). Each command starts on the floor, takes off, and hovers for 2 s first.

## Not done

- **No runtime, on purpose.** rhw does not talk to the flight controller and `rhw run f1` refuses.
- Not modelled: propeller wash on the frame, the cell's polarisation and temperature, the ducts' effect on thrust and
  ground effect, and the flight controller's own filters and PID loop.
- The battery's curve and resistance are assumptions. Log a real flight's voltage (Betaflight's blackbox) to replace
  them.
- No thrust stand measurement of the motor and propeller. Do one with a person present, the propeller guarded,
  and the motor clamped.
- The thin printed frame's strength in a crash is unknown. Real whoop frames are usually injection-moulded PP.
