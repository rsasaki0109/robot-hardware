# U1: underwater ROV

> **Status: UNVERIFIED (L1 Sim).** Nothing has been built or put in water. It swims only in simulation.
> Manufacturability, **watertightness** and safety are not guaranteed: none of them can be checked in simulation.
> See [SAFETY.md](../../SAFETY.md).

![U1 swimming in the browser viewer](../../docs/images/u1-viewer.png)

| | |
|---|---|
| Size | 0.47 × 0.37 × 0.24 m over the thrusters (model) |
| Thrusters | 4 × Blue Robotics T200 with BESC30 ESCs: two horizontal (surge, yaw), two vertical (heave, roll) |
| Hull | Blue Robotics 4" locking-series enclosure: 400 mm cast acrylic tube, aluminium O-ring flanges, polycarbonate dome at the front, aluminium end cap with 10 M10 holes at the rear |
| Frame | FDM PETG: two cradle rings, two side plates with the thruster pads, a skid plate. Every part fits a 220 mm build volume |
| Trim | 2 blocks of R-3318 buoyancy foam on top of the hull, 7 × 200 g stainless ballast weights on the skid |
| Compute / sensors | Raspberry Pi 5, BNO085 IMU, Bar02 pressure (depth) sensor on the end cap, PCA9685 PWM board for the ESCs |
| Power | Blue Robotics 4S 18 Ah Li-ion pack inside the hull, 40 A fuse, XT90 loop key |

Run `rhw build u1` and open `build/u1/report.md` for the current mass, cost, filament and checks. About 6.9 kg and
$2,600 in parts (catalog prices, December 2026; the thrusters are $960 of it).

## Construction

- The **hull** is one sealed tube along x. Everything that must stay dry is inside: the battery lies on the
  bottom of the tube in the front half, and a printed tray in the rear half carries the computer, the IMU, the
  5 V buck, the PWM board, the four ESCs, the fuse and the loop key. The tray slides in; how it is held to the
  rear flange is **not designed** yet.
- The **end cap** has 10 M10 holes: four WetLink penetrators for the thruster cables, the vent plug, the Bar02
  depth sensor, and four blank plugs. The penetrator seal size must match the thruster cable's diameter (measure it).
- The **frame** is two yz cradle rings that slide over the tube before the flanges go on, two side plates
  (heat-set inserts in the cradles' edges) and a skid plate screwed up into the side plates and the cradles.
- Each **thruster** screws to a pad on a side plate with four M3x16 stainless screws into the duct's side mount.
  The pad's face is assumed to meet the duct at its outer radius (check against the T200 drawing). Use a
  counter-rotating propeller on one thruster of each pair so that their reaction torques cancel (`hardware.yaml`).
- The **foam blocks** sit across the top of the hull between the cradles. The **ballast weights** sit on the skid.
  Neither one's fixing is designed yet (straps or screws through the parts' own holes).

## Hydrostatics

`rhw.hydro.hydrostatics` sums what displaces water:

- the sealed hull (outer volume of the tube, flanges and end cap, plus the dome);
- the printed plastic itself (assumption: the infill floods);
- every part with a published "weight in water": thrusters, foam, ballast.

Masses come from the catalog and the CAD. The design rules (`hydro.*`) want:

- **trim**: net buoyancy of +0.5 to +5 % of the weight, so that it floats up if the power fails (now +1.1 %,
  0.7 N);
- **stability**: the centre of buoyancy at least 10 mm above the centre of gravity (now 18.7 mm, so it rights
  itself; `sim.swim.righting` releases it on its side with the thrusters off);
- **trim angle**: level at rest within 5° (the foam, the ballast and the battery position were placed for this);
- **thrust tilt**: under 10° of static tilt from the largest commanded thrust;
- **depth**: the shallowest published rating of the parts. That is the Bar02 sensor, 10 m. The acrylic tube is
  rated to 60 m, for short submersions only.

A real vehicle is always trimmed in the water. Expect to move or change ballast and foam.

## Control (simulation only)

Pitch and sway are not actuated. `rhw.control.swim` uses only what the sensors in the BOM measure:

- **surge**: open-loop thrust (there is no velocity sensor);
- **yaw rate**: PI on the gyro;
- **depth**: PID on the pressure sensor;
- **roll**: PD on the IMU.

The commanded wrench is shared among the thrusters through the allocation matrix. The thrust is limited to 50 % of
full throttle (`hardware.yaml: safety.thrust_limit`) and rate-limited.

MuJoCo models the water as still and fresh:

- drag comes from its ellipsoid fluid model on each collision shape;
- buoyancy is a force at the centre of buoyancy that fades out as the hull crosses the surface.

**Speed limit.** Pitch is held only by the righting moment, which is small (1.3 N·m/rad). Above about 0.5 m/s the
hull's pitching moment in the flow is larger, and the model pitches over. Full surge therefore uses 25 % of the allowed
thrust (`params.yaml: swim.surge_max`). This gives about 0.40 m/s forward with 6° of pitch. At 30 % the pitch is
already 13°. Fins at the rear or a larger BG would raise the limit.

The design rules swim the MuJoCo model (`sim.swim.*`): forward and back, a turn at 0.5 rad/s, ±0.2 m depth steps,
a 10 s hover, and righting from 90° of roll. In the browser viewer (`make serve`, robot "U1 · ROV") the same
controller runs in JavaScript (`viewer/sim.js`, compared with Python in `tests/test_underwater.py`).

## Not done

- **No tether.** Radio does not work underwater, so a pilot needs a tether (for example a Fathom-X or
  Ethernet over a twisted pair through a penetrator). Until then there is nothing to command it from.
- **No runtime.** There is no PWM driver for the PCA9685/ESC path, no emulator and no ros2_control plugin.
  `rhw run u1` refuses.
- No camera behind the dome, no lights.
- The tray retention, the foam and ballast fixing and the cable routing inside the hull are not designed.
- Leak detection is missing. Add a leak sensor and a vacuum test of the hull (the vent plug is for that) before any dive.
- The fluid model is an approximation. Its drag, added mass and pitching moments are not measured for this shape,
  and the thrusters' wake on the frame is not modelled.
- The Bar02 sensor must dry for at least 2 hours after 24 hours in water (manufacturer's note).
