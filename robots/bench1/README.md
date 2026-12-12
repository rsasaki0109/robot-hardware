# bench1: 1-DoF actuator test stand

> **Status: UNVERIFIED.** It has not been printed yet.

A pendulum that identifies actuator models for sim2real. The servo sits at a table edge with its shaft
horizontal. A printed arm carries a known load: an M12 bolt plus nuts, weighed.

- Model and procedure: [docs/bringup.md](../../docs/bringup.md)
- Parts: about $56 (servo, adapter, PSU, clamp, nuts). Printing takes about 2 h (PETG).
- The `hold` pose (arm horizontal) is the worst-case gravity load. The pipeline checks the continuous-torque
  margin and the steady-state error in that pose.
- To swap the actuator: `rhw build bench1 --set actuator=dynamixel_xl430_w250`.

Known gaps:
- Servo mounting holes are not modelled. The servo sits in a cradle and is held by a strap through the slots.
- Clamp pad geometry is not modelled. The plate is clamped directly.
