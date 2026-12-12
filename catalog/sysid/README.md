# Identified actuator models

`rhw sysid apply <result.yaml>` writes `<actuator_id>.yaml` here. When `provenance.source` is
`hardware`, the catalog loader overrides that actuator's `sim:` gains with the identified values, and
every MJCF/URDF/Isaac Lab export picks them up. Emulator results are never applied.

Each file must state its provenance: bench, log hash, date, and fit quality. Commit the raw log
alongside it, under `logs/` in the same pull request.

No hardware-identified model exists yet.
