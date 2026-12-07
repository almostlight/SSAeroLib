# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-07

### Added

- Aero engine (`RocketModel`) dispatching by Mach regime: subsonic
  potential-flow (modified Barrowman) per-part CN/CP plus skin-friction,
  base and protuberance drag; supersonic wave drag, linear theory and
  modified Newtonian theory; transonic blending of fresh M 0.9 and
  M 1.05 snapshot runs with the three-branch drag peak.
- Part model (nose cones, body tubes, transitions/boattails, fins,
  protuberances, rail guides, launch lugs/shoes) and `AeroResult`.
- US 1962 standard atmosphere with launch-site elevation, pressure and
  temperature correction.
- RASAero II `.ras`/`.CDX1` loader (`load_ras`, `load_ras_string`,
  `load_design`) and OpenRocket `.ork` loader (`load_ork`,
  `load_ork_string`, `load_ork_bytes`).
- Standard `.eng` motor curves, propellant mass profiles, clustered
  thrust and axial mass properties (`load_eng`, `load_eng_string`,
  `load_eng_bytes`).
- Fin flutter analysis (NACA TN 4197 / Bennett) and an SI facade.
- `rasaero-validate` console front end and the `run-example.py` replay
  runner, which checks CD/CL/CP against reference CSVs with per-metric
  `atol + rtol * abs(reference)` tolerances and an exceedance budget.

### Changed

- Package metadata: SPDX `license = "GPL-3.0-only"` with
  `license-files` (PEP 639) instead of the deprecated `license` table,
  build requirement raised to `setuptools>=77`, project URLs added, and
  the version now sourced from `ss_aero_lib.__version__` instead of
  being duplicated in `pyproject.toml`.
- Python floor raised to 3.9: PEP 639 metadata needs `setuptools>=77`,
  which no longer builds on 3.8.

[Unreleased]: https://github.com/almostlight/SSAeroLib/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/almostlight/SSAeroLib/releases/tag/v1.0.0
