# SSAeroLib

Python aerodynamic analysis library. Feature-complete and validated.

## How SSAeroLib works

SSAeroLib is a pure-Python aero engine: geometry in, coefficients out, one flight state at a time. A typical call looks like this:

1. **Build the model** - either by hand from a list of `Part`s
   (nose cones, body tubes, transitions/boattails, fins,
   protuberances, rail guides, launch lugs/shoes) or by loading a
   RASAero II `.CDX1` file with `load_ras()`
2. **Set the state** - `model.set_alpha(deg)` (angle of attack) and
   `model.compute(mach, altitude_ft)`. The altitude feeds a US 1962
   standard atmosphere model (density, viscosity -> Reynolds number).
3. **The engine dispatches by Mach regime**:
   - *subsonic (M <= 0.9)*: potential-flow (modified Barrowman)
     per-part CN/CP plus skin-friction drag (laminar/turbulent
     transition and a surface-roughness Re clamp), base drag,
     protuberance and fin contributions, optionally the
     viscous-crossflow branch at high AoA;
   - *supersonic (M >= 1.05)*: per-part wave drag and linear theory,
     fin LE wave drag (with the supersonic latch), shock-attachment
     and base drag, modified Newtonian theory with the linear-theory
     swap, and an unconditional crossflow term;
   - *transonic (0.9 < M < 1.05)*: blends fresh M 0.9 and M 1.05
     snapshot runs at the requested altitude, including the
     three-branch drag-peak model.
4. **Aggregate** - per-part CN, CP and drag sums are combined and
   rotated through AoA into CD / CA / CL, in power-on and power-off
   variants (power-on base drag scales with the nozzle exit
   diameter), and returned as an `AeroResult` (CD, CL, CN, CP in
   inches, CNa(0-4), Reynolds number, ...).

The model is stateful (alpha persists across computes) and safe to call at every integration step of your own flight sim. It is NOT thread-safe: set_alpha()/compute() on one instance from two threads race - serialize access.

## Launch-site conditions
```python
model.set_launch_site(altitude_ft=4500, pressure_inhg=28.2)
model.set_site_temperature(71.6)     # deg F
r = model.compute(1.5, 1000.0)
```

Behavior matches RASAero II.

## Differences from RASAero II

- **Library, not an app.** SSAeroLib
  exposes the same math as a Python API (`load_ras` / `compute`) with
  no UI, no plotting and no file-format friction. It is meant to be
  used in flight-sim / avionics tooling. Trajectory integration, 
  mass properties, and CG are your sim's job.
- **float64.** SSAeroLib computes in Python floats, so expect
  ~1e-7 agreement rather than bit-identical output.

## Installation

Python 3.9+, no third-party dependencies.

```
pip install .          # or: pip install -e .  for development
```

Installs the `ss_aero_lib` package plus the `rasaero-validate` command (console front end: `src/ss_aero_lib/cli.py`, harness in `validate.py`). The package version is exposed as `ss_aero_lib.__version__`, which `pyproject.toml` reads, so it is defined once.

## Layout

- `src/ss_aero_lib/` - the package
  - `atmosphere.py` - US 1962 standard atmosphere, launch-site aware
  - `parts.py` - rocket part model
  - `propulsion.py` - standard `.eng` motor curves, mass profiles,
    clustered thrust and axial mass properties
  - `results.py` - result struct
  - `subsonic.py` - per-part subsonic body methods (CN, CP, wetted, Cf)
  - `fins.py` - fin methods (preprocessing, Cf, drag, CN, CP)
  - `supersonic.py` - supersonic methods (wave drag, fin supersonic
    drag/CN/CP, Newtonian theory, boattail wave drag)
  - `aero.py` - aero engine (`RocketModel`)
  - `loader.py` - .ras document -> model loader (readers, stage
    split, options, nozzle, fin LE/TE dia derivation)
  - `ork.py` - OpenRocket .ork loader (zip or plain XML -> RocketModel)
  - `si.py` - SI facade (PartSI/FinSetSI/RocketModelSI/AeroResultSI)
  - `flutter.py` - fin flutter analysis (NACA TN 4197 / Bennett)
  - `validate.py` - comparison against tables exported from RASAero II
  - `cli.py` - console front end (`rasaero-validate`)
- `tests/` - unit tests
- `examples/` - replay examples, one subfolder per design: design file,
  RASAero II flight-sim reference CSV, and optional `example.json` (see
  `run-example.py`)
- `run-example.py` - the replay runner: every example vs its reference CSV;
  `--check` uses per-metric `atol + rtol * abs(reference)` limits and
  allows a configured number of out-of-tolerance rows per metric

## Usage

```python
from ss_aero_lib import RocketModel, Part, FinSet

parts = [
    Part(kind="NoseCone", length=12.0, dia_front=3.0, dia_rear=0.0,
         nose_shape="Tangent Ogive"),      # dia_front = BASE dia
    Part(kind="BodyTube", x_station=12.0, length=60.0,
         dia_front=3.0, dia_rear=3.0),
    Part(kind="Fins", x_station=42.0, length=6.0,
         dia_rear=3.0, dia_front=3.0,     # LE dia / TE dia
         fins=FinSet(count=4, root_chord=6.0, tip_chord=6.0,
                     sweep_dist=0.0, span=3.0,
                     cross_section="Double Wedge",
                     fx1=1.5, fx3=1.5, thickness=0.25)),
]
model = RocketModel(parts)
model.set_alpha(2.0)          # degrees
r = model.compute(1.5)        # Mach 1.5, sea level
print(r.cd, r.cn, r.cp)       # CD, CN, CP (inches)
```

Diameter conventions (same as the .ras loader): for NoseCone
parts `dia_front` is the base diameter (`dia_rear` stays 0); for Fins
`dia_rear` is the LE diameter and `dia_front` the TE diameter; for
Expansion/Reducer/BoatTail parts `dia_front` is the front (upstream)
diameter and `dia_rear` the rear one.

## Propulsion and mass properties

`ss_aero_lib.propulsion` is separate from the aerodynamic `RocketModel`.
It parses standard RASP `.eng` thrust files in SI units, evaluates
multiple motor instances (including ignition offsets), and aggregates
thrust, mass, and axial CG. For standard thrust curves, propellant
depletion is apportioned by cumulative impulse, an approximation that
assumes a constant effective exhaust velocity:

```python
from ss_aero_lib import (
    MotorInstance, PropulsionSystem, load_eng,
)

motor = load_eng("motor.eng")
system = PropulsionSystem([
    MotorInstance(motor, x_m=1.4),
    MotorInstance(motor, x_m=1.4, ignition_s=0.5),
])
state = system.state_at(1.0)   # time in seconds
print(state.thrust_n, state.mass_kg, state.cg_x_m)
```

Mass-only components, such as tanks, use a caller-supplied propellant
mass curve; curve masses and positions are in kg and meters. The
component's dry mass remains after propellant depletion:

```python
from ss_aero_lib import MassComponent, PropellantPoint, PropulsionSystem

tank = MassComponent(
    dry_mass_kg=0.8, x_m=1.2,
    propellant_curve=(PropellantPoint(0.0, 4.0),
                      PropellantPoint(8.0, 0.0)),
)
state = PropulsionSystem(mass_components=[tank]).state_at(4.0)
```

The library provides point-mass axial CG only. Vehicle layout,
liquid-feed/combustion behavior, lateral CG motion, inertia tensors,
and trajectory integration remain the consumer's responsibility.
Zero-impulse `.eng` files with propellant are rejected; represent a
tank with `MassComponent` and an explicit mass curve instead.

## SI units

The engine itself uses imperial units. For SI consumers, `ss_aero_lib.si` is a facade that converts at the API boundary - the engine is untouched:

```python
from ss_aero_lib.si import PartSI, FinSetSI, RocketModelSI, compute_si

parts = [
    PartSI(kind="NoseCone", length=0.3048, dia_front=0.0762,
           nose_shape="Tangent Ogive"),     # dia_front = BASE dia (m)
    PartSI(kind="BodyTube", x_station=0.3048, length=1.524,
           dia_front=0.0762, dia_rear=0.0762),
    PartSI(kind="Fins", x_station=1.0668, length=0.1524,
           dia_rear=0.0762, dia_front=0.0762,   # LE dia / TE dia (m)
           fins=FinSetSI(count=4, root_chord=0.1524, tip_chord=0.1524,
                         span=0.0762, cross_section="Double Wedge",
                         fx1=0.0381, fx3=0.0381, thickness=0.00635)),
]
model = RocketModelSI(parts)
model.set_alpha(2.0)
r = model.compute(1.5, 1000.0)     # Mach 1.5 at 1000 m
print(r.cd, r.cp)                 # CP in meters from the nose tip
```

`PartSI` / `FinSetSI` mirror `Part` / `FinSet` field by field in
meters (same diameter conventions; areas in m^2). `RocketModelSI`
rejects plain imperial `Part`s, because silent unit mixing is the
failure this layer exists to prevent. SI-typed
knobs: `roughness_m`, `boattail_rear_dia_m`, `mach_alt_table_m`.
Altitude is meters (`None`/negative = sea level, the engine's
sentinel); `AeroResultSI` returns `cp` / `cp_0_4` in meters,
everything else is dimensionless.

For models loaded from a .ras file (imperial by definition):

```python
from ss_aero_lib import load_ras
from ss_aero_lib.si import compute_si
r = compute_si(load_ras("rocket.ras"), 1.5, 1000.0)   # cp in meters
```

## Fin flutter

`ss_aero_lib.flutter` predicts the flutter onset velocity of
a thin trapezoidal fin by the method of NACA Technical Note 4197
(Martin, 1958), as published for amateur rocketry by John K. Bennett:

```python
from ss_aero_lib import RocketModel, fin_flutter

results = fin_flutter(model, shear_modulus_gpa=3.10, altitude_ft=0.0)
for r in results:
    print(r.part_index, r.geometry.epsilon, r.mach, r.velocity_ft)
```

`fin_flutter(model, shear_modulus_gpa, altitude_ft=0)` evaluates the
model's atmosphere (launch-site aware - `set_launch_site` /
`set_site_temperature` first) at the altitude above the site and
returns one `FinFlutterResult` per `kind="Fins"` part: the planform
metrics (`FinGeometry`: AR, taper, thickness ratio, epsilon), the
flutter onset Mach and velocity (`ft/s`, = Mach * speed of sound).
The shear modulus is a material property in GPa (Bennett's table is
in `ss_aero_lib.flutter.MATERIALS`: balsa 0.10 ... aluminum 26.9).
Delta fins (epsilon <= 0, the quarter chord at or ahead of the
planform centroid) are flutter-resistant by geometry: `mach` /
`velocity_ft` are None. Degenerate fin parts (no chord) are skipped. 
The margin against your sim's maximum velocity (guidelines: Vf/Vmax > 1.5 safe, 
1.2-1.5 marginal, < 1.0 flutter predicted) is the consumer's job. 

## Loading OpenRocket .ork files

`load_ork` builds the same RocketModel from an OpenRocket design.

```python
from ss_aero_lib import load_ork

model = load_ork("rocket.ork")        # stage 0 (sustainer)
r = model.compute(1.5)                # or compute_si(...) from ss_aero_lib.si
```

Unlike a `.ras` document, an .ork has no nozzle exit diameter, so
power-on base drag defaults to the full base area. Pass it explicitly in inches:

```python
model = load_ork("rocket.ork", nozzle_exit_dia=2.4)
```

`load_design(source, stage=0, launch_site=False, nozzle_exit_dia=None)`
accepts and takes the same consumer overrides for any supported format - it is the intended entry point for GUI/CLI consumers. 

```python
from ss_aero_lib import load_design

model = load_design(path)             # .ras, .CDX1 or .ork, auto-detected
```

Mapping (full list in `src/ss_aero_lib/ork.py`):

- Nose cones and body tubes map directly; adjacent equal-diameter tubes
  merge into one part.
- Transitions become Expansion/Reducer; their shape is approximated as
  conical.
- Freeform fin sets are fitted to a trapezoid.
- Launch lugs become LaunchLug; rail buttons become an approximate
  RailGuide.
- Mass components and internal parts are skipped (mass is your sim's
  job).
- Pods, boosters and tube fins are skipped with a warning.
- Fin LE/TE body diameters follow the same fin dia pass the .ras loader
  runs (loader.py): interpolated on the mount transition's taper and
  extrapolated for fin overhangs.
- The nose cone's finish maps to a surface roughness.
- Every non-fatal mapping decision is collected in
  `model.ork_warnings`.

Covered by `tests/test_ork.py`, which builds OpenRocket documents in
memory (plain XML and zip containers) and asserts the part mapping, the
mapping warnings and a full compute.

## Loading .ras files

```python
from ss_aero_lib import load_ras

model = load_ras("rocket.ras")        # stage 0 (sustainer) by default
model = load_ras("rocket.ras", 1)     # first booster stage
r = model.compute(1.5)                 # Mach 1.5, sea level
```

The loader:

- Wires the design options: surface finish roughness, Modified
  Barrowman -> `viscous_crossflow`, and Turbulence -> forced turbulent.
- Sets the stage nozzle exit diameter as the base-drag scale, using the
  first Simulation record.
- Loads the Mach/Altitude table.
- Part mapping: BoatTail loads as a Reducer; Transition front < rear
  loads as an Expansion; an absent FrontDiameter loads as 0; booster
  fin parts are added unconditionally and last.
- Derives fin LE/TE before every run.

## Validation

Export an Aero Data Table from RASAero II's Aero Plots screen as CSV 
(see `src/ss_aero_lib/validate.py`) and compare per-Mach/Alpha rows:

```
rasaero-validate reference.csv design.ras|.ork [stage]
```
