"""Motor curves and point-mass propulsion aggregation.

The .eng reader uses SI units at its public boundary. For standard
thrust motors, propellant depletion is proportional to cumulative
impulse; mass-only components use an explicit propellant-mass curve.
"""

import io
import math
from dataclasses import dataclass
from os import PathLike
from typing import Optional, Sequence, Tuple, Union


@dataclass(frozen=True)
class ThrustPoint:
    time_s: float
    thrust_n: float


@dataclass(frozen=True)
class PropellantPoint:
    time_s: float
    mass_kg: float


def _validate_time(time_s: float) -> None:
    if not math.isfinite(time_s):
        raise ValueError("time_s must be finite")


def _validate_points(points: tuple, value_name: str) -> None:
    previous_time = None
    expected_type = (ThrustPoint if value_name == "thrust_n"
                     else PropellantPoint)
    for point in points:
        if not isinstance(point, expected_type):
            raise TypeError("curve must contain %s values"
                            % expected_type.__name__)
        if not math.isfinite(point.time_s) or point.time_s < 0.0:
            raise ValueError("curve times must be finite and non-negative")
        value = getattr(point, value_name)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("curve %s values must be finite and non-negative"
                             % value_name)
        if previous_time is not None and point.time_s <= previous_time:
            raise ValueError("curve times must be strictly increasing")
        previous_time = point.time_s


def _impulse_to(points: Tuple[ThrustPoint, ...], time_s: float) -> float:
    """Trapezoid-integrated impulse up to time_s."""
    if not points or time_s <= points[0].time_s:
        return 0.0
    impulse = 0.0
    for left, right in zip(points, points[1:]):
        if time_s >= right.time_s:
            dt = right.time_s - left.time_s
        elif time_s > left.time_s:
            dt = time_s - left.time_s
        else:
            break
        slope = (right.thrust_n - left.thrust_n) / (
            right.time_s - left.time_s)
        impulse += left.thrust_n * dt + 0.5 * slope * dt * dt
        if time_s < right.time_s:
            break
    return impulse


def _value_at(points: tuple, time_s: float, value_name: str,
              after_value: float = 0.0) -> float:
    if not points or time_s < points[0].time_s:
        return 0.0
    if time_s > points[-1].time_s:
        return after_value
    for left, right in zip(points, points[1:]):
        if time_s <= right.time_s:
            fraction = ((time_s - left.time_s)
                        / (right.time_s - left.time_s))
            return (getattr(left, value_name)
                    + fraction * (getattr(right, value_name)
                                  - getattr(left, value_name)))
    return getattr(points[-1], value_name)


@dataclass(frozen=True)
class EngineDefinition:
    """A motor's thrust curve and mass properties, expressed in SI units."""

    name: str
    diameter_m: float
    length_m: float
    propellant_mass_kg: float
    total_mass_kg: float
    thrust_curve: Tuple[ThrustPoint, ...]
    delays: str = ""
    manufacturer: str = ""

    def __post_init__(self) -> None:
        for field_name in ("diameter_m", "length_m", "propellant_mass_kg",
                           "total_mass_kg"):
            value = getattr(self, field_name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError("%s must be finite and non-negative"
                                 % field_name)
        if self.propellant_mass_kg > self.total_mass_kg:
            raise ValueError("propellant mass cannot exceed total mass")
        points = tuple(self.thrust_curve)
        object.__setattr__(self, "thrust_curve", points)
        if len(points) < 2:
            raise ValueError("thrust curve must contain at least two points")
        _validate_points(points, "thrust_n")
        if self.propellant_mass_kg and self.total_impulse_n_s <= 0.0:
            raise ValueError(
                "a motor with propellant mass needs positive total impulse; "
                "use MassComponent with a mass curve for a tank")

    @property
    def dry_mass_kg(self) -> float:
        return self.total_mass_kg - self.propellant_mass_kg

    @property
    def total_impulse_n_s(self) -> float:
        return _impulse_to(self.thrust_curve, math.inf)

    @property
    def burn_time_s(self) -> float:
        return self.thrust_curve[-1].time_s

    def thrust_at(self, time_s: float) -> float:
        """Return thrust in newtons; zero outside the curve."""
        _validate_time(time_s)
        return _value_at(self.thrust_curve, time_s, "thrust_n")

    def propellant_mass_at(self, time_s: float) -> float:
        """Return remaining propellant, apportioned by cumulative impulse."""
        _validate_time(time_s)
        if time_s <= self.thrust_curve[0].time_s:
            return self.propellant_mass_kg
        if time_s >= self.burn_time_s:
            return 0.0
        consumed_fraction = (_impulse_to(self.thrust_curve, time_s)
                             / self.total_impulse_n_s)
        return self.propellant_mass_kg * (1.0 - consumed_fraction)


def _validate_mass_curve(points: Tuple[PropellantPoint, ...]) -> None:
    _validate_points(points, "mass_kg")
    if points and len(points) < 2:
        raise ValueError("a propellant mass curve needs at least two points")


@dataclass(frozen=True)
class MotorInstance:
    """One installed motor, located at axial x_m and ignited at ignition_s."""

    engine: EngineDefinition
    x_m: float
    ignition_s: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.engine, EngineDefinition):
            raise TypeError("engine must be an EngineDefinition")
        if not math.isfinite(self.x_m):
            raise ValueError("motor x_m must be finite")
        if not math.isfinite(self.ignition_s) or self.ignition_s < 0.0:
            raise ValueError("motor ignition_s must be finite and non-negative")


@dataclass(frozen=True)
class MassComponent:
    """A dry point mass plus a time-varying propellant mass profile.

    Curve times are relative to start_s. Before the profile starts its
    first mass is retained; after the last sample propellant is depleted.
    """

    dry_mass_kg: float
    x_m: float
    propellant_curve: Tuple[PropellantPoint, ...] = ()
    start_s: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.dry_mass_kg) or self.dry_mass_kg < 0.0:
            raise ValueError("dry_mass_kg must be finite and non-negative")
        if not math.isfinite(self.x_m):
            raise ValueError("component x_m must be finite")
        if not math.isfinite(self.start_s) or self.start_s < 0.0:
            raise ValueError("component start_s must be finite and non-negative")
        points = tuple(self.propellant_curve)
        object.__setattr__(self, "propellant_curve", points)
        _validate_mass_curve(points)

    def propellant_mass_at(self, time_s: float) -> float:
        _validate_time(time_s)
        if not self.propellant_curve:
            return 0.0
        relative_time = time_s - self.start_s
        if relative_time < self.propellant_curve[0].time_s:
            return self.propellant_curve[0].mass_kg
        return _value_at(self.propellant_curve, relative_time, "mass_kg")


@dataclass(frozen=True)
class PropulsionState:
    time_s: float
    thrust_n: float
    mass_kg: float
    cg_x_m: Optional[float]


class PropulsionSystem:
    """Aggregate thrust, vehicle mass, and axial CG at a simulation time."""

    def __init__(self, motors: Sequence[MotorInstance] = (),
                 mass_components: Sequence[MassComponent] = ()) -> None:
        self.motors: Tuple[MotorInstance, ...] = tuple(motors)
        self.mass_components: Tuple[MassComponent, ...] = tuple(mass_components)
        if not all(isinstance(motor, MotorInstance) for motor in self.motors):
            raise TypeError("motors must contain MotorInstance values")
        if not all(isinstance(component, MassComponent)
                   for component in self.mass_components):
            raise TypeError(
                "mass_components must contain MassComponent values")

    def state_at(self, time_s: float) -> PropulsionState:
        """Return aggregate thrust (N), mass (kg), and axial CG (m)."""
        if not math.isfinite(time_s) or time_s < 0.0:
            raise ValueError("time_s must be finite and non-negative")
        thrust = 0.0
        mass = 0.0
        moment = 0.0
        for motor in self.motors:
            motor_time = time_s - motor.ignition_s
            motor_mass = (motor.engine.dry_mass_kg
                          + motor.engine.propellant_mass_at(motor_time))
            thrust += motor.engine.thrust_at(motor_time)
            mass += motor_mass
            moment += motor_mass * motor.x_m
        for component in self.mass_components:
            component_mass = (component.dry_mass_kg
                              + component.propellant_mass_at(time_s))
            mass += component_mass
            moment += component_mass * component.x_m
        cg_x = moment / mass if mass > 0.0 else None
        return PropulsionState(time_s, thrust, mass, cg_x)


def load_eng(source: Union[str, PathLike]) -> EngineDefinition:
    """Load a standard RASP .eng file from a path."""
    with open(source, "rb") as stream:
        return load_eng_bytes(stream.read())


def load_eng_string(text: str) -> EngineDefinition:
    """Load a standard RASP .eng file from text."""
    return load_eng_bytes(text.encode("utf-8"))


def load_eng_bytes(data: bytes) -> EngineDefinition:
    """Parse a standard RASP .eng file; returned dimensions/masses are SI."""
    text = data.decode("utf-8-sig")
    rows = []
    for line_number, raw_line in enumerate(io.StringIO(text), 1):
        line = raw_line.split(";", 1)[0].strip()
        if line:
            rows.append((line_number, line.split()))
    if not rows:
        raise ValueError("empty .eng file")
    header_line, header = rows[0]
    if len(header) < 6:
        raise ValueError(".eng header on line %d needs at least 6 fields"
                         % header_line)
    try:
        diameter_mm = float(header[1])
        length_mm = float(header[2])
        propellant_g = float(header[4])
        total_g = float(header[5])
    except ValueError as exc:
        raise ValueError(".eng header on line %d has invalid numeric fields"
                         % header_line) from exc
    points = []
    for line_number, fields in rows[1:]:
        if len(fields) < 2:
            raise ValueError(".eng data on line %d needs time and thrust"
                             % line_number)
        try:
            points.append(ThrustPoint(float(fields[0]), float(fields[1])))
        except ValueError as exc:
            raise ValueError(".eng data on line %d is not numeric"
                             % line_number) from exc
    return EngineDefinition(
        name=header[0],
        diameter_m=diameter_mm / 1000.0,
        length_m=length_mm / 1000.0,
        propellant_mass_kg=propellant_g / 1000.0,
        total_mass_kg=total_g / 1000.0,
        thrust_curve=tuple(points),
        delays=header[3],
        manufacturer=" ".join(header[6:]),
    )
