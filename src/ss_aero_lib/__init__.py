"""
Aerodynamic analysis engine for use in flight simulation / avionics tooling.

Units: inches for geometry, feet for altitude,
slugs/ft^3 for density, ft/s for speed of sound.
"""

from .aero import RocketModel
from .atmosphere import Atmosphere
from .flutter import (
    FinFlutterResult,
    FinGeometry,
    fin_flutter,
    fin_geometry,
    flutter_mach,
)
from .loader import load_design, load_ras, load_ras_string
from .mass import MassItem
from .ork import load_ork, load_ork_string
from .parts import FinSet, Part
from .propulsion import (
    EngineDefinition,
    MassComponent,
    MotorInstance,
    PropellantPoint,
    PropulsionState,
    PropulsionSystem,
    ThrustPoint,
    load_eng,
    load_eng_bytes,
    load_eng_string,
)
from .results import AeroResult

__version__ = "1.0.0"

__all__ = [
    "AeroResult",
    "Atmosphere",
    "EngineDefinition",
    "FinFlutterResult",
    "FinGeometry",
    "FinSet",
    "MassComponent",
    "MassItem",
    "MotorInstance",
    "Part",
    "PropellantPoint",
    "PropulsionState",
    "PropulsionSystem",
    "RocketModel",
    "ThrustPoint",
    "fin_flutter",
    "fin_geometry",
    "flutter_mach",
    "load_design",
    "load_eng",
    "load_eng_bytes",
    "load_eng_string",
    "load_ork",
    "load_ork_string",
    "load_ras",
    "load_ras_string",
]
