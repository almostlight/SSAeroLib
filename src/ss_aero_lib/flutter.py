"""Fin flutter analysis (ss_aero_lib.flutter).

The flutter onset velocity uses the method of NACA Technical Note
4197 (Dennis Martin, 1958) as published for amateur rocketry by
John K. Bennett (Apogee Peak of Flight #291/#615/#617): a thin
trapezoidal fin modelled as a clamped-root, free-tip plate,

    Vf = a * sqrt(GE / Term)
    Term = DN * AR^3 * ((lambda+1)/2) * (P/P0) / (tr^3 * (AR+2))
    DN = 24 * epsilon * gamma * P0 / pi

with

    AR      aspect ratio = span^2 / planform area
    lambda  taper ratio = tip chord / root chord
    tr      thickness ratio = fin thickness / root chord
    epsilon chordwise centroid offset = Cx/CR - 0.25 (Cx = the
            planform centroid's distance from the root leading edge)
    GE      the fin material's shear modulus
    P, a    static pressure and speed of sound at the evaluation
            altitude (the model's Atmosphere, launch-site aware)

Delta fins (epsilon <= 0, the quarter chord at or ahead of the
planform centroid) are flutter-resistant by geometry: the formula
is inapplicable and no velocity is reported.

Guidelines (APEX / Bennett): a Vf / max-flight-velocity ratio above
1.5 is safe, 1.2-1.5 marginal, below 1.0 flutter is predicted. The
margin is the consumer's job (SSAeroLib has no trajectory sim).

Units: imperial, like the engine - geometry inches, pressure psia,
velocity ft/s. The shear modulus is given in GPa (a material
property, kept in SI).
"""

import math
from typing import List, NamedTuple, Optional

from .aero import RocketModel
from .parts import FinSet

# Fin material shear moduli (GPa): typical hobby values (isotropic
# assumption; composites depend on fibre orientation).
MATERIALS = (
    ("Balsa", 0.10),
    ("Birch Plywood", 0.62),
    ("Delrin / Acetal", 1.00),
    ("G10 Fiberglass", 3.10),
    ("Carbon Fiber (woven 0/90)", 15.00),
    ("Aluminum 6061-T6", 26.00),
    ("Aluminum 7075-T6", 26.90),
)

GAMMA = 1.4                      # ratio of specific heats, air
P_SL_PSIA = 14.6958              # Atmosphere.P_SL_PSIA
PSIA_TO_PSF = 144.0
PA_TO_PSF = 1.0 / 47.88025898    # 1 psf = 47.88 Pa
GPA_TO_PA = 1.0e9


class FinGeometry(NamedTuple):
    """Trapezoid planform metrics the flutter formula needs (in)."""
    cr: float            # root chord
    ct: float            # tip chord
    span: float
    thickness: float
    area: float          # planform area (in^2)
    ar: float            # aspect ratio = span^2 / area
    taper: float         # lambda = ct / cr
    tr: float            # thickness ratio = thickness / cr
    epsilon: float      # chordwise centroid offset = Cx/CR - 0.25


class FinFlutterResult(NamedTuple):
    """Flutter analysis of one fin set of a model."""
    part_index: int                     # index into model.parts
    geometry: Optional[FinGeometry]    # None: no usable geometry
    mach: Optional[float]              # None: delta fin (eps <= 0)
    velocity_ft: Optional[float]       # mach * sos; None: delta fin


def fin_geometry(fin: FinSet) -> Optional[FinGeometry]:
    """The trapezoid planform metrics the flutter formula needs, from
    a FinSet (raw input fields, imperial inches); None when the fin
    has no usable geometry (no chord / span / thickness)."""
    cr = float(fin.root_chord or 0.0)
    ct = float(fin.tip_chord or 0.0)
    span = float(fin.span or 0.0)
    thickness = float(fin.thickness or 0.0)
    sweep = float(fin.sweep_dist or 0.0)
    if cr <= 0.0 or span <= 0.0 or thickness <= 0.0:
        return None
    area = (cr + ct) / 2.0 * span
    # the planform centroid's chordwise station from the root LE
    cx = (sweep * (cr / 2.0 + (ct - cr) / 3.0)
          + (cr * cr + cr * ct + ct * ct) / 6.0) * 2.0 / (cr + ct)
    return FinGeometry(
        cr=cr, ct=ct, span=span, thickness=thickness,
        area=area,
        ar=span * span / area,
        taper=ct / cr,
        tr=thickness / cr,
        epsilon=cx / cr - 0.25,
    )


def flutter_mach(geometry: Optional[FinGeometry], shear_modulus_gpa: float,
                 pressure_psia: float) -> Optional[float]:
    """The flutter onset Mach number for one fin, or None for a
    delta fin (epsilon <= 0, geometry flutter-resistant)."""
    if geometry is None or geometry.epsilon <= 0.0:
        return None
    p = pressure_psia * PSIA_TO_PSF
    p0 = P_SL_PSIA * PSIA_TO_PSF
    dn = 24.0 * geometry.epsilon * GAMMA * p0 / math.pi
    term = (dn * geometry.ar ** 3
            * (geometry.taper + 1.0) / 2.0
            * (p / p0)
            / (geometry.tr ** 3 * (geometry.ar + 2.0)))
    ge = shear_modulus_gpa * GPA_TO_PA * PA_TO_PSF
    return math.sqrt(ge / term)


def fin_flutter(model: RocketModel, shear_modulus_gpa: float,
                altitude_ft: float = 0.0) -> List[FinFlutterResult]:
    """Flutter analysis for every fin set of a model, at the
    altitude above the launch site (site corrections come from the
    model's Atmosphere, i.e. from set_launch_site /
    set_site_temperature). Evaluates the atmosphere at that altitude
    (speed_of_sound() refreshes pressure and sos, as in compute())
    and returns one FinFlutterResult per kind="Fins" part, in part
    order; geometry/mach/velocity_ft are None for unusable or delta
    fins. flutter velocity = mach * speed_of_sound, in ft/s."""
    atmos = model.atmos
    sos = atmos.speed_of_sound(max(float(altitude_ft), 0.0))
    pressure = atmos.pressure
    results = []
    for index, part in enumerate(model.parts):
        if part.kind != "Fins" or part.fins.root_chord <= 0.0:
            continue
        geom = fin_geometry(part.fins)
        mach = flutter_mach(geom, shear_modulus_gpa, pressure)
        results.append(FinFlutterResult(
            part_index=index,
            geometry=geom,
            mach=mach,
            velocity_ft=None if mach is None else mach * sos,
        ))
    return results
