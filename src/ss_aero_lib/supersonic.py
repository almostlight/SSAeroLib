"""Supersonic aero methods.

Methods:
    Cp-max ladder         cp_max (helper), shared by the LE-drag
                          and Newtonian methods
    nose wave drag        nose_wave_drag -> drag_x, nose_wave_drag field
    nose CN / CP          nose_cn_super / nose_cp_super
    expansion wave drag   expansion_wave_drag -> wave_an
    expansion CN / CP     expansion_cn_super / expansion_cp_super
    reducer wave drag     reducer_wave_drag -> wave_ao
    reducer CN / CP       reducer_cn_super / reducer_cp_super
                          (reducer_cp_super lives in subsonic.py)
    boattail wave drag    boattail_wave_drag -> model.boattail_wave
    fin methods: friction, LE wave (with the le_supersonic
    latch), base, LE shock-attachment drag, CN, CP, modified
    Newtonian

The fin methods here read the same FinSet preprocessing fields
as the subsonic ones (see fins.py / parts.py).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .parts import Part

if TYPE_CHECKING:
    from .aero import RocketModel

WEDGE_FAMILY = ("Double Wedge", "Hexagonal", "Single Wedge",
                "Hexagonal Blunt Base", "Biconvex")

FIN_COUNT_FACTORS = {3: 0.866, 4: 1.0, 5: 1.5388, 6: 1.7321,
                     7: 2.1906, 8: 2.4142}


def cp_max(mach: float) -> float:
    """Cp-max ladder shared by the LE-drag / Newtonian methods."""
    num = (2.4 / (2.8 * mach ** 2 - 1.4 + 1.0)) ** 2.5000000000000004
    num = num * (1.2 * mach ** 2) ** 3.5000000000000004
    return 2.0 / (1.4 * mach ** 2) * (num - 1.0)


def _h(part):
    """Front dia, except Fins where dia_rear holds the LE dia."""
    return part.dia_rear if part.kind == "Fins" else part.dia_front


# ---------------------------------------------------------------------------
# nose (supersonic)
# ---------------------------------------------------------------------------

def nose_wave_drag(p: Part, model: RocketModel, mach: float) -> None:
    """Nose wave drag -> model.nose_wave_drag / drag_x.

    dia_front = BASE dia, length, nose_blunt_dia.
    """
    num = mach * (p.dia_front / p.length)
    m2 = mach ** 2
    num2 = 0.0    # VB default when no shape branch matches
    shape = p.nose_shape
    if shape == "Tangent Ogive":
        if num <= 1.1053:
            num2 = (0.013881 + 0.016821 * num + 0.57574 * num ** 2) / (m2 * 0.7)
        else:
            num2 = (0.098737 + 0.043618 * num + 0.48204 * num ** 2) / (m2 * 0.7)
    if shape == "Conical":
        if num <= 1.4792:
            num2 = (0.016351 + 0.11179 * num + 0.38354 * num ** 2) / (m2 * 0.7)
        else:
            num2 = (0.080555 + 0.12364 * num + 0.34619 * num ** 2) / (m2 * 0.7)
    if shape == "Von Karman Ogive":
        if num <= 1.8203:
            num2 = (-0.0070281 + 0.084717 * num + 0.40673 * num ** 2) / (m2 * 0.7)
        else:
            num2 = (0.1653 - 0.045249 * num + 0.42612 * num ** 2) / (m2 * 0.7)
    if shape == "Power Law" and 0.0 <= p.nose_power <= 1.0:
        d = p.nose_power
        if d <= 0.1:
            num3 = cp_max(mach)
            if mach <= 2.67:
                num4 = 0.9 * num3 - 0.2
            else:
                num4 = 0.9 * num3 - 1.43 / mach ** 2
            num5 = (5.977 * num ** 2 + 0.2237 * num + 0.5396) / (m2 * 0.7)
            num2 = num4 + (num5 - num4) / 0.1 * d
        elif d <= 0.2:
            num5 = (5.977 * num ** 2 + 0.2237 * num + 0.5396) / (m2 * 0.7)
            num6 = (3.4669 * num ** 2 - 0.0915 * num + 0.1349) / (m2 * 0.7)
            num2 = num5 + (num6 - num5) / 0.1 * (d - 0.1)
        elif d <= 0.3:
            num6 = (3.4669 * num ** 2 - 0.0915 * num + 0.1349) / (m2 * 0.7)
            num7 = (1.6917 * num ** 2 + 0.0982 * num + 0.0221) / (m2 * 0.7)
            num2 = num6 + (num7 - num6) / 0.09999999999999998 * (d - 0.2)
        elif d <= 0.4:
            num7 = (1.6917 * num ** 2 + 0.0982 * num + 0.0221) / (m2 * 0.7)
            num8 = (0.8582 * num ** 2 + 0.108 * num + 0.0106) / (m2 * 0.7)
            num2 = num7 + (num8 - num7) / 0.10000000000000003 * (d - 0.3)
        elif d <= 0.5:
            num8 = (0.8582 * num ** 2 + 0.108 * num + 0.0106) / (m2 * 0.7)
            num9 = (0.4955 * num ** 2 + 0.1139 * num + 0.0097) / (m2 * 0.7)
            num2 = num8 + (num9 - num8) / 0.09999999999999998 * (d - 0.4)
        elif d <= 0.666:
            num9 = (0.4955 * num ** 2 + 0.1139 * num + 0.0097) / (m2 * 0.7)
            num10 = (0.3994 * num ** 2 - 0.1705 * num + 0.1332) / (m2 * 0.7)
            num2 = num9 + (num10 - num9) / 0.16600000000000004 * (d - 0.5)
        elif d <= 0.75:
            num10 = (0.3994 * num ** 2 - 0.1705 * num + 0.1332) / (m2 * 0.7)
            num11 = (0.3152 * num ** 2 + 0.092 * num + 0.0126) / (m2 * 0.7)
            num2 = num10 + (num11 - num10) / 0.08399999999999996 * (d - 0.666)
        elif d <= 0.8:
            num11 = (0.3152 * num ** 2 + 0.092 * num + 0.0126) / (m2 * 0.7)
            num12 = (0.305 * num ** 2 + 0.1146 * num + 0.0096) / (m2 * 0.7)
            num2 = num11 + (num12 - num11) / 0.050000000000000044 * (d - 0.75)
        elif d <= 0.9:
            num12 = (0.305 * num ** 2 + 0.1146 * num + 0.0096) / (m2 * 0.7)
            num13 = (0.3198 * num ** 2 + 0.1189 * num + 0.0165) / (m2 * 0.7)
            num2 = num12 + (num13 - num12) / 0.09999999999999998 * (d - 0.8)
        elif d <= 1.0:
            num13 = (0.3198 * num ** 2 + 0.1189 * num + 0.0165) / (m2 * 0.7)
            if num <= 1.4792:
                num14 = (0.016351 + 0.11179 * num + 0.38354 * num ** 2) / (m2 * 0.7)
            else:
                num14 = (0.080555 + 0.12364 * num + 0.34619 * num ** 2) / (m2 * 0.7)
            num2 = num13 + (num14 - num13) / 0.09999999999999998 * (d - 0.9)
    if shape == "LV-Haack":
        if num <= 1.3725:
            num2 = (0.5407 * num ** 2 + 0.1113 * num + 0.0027) / (m2 * 0.7)
        else:
            num2 = (0.5776 * num ** 2 - 0.1035 * num + 0.228) / (m2 * 0.7)
    if shape == "Parabolic":
        num2 = (0.4955 * num ** 2 + 0.1139 * num + 0.0097) / (m2 * 0.7)
    if shape == "Elliptical":
        num2 = (0.5395 * num ** 2 + 0.0501 * num + 0.1088) / (m2 * 0.7)
    num15 = 0.0
    if p.nose_blunt_dia > 0.0:
        num3 = cp_max(mach)
        num15 = (num3 / 2.0) * (3.14159 * p.nose_blunt_dia ** 2
                                / (3.141592653589793 * (p.dia_front / 2.0) ** 2))
    cy = (num2 + num15) * (3.14159 * (p.dia_front / 2.0) ** 2 / model.ref_area)
    model.nose_wave_drag = cy    # this.cy (NOT reset; stale w/o nose)
    p.drag_x = cy


def nose_cn_super(p: Part, aft_len: float, beta: float, ref_area: float) -> None:
    """Nose CN (supersonic) -> cn_pot."""
    num = beta / (p.length / p.dia_front)
    num2 = aft_len / p.dia_front
    shape = p.nose_shape
    value = 0.0    # VB default when no branch assigns
    if shape in ("Von Karman Ogive", "LV-Haack"):
        num3 = 10.0 if num2 > 10.0 else num2
        if num <= 0.5:
            value = 1.91 + 1.513 * num - 1.24 * num ** 2
        elif num <= 0.8:
            value = (1.91 + 1.513 * num - 1.24 * num ** 2
                     + (0.227 * num3 - 0.0128 * num3 ** 2) * 2.142 * (num - 0.5))
        elif num <= 1.0:
            value = (2.328 - 0.358 * (num - 0.8)
                     + (0.227 * num3 - 0.0128 * num3 ** 2) * (0.643 + 2.4 * (num - 0.8)))
        else:
            num5 = (p.length / p.dia_front) / beta
            value = (1.757 + 0.5 * num5
                     + (0.227 * num3 - 0.0128 * num3 ** 2)
                     * (-0.247 + 2.593 * num5 - 1.223 * num5 ** 2))
    elif shape == "Conical":
        num3 = 10.0 if num2 > 10.0 else num2
        poly = 0.3 * num3 - 0.0283 * num3 ** 2 + 0.0008 * num3 ** 3
        if num <= 0.15:
            value = 2.0
        elif num <= 1.0:
            value = 2.0 - 0.147 * (num - 0.15) + poly * 1.323 * (num - 0.15)
        else:
            num5 = (p.length / p.dia_front) / beta
            if num5 <= 0.35:
                value = 2.0 + poly * 3.443 * num5
            elif num5 <= 0.7:
                value = (2.0 + poly * (-1.117 + 9.733 * num5
                                       - 9.312 * num5 ** 2 + 1.305 * num5 ** 3))
            elif num5 < 1.0:
                value = (2.0 - 0.417 * (num5 - 0.7)
                        + poly * (1.58 - 1.518 * (num5 - 0.7)))
            # value stays 0 (unassigned local)
    elif shape in ("Tangent Ogive", "Power Law", "Parabolic", "Elliptical"):
        # TO-family bottom ladder (Power Law lands here too; the IL_7E1
        # PL blend is a no-op because num9 == num10)
        num3 = 10.0 if num2 > 10.0 else num2
        poly = 0.21 * num3 - 0.0111 * num3 ** 2
        if num <= 0.5:
            value = 1.99 + 1.61 * num - 0.985 * num ** 2
        elif num <= 0.7:
            value = (1.99 + 1.61 * num - 0.985 * num ** 2
                     + poly * 1.167 * (num - 0.5))
        elif num <= 1.0:
            value = 2.635 - 0.704 * (num - 0.7) + poly * (0.233 + 2.3 * (num - 0.7))
        else:
            num5 = (p.length / p.dia_front) / beta
            value = (1.735 + 0.689 * num5
                     + poly * (2.804 * num5 - 1.882 * num5 ** 2))
    p.cn_pot = value * (3.14159 * (p.dia_front / 2.0) ** 2 / ref_area)


def nose_cp_super(p: Part, aft_len: float, beta: float) -> None:
    """Nose CP (supersonic) -> x_pot."""
    num = beta / (p.length / p.dia_front)
    num2 = aft_len / p.dia_front
    shape = p.nose_shape
    num8 = 0.0    # VB default (also: goto IL_8CD for unknown shapes)
    if shape in ("Von Karman Ogive", "LV-Haack"):
        num3 = 25.0 if num2 > 25.0 else num2
        poly = 0.1242 * num3 - 0.00235 * num3 ** 2
        num5 = 0.0
        if num <= 0.5:
            num5 = 0.507 + 0.097 * num - 0.059 * num ** 2
        elif num <= 0.8:
            num5 = (0.507 + 0.097 * num - 0.059 * num ** 2
                    + poly * 0.75 * (num - 0.5))
        elif num <= 1.0:
            num5 = 0.547 + poly * (0.226 + 0.775 * (num - 0.8))
        else:
            num6 = (p.length / p.dia_front) / beta
            if num6 <= 0.45:
                num5 = 0.52 + poly * (0.09 + 0.935 * num6 - 0.619 * num6 ** 2)
            elif num6 < 1.0:
                num5 = (0.52 + 0.049 * (num6 - 0.45)
                        + poly * (0.11 + 0.89 * num6 - 0.619 * num6 ** 2))
            # num6 >= 1: num5 stays 0
        num8 = num5 * p.length
    elif shape == "Conical":
        # (the "Conical || Power Law" branch: PL never reaches it)
        num3 = 10.0 if num2 > 10.0 else num2
        poly = 0.209 * num3 - 0.0109 * num3 ** 2
        num5 = 0.0
        if num <= 0.5:
            num5 = 0.666
        elif num <= 1.0:
            num5 = 0.666 + poly * 0.468 * (num - 0.5)
        else:
            num10 = (p.length / p.dia_front) / beta
            if num10 <= 0.25:
                num5 = 0.695 - 0.058 * num10 + poly * (0.305 + 0.795 * num10)
            elif num10 <= 0.5:
                num5 = (0.695 - 0.058 * num10
                        + poly * (0.24 + 1.429 * num10 - 1.503 * num10 ** 2))
            elif num10 <= 0.7:
                num5 = 0.666 + poly * (0.269 + 1.371 * num10 - 1.503 * num10 ** 2)
            elif num10 < 1.0:
                num5 = 0.666 + poly * (1.1 - 0.862 * num10)
            # num10 >= 1: num5 stays 0; the PL blend block is dead code
        num8 = num5 * p.length
    elif shape in ("Tangent Ogive", "Power Law", "Parabolic", "Elliptical"):
        num3 = 25.0 if num2 > 25.0 else num2
        poly = 0.1236 * num3 - 0.00232 * num3 ** 2
        if num <= 0.5:
            num5 = 0.465 + 0.215 * num - 0.145 * num ** 2
        elif num <= 0.7:
            num5 = (0.465 + 0.215 * num - 0.145 * num ** 2
                    + poly * 0.698 * (num - 0.5))
        elif num <= 1.0:
            num5 = (0.545 + 0.0052 * (num - 0.7)
                    + poly * (0.14 + 0.734 * (num - 0.7)))
        else:
            num15 = (p.length / p.dia_front) / beta
            num5 = (0.464 + 0.082 * num15
                    + poly * (1.878 * num15 - 2.305 * num15 ** 2
                              + 0.787 * num15 ** 3))
        num8 = num5 * p.length
    p.x_pot = p.x_station + num8


# ---------------------------------------------------------------------------
# expansion / reducer (supersonic)
# ---------------------------------------------------------------------------

def expansion_wave_drag(p: Part, mach: float, ref_area: float) -> None:
    """Expansion wave drag -> wave_an.

    dia_rear = REAR dia, dia_front = FRONT dia.
    """
    d = (p.dia_rear / 2.0) * (p.length / ((p.dia_rear - p.dia_front) / 2.0))
    num = mach * p.dia_rear / d
    if num <= 1.4792:
        num2 = (0.016351 + 0.11179 * num + 0.38354 * num ** 2) / (mach ** 2 * 0.7)
    else:
        num2 = (0.080555 + 0.12364 * num + 0.34619 * num ** 2) / (mach ** 2 * 0.7)
    num3 = num2 * ((p.dia_rear / 2.0) ** 2 / (p.dia_front / 2.0) ** 2 - 1.0)
    p.wave_an = num3 * (3.14159 * (p.dia_front / 2.0) ** 2 / ref_area)


def _conical_cn_ladder(num, num3, slope, beta):
    """The conical-style CN ladder used twice in the expansion CN
    methods (slope = (len/((rear-front)/2)) * (dia/2) / dia for the
    pass)."""
    if num <= 0.15:
        return 2.0
    if num <= 1.0:
        return (2.0 - 0.147 * (num - 0.15)
                + (0.3 * num3 - 0.0283 * num3 ** 2 + 0.0008 * num3 ** 3)
                * 1.323 * (num - 0.15))
    num5 = slope / beta
    poly = 0.3 * num3 - 0.0283 * num3 ** 2 + 0.0008 * num3 ** 3
    if num5 <= 0.35:
        return 2.0 + poly * 3.443 * num5
    if num5 <= 0.7:
        return 2.0 + poly * (-1.117 + 9.733 * num5 - 9.312 * num5 ** 2
                             + 1.305 * num5 ** 3)
    if num5 < 1.0:
        return (2.0 - 0.417 * (num5 - 0.7)
                + poly * (1.58 - 1.518 * (num5 - 0.7)))
    return 0.0    # value stays 0 (unassigned local)


def expansion_cn_super(p: Part, aft_len: float, beta: float, ref_area: float) -> None:
    """Expansion CN (supersonic) -> cn_pot."""
    slope_rear = ((p.length / ((p.dia_rear - p.dia_front) / 2.0))
                  * (p.dia_rear / 2.0) / p.dia_rear)
    num = beta / slope_rear
    num2 = aft_len / p.dia_rear
    num3 = 10.0 if num2 > 10.0 else num2
    value = _conical_cn_ladder(num, num3, slope_rear, beta)
    slope_front = ((p.length / ((p.dia_rear - p.dia_front) / 2.0))
                   * (p.dia_front / 2.0) / p.dia_front)
    num = beta / slope_front
    num2 = 0.0
    num3 = 0.0
    value2 = _conical_cn_ladder(num, num3, slope_front, beta)
    cx = value * ((p.dia_rear / 2.0) ** 2 / (p.dia_front / 2.0) ** 2) - value2
    p.cn_pot = cx * (3.14159 * (p.dia_front / 2.0) ** 2 / ref_area)


def expansion_cp_super(p: Part) -> None:
    """Expansion CP (supersonic) -> x_pot."""
    p.x_pot = p.x_station + p.length


def reducer_wave_drag(p: Part, model: RocketModel, idx: int, aft_end: float,
                      nose_shape: str, nose_power: float, mach: float) -> None:
    """Reducer wave drag -> wave_ao.

    value2 / a_ / value3 are the nose-derived locals shared with
    the NoseCone branch: nose x + len + aft length, shape, power;
    without a nose they default to 0 / "" / 0.
    """
    if mach <= 3.0:
        num = 4.0
    elif mach < 4.0:
        num = 4.0 + -1.0 * (mach - 3.0)
    else:
        num = 3.0
    if model.reducer_angle_deg > 17.5:
        num2 = 17.5
        num3 = -1.0 * (2.0 * math.tan(0.30543236111111105) * p.length
                       - p.dia_front)
        num4 = ((0.001 * num2 + 0.00071 * num2 ** 2) / mach
                * (1.0 - ((num3 / 2.0) / (p.dia_front / 2.0)) ** num))
    else:
        num4 = ((0.001 * model.reducer_angle_deg
                 + 0.00071 * model.reducer_angle_deg ** 2) / mach
                * (1.0 - ((p.dia_rear / 2.0) / (p.dia_front / 2.0)) ** num))
    num5 = 0.0
    for j in range(1, idx):
        if model.parts[j].kind in ("Expansion", "Reducer"):
            num5 = 1.0
    num9 = 0.0    # VB default when no shape branch assigns
    if num5 != 1.0:
        a1 = aft_end - (model.parts[0].x_station + model.parts[0].length)
        num10 = a1 / p.dia_front
        num11 = model.parts[0].length / model.parts[0].dia_front
        if num10 < 2.5:
            if nose_shape in ("Tangent Ogive", "Von Karman Ogive",
                              "LV-Haack", "Parabolic", "Elliptical"):
                if mach < 1.25:
                    num12 = ((0.002 * num11 ** 2 - 0.0218 * num11 + 0.0704)
                             / 0.0152 * 0.01629)
                else:
                    num12 = ((0.002 * num11 ** 2 - 0.0218 * num11 + 0.0704)
                             / 0.0152 * (0.0226 * mach ** -1.4677))
                num9 = num12 + (-1.0 * num12) / 2.5 * num10
            if nose_shape == "Conical":
                if mach < 1.25:
                    num12 = ((0.0016 * num11 ** 2 - 0.0198 * num11 + 0.0879)
                             / 0.0343 * 0.0332)
                else:
                    num12 = ((0.0016 * num11 ** 2 - 0.0198 * num11 + 0.0879)
                             / 0.0343 * (0.0513 * mach ** -1.9502))
                num9 = num12 + (-1.0 * num12) / 2.5 * num10
            if nose_shape == "Power Law":
                if mach < 1.25:
                    num12 = ((0.002 * num11 ** 2 - 0.0218 * num11 + 0.0704)
                             / 0.0152 * 0.01629)
                else:
                    num12 = ((0.002 * num11 ** 2 - 0.0218 * num11 + 0.0704)
                             / 0.0152 * (0.0226 * mach ** -1.4677))
                num13 = num12 + (-1.0 * num12) / 2.5 * num10
                if nose_power >= 0.0 and nose_power <= 0.75:
                    num9 = num13
                if nose_power > 0.75 and nose_power <= 1.0:
                    if mach < 1.25:
                        num12 = ((0.0016 * num11 ** 2 - 0.0198 * num11
                                  + 0.0879) / 0.0343 * 0.0332)
                    else:
                        num12 = ((0.0016 * num11 ** 2 - 0.0198 * num11
                                  + 0.0879) / 0.0343
                                 * (0.0513 * mach ** -1.9502))
                    num14 = num12 + (-1.0 * num12) / 2.5 * num10
                    num9 = num13 + (num14 - num13) / 0.25 * (nose_power - 0.75)
    p.wave_ao = (num4 + num9) * (3.14159 * (p.dia_front / 2.0) ** 2
                                 / model.ref_area)


def reducer_cn_super(p: Part, beta: float, ref_area: float) -> None:
    """Reducer CN (supersonic) -> cn_pot. Negative for boattails."""
    num = (p.length / p.dia_front) / beta
    if num >= 2.1491:
        cv = -2.0 * (1.0 - (p.dia_rear / p.dia_front) ** 2)
    else:
        cv = -((0.0084969 + 2.0498 * num - 0.68455 * num ** 2
                + 0.075355 * num ** 3)
               * (1.0 - (p.dia_rear / p.dia_front) ** 2))
    p.cn_pot = cv * (3.14159 * (p.dia_front / 2.0) ** 2 / ref_area)


def boattail_wave_drag(model: RocketModel, mach: float) -> None:
    """Boattail wave drag -> model.boattail_wave."""
    if mach <= 1.15:
        num = -0.21
    elif mach <= 6.0:
        num = -1.0 * (0.34464 - 0.14358 * mach + 0.024909 * mach ** 2
                      - 0.0015993 * mach ** 3)
    elif mach < 7.0:
        num = -1.0 * (0.0344 + -0.0108 * (mach - 6.0))
    else:
        num = (2.0 / (1.4 * mach ** 2)
               * (0.7747226539790469 * (1.0 / mach) ** 2.8
                  * ((2.8 * mach ** 2 - 0.3999999999999999) / 2.4) - 1.0))
    r = -1.0 * num
    r = r * (3.141592653589793 * (model.base_dia / 2.0) ** 2 / model.ref_area)
    last = model.parts[-1]
    if model.base_dia < _h(last):
        if model.reducer_angle_deg > 17.5:
            num2 = -1.0 * (2.0 * math.tan(0.30543236111111105)
                           * last.length - _h(last))
            r = (-1.0 * num) * ((num2 / 2.0) / (_h(last) / 2.0)) ** 3
        else:
            r = (-1.0 * num) * ((model.base_dia / 2.0)
                                 / (_h(last) / 2.0)) ** 3
        r = r * (3.14159 * (model.reducer_h / 2.0) ** 2 / model.ref_area)
    model.boattail_wave = r


# ---------------------------------------------------------------------------
# fins (supersonic)
# ---------------------------------------------------------------------------

def fin_friction_super(part: Part, model: RocketModel, mach: float, re: float,
                       body_len: float) -> None:
    """Fin friction drag (supersonic) -> drag_i/drag_b.

    Uses the same planform fields as the subsonic fin drag:
    ah = span, am = exposed planform, l = total planform.
    """
    f = part.fins
    if f.count == 0 or f.k == 0 or f.l == 0:
        part.drag_i = 0.0
        part.drag_b = 0.0
        return
    if f.cross_section == "Rounded" or f.cross_section == "Square":
        if f.cross_section == "Rounded":
            part.drag_i = (0.02 + 0.02 * ((f.r - 0.04) / 0.04)
                           - 0.29 * (f.thickness * f.ah / f.am))
            if part.surface_finish == -1.0:
                num = re * (f.aj / body_len)
                num2 = 10000.0 * (f.aj / body_len)
                if num < num2:
                    num = num2
                if num <= 500000.0:
                    part.drag_i *= 2.7
                elif num < 2580000.0:
                    part.drag_i *= (2.7 + -8.173076923076924e-07
                                    * (num - 500000.0))
        if f.cross_section == "Square":
            part.drag_i = (0.028 + 0.06 * ((f.r - 0.032) / 0.068)
                           - 0.29 * (f.thickness * f.ah / f.am))
            if part.surface_finish == -1.0:
                num4 = re * (f.aj / body_len)
                num5 = 10000.0 * (f.aj / body_len)
                if num4 < num5:
                    num4 = num5
                if num4 <= 500000.0:
                    part.drag_i *= 2.7
                elif num4 < 2580000.0:
                    part.drag_i *= (2.7 + -8.173076923076924e-07
                                    * (num4 - 500000.0))
        if mach >= 1.05 and mach <= 2.0:
            part.drag_i *= 1.0 - 0.256 * (mach - 1.0)
        if mach > 2.0 and mach <= 10.0:
            part.drag_i /= (1.0 + 0.144 * mach * mach) ** 0.65
        if mach > 10.0:
            part.drag_i *= 0.1691
        part.drag_i *= (f.am * f.count) / model.ref_area
        part.drag_b = part.drag_i * ((f.l - f.am) * f.count) / (f.am * f.count)
    else:
        part.drag_i = 2.0 * model.cf_fin * (f.am * f.count) / model.ref_area
        part.drag_b = (2.0 * model.cf_fin
                       * ((f.l - f.am) * f.count) / model.ref_area)


def fin_le_wave_drag(part: Part, model: RocketModel, mach: float, beta: float) -> None:
    """Fin LE wave drag -> le_wave; sets the LE Mach limit
    (le_mach_limit) and the le_supersonic latch (1 -> 2)."""
    f = part.fins
    if f.count == 0 or f.k == 0 or f.l == 0:
        part.le_wave = 0.0
        return
    if f.n >= 1.57 or f.n <= -1.57:
        num = 0.9 / math.sqrt(math.cos(1.569))
    else:
        num = 0.9 / math.sqrt(math.cos(f.n))
    if f.m == 0:
        part.le_mach_limit = 1.0
    else:
        part.le_mach_limit = math.sqrt(
            (1.0 / (math.cos(f.m) / math.sin(f.m))) ** 2 + 1.0)
    if mach <= num:
        part.le_wave = 0.0
    if mach > num and mach < part.le_mach_limit:
        part.le_wave = (f.x * f.r ** 2 * (f.am * f.count / model.ref_area)
                        / math.sqrt(part.le_mach_limit ** 2 - 1.0))
        part.le_wave *= ((mach ** 2 - num ** 2) ** 1.5
                         / (part.le_mach_limit ** 2 - num ** 2) ** 1.5)
    if mach >= part.le_mach_limit:
        if part.le_supersonic == 1:
            part.le_supersonic = 2
        part.le_wave = ((f.x / beta) * f.r ** 2
                        * (f.am * f.count / model.ref_area))
    num2 = 0.0
    if f.cross_section == "Subsonic NACA" or f.cross_section == "Rounded":
        num2 = (1.28 * mach ** 3 * math.cos(f.m) ** 6
                / (1.0 + mach ** 3 * math.cos(f.m) ** 3))
        num2 *= (f.thickness * (2.0 * f.ah / math.cos(f.m)) / (2.0 * f.am))
        num2 *= ((2.0 * f.am / model.ref_area) * (f.count / 2.0))
    if f.cross_section in WEDGE_FAMILY:
        if f.le_radius > 0:
            num2 = (1.28 * mach ** 3 * math.cos(f.m) ** 6
                    / (1.0 + mach ** 3 * math.cos(f.m) ** 3))
            num2 *= ((2.0 * f.le_radius) * (2.0 * f.ah / math.cos(f.m))
                     / (2.0 * f.am))
            num2 *= ((2.0 * f.am / model.ref_area) * (f.count / 2.0))
        else:
            num2 = 0.0
    if f.cross_section == "Square":
        num2 = (1.28 * mach ** 3 * math.cos(f.m) ** 6
                / (1.0 + mach ** 3 * math.cos(f.m) ** 3))
        num2 *= ((2.0 * f.thickness) * (2.0 * f.ah / math.cos(f.m))
                 / (2.0 * f.am))
        num2 *= ((2.0 * f.am / model.ref_area) * (f.count / 2.0))
    part.le_wave += num2


def fin_base_drag_super(part: Part, model: RocketModel, mach: float) -> None:
    """Fin base drag -> drag_c."""
    f = part.fins
    if f.count == 0 or f.k == 0 or f.l == 0:
        part.drag_c = 0.0
        return
    if f.cross_section in ("Single Wedge", "Hexagonal Blunt Base",
                           "Square", "Rounded"):
        if mach < 1.19:
            d = -0.46
        elif mach <= 3.0:
            d = -1.0 * (1.2622 - 0.98895 * mach + 0.30409 * mach ** 2
                        - 0.033885 * mach ** 3)
        elif mach <= 5.0:
            d = -1.0 * (0.117 + -0.06 * ((mach - 3.0) / 2.0))
        else:
            d = -1.0 * (1.43 / mach ** 2)
        part.drag_c = (-1.0 * d) * (f.thickness * f.ah * f.count
                                    / model.ref_area)
    else:
        part.drag_c = 0.0


def fin_le_drag_super(part: Part, model: RocketModel, mach: float) -> None:
    """Fin LE drag, shock attachment + suction (supersonic)
    -> le_drag_super."""
    f = part.fins
    if f.count == 0 or f.k == 0 or f.l == 0:
        part.le_drag_super = 0.0
        return
    num = cp_max(mach)
    le_ge_te = part.dia_rear >= part.dia_front    # h() >= b()
    if f.cross_section in WEDGE_FAMILY:
        value = math.atan(0.5 * f.thickness / f.s)
        cs = 4.0 * math.sin(value) ** 3
        z = (num / 2.0) * cs
        if le_ge_te:
            z = z * (f.s * f.span * f.count) / model.ref_area
        else:
            z = z * (f.s * f.ah * f.count) / model.ref_area
        if f.le_radius > 0:
            suction = (1.28 * mach ** 3 * math.cos(f.m) ** 6
                       / (1.0 + mach ** 3 * math.cos(f.m) ** 3))
            if le_ge_te:
                suction *= ((2.0 * f.le_radius)
                            * (2.0 * f.span / math.cos(f.m)) / (2.0 * f.k))
                suction *= ((2.0 * f.k / model.ref_area) * (f.count / 2.0))
            else:
                suction *= ((2.0 * f.le_radius)
                            * (2.0 * f.ah / math.cos(f.m)) / (2.0 * f.am))
                suction *= ((2.0 * f.am / model.ref_area) * (f.count / 2.0))
            cu = suction
        else:
            cu = 0.0
        part.le_drag_super = z + cu
    if f.cross_section in ("Subsonic NACA", "Rounded"):
        ct = (1.28 * mach ** 3 * math.cos(f.m) ** 6
              / (1.0 + mach ** 3 * math.cos(f.m) ** 3))
        if le_ge_te:
            ct *= (f.thickness * (2.0 * f.span / math.cos(f.m))
                   / (2.0 * f.k))
            ct *= ((2.0 * f.k / model.ref_area) * (f.count / 2.0))
        else:
            ct *= (f.thickness * (2.0 * f.ah / math.cos(f.m))
                   / (2.0 * f.am))
            ct *= ((2.0 * f.am / model.ref_area) * (f.count / 2.0))
        part.le_drag_super = ct
    if f.cross_section == "Square":
        z = (1.28 * mach ** 3 * math.cos(f.m) ** 6
             / (1.0 + mach ** 3 * math.cos(f.m) ** 3))
        z *= ((2.0 * f.thickness) * (2.0 * f.ah / math.cos(f.m))
              / (2.0 * f.am))
        z *= ((2.0 * f.am / model.ref_area) * (f.count / 2.0))
        if le_ge_te:
            z = z * (f.thickness * f.span * f.count) \
                / (model.ref_area * math.cos(f.m))
        else:
            z = z * (f.thickness * f.ah * f.count) \
                / (model.ref_area * math.cos(f.m))
        part.le_drag_super = z


def _num9_family(num, ao):
    """The 3.014-family blend on ao used by the num2 > 1 ladder
    of fin_cn_super."""
    if 0.4 < num <= 1.0:
        d6 = 3.75 + -0.7360000000000002 * ((num - 0.4) / 0.6)
    else:
        d6 = 3.137 + 0.613 * (num / 0.4)
    if ao < 0.2:
        return 3.014 + (d6 - 3.014) * (ao / 0.2)
    if 0.2 <= ao <= 0.5:
        return d6
    if 0.5 < ao <= 1.0:
        return d6 + (3.014 - d6) * ((ao - 0.5) / 0.5)
    return 3.014


def fin_cn_super(part: Part, model: RocketModel, beta: float) -> None:
    """Fin CN (supersonic) -> cn_visc/cn_fin + a8/b3."""
    f = part.fins
    if f.count == 0 or f.k == 0 or f.l == 0:
        part.cn_visc = 0.0
        part.cn_fin = 0.0
        return
    if f.m == 0:
        num = beta / math.tan(0.01)
        num2 = math.tan(0.01) / beta
    elif f.m > 0:
        num = beta / math.tan(f.m)
        num2 = math.tan(f.m) / beta
    else:
        num = -1.0 * (beta / math.tan(f.m))
        num2 = -1.0 * (math.tan(f.m) / beta)
    if f.m >= 0:
        model.fin_super_c = f.f_an * math.tan(f.m)
    else:
        model.fin_super_c = -1.0 * (f.f_an * math.tan(f.m))
    c = model.fin_super_c
    if num2 <= 1.0:
        if c <= 0.25:
            value = 4.025 - 10.145 * num2 + 9.709 * num2 ** 2 - 3.147 * num2 ** 3
        elif c <= 0.5:
            num3 = 4.025 - 10.145 * num2 + 9.709 * num2 ** 2 - 3.147 * num2 ** 3
            d2 = 4.019 - 2.855 * num2 - 3.73 * num2 ** 2 + 3.498 * num2 ** 3
            value = num3 + (d2 - num3) * ((c - 0.25) / 0.25)
        elif c <= 1.0:
            num3 = 4.019 - 2.855 * num2 - 3.73 * num2 ** 2 + 3.498 * num2 ** 3
            d2 = 3.997 - 0.721 * num2 - 2.793 * num2 ** 2 + 1.468 * num2 ** 3
            value = num3 + (d2 - num3) * ((c - 0.5) / 0.5)
        elif c <= 2.0:
            num3 = 3.997 - 0.721 * num2 - 2.793 * num2 ** 2 + 1.468 * num2 ** 3
            d2 = 3.991 - 0.375 * num2 - 0.193 * num2 ** 2 - 0.409 * num2 ** 3
            value = num3 + (d2 - num3) * ((c - 1.0) / 1.0)
        elif c <= 3.0:
            num3 = 3.991 - 0.375 * num2 - 0.193 * num2 ** 2 - 0.409 * num2 ** 3
            d2 = 3.992 - 0.227 * num2 + 1.131 * num2 ** 2 - 1.361 * num2 ** 3
            value = num3 + (d2 - num3) * ((c - 2.0) / 1.0)
        elif c <= 4.0:
            num3 = 3.992 - 0.227 * num2 + 1.131 * num2 ** 2 - 1.361 * num2 ** 3
            d2 = 4.007 - 0.754 * num2 + 3.099 * num2 ** 2 - 2.41 * num2 ** 3
            value = num3 + (d2 - num3) * ((c - 3.0) / 1.0)
        elif c <= 5.0:
            num3 = 4.007 - 0.754 * num2 + 3.099 * num2 ** 2 - 2.41 * num2 ** 3
            d2 = 4.007 - 0.595 * num2 + 3.111 * num2 ** 2 - 2.185 * num2 ** 3
            value = num3 + (d2 - num3) * ((c - 4.0) / 1.0)
        elif c <= 6.0:
            num3 = 4.007 - 0.595 * num2 + 3.111 * num2 ** 2 - 2.185 * num2 ** 3
            d2 = 4.017 - 0.95 * num2 + 4.661 * num2 ** 2 - 3.241 * num2 ** 3
            value = num3 + (d2 - num3) * ((c - 5.0) / 1.0)
        else:
            value = 4.017 - 0.95 * num2 + 4.661 * num2 ** 2 - 3.241 * num2 ** 3
        d3 = value / beta
    else:
        d4 = c
        if d4 <= 0.25:
            value2 = 0.442
        elif d4 <= 0.5:
            value2 = 0.442 + 0.49000000000000005 * ((c - 0.25) / 0.25)
        elif d4 <= 1.0:
            value2 = 0.932 + 1.0190000000000001 * ((c - 0.5) / 0.5)
        elif d4 <= 2.0:
            num4 = 1.951
            d5 = _num9_family(num, f.f_ao)
            value2 = num4 + (d5 - num4) * ((c - 1.0) / 1.0)
        elif d4 <= 3.0:
            num4 = _num9_family(num, f.f_ao)
            bf = 0.017 + 0.996 * f.f_ao
            if num <= bf:
                d5 = 3.535 + (1.0 - bf) * 0.445
            else:
                d5 = 3.535 + (1.0 - num) * 0.445
            value2 = num4 + (d5 - num4) * ((c - 2.0) / 1.0)
        elif d4 <= 4.0:
            bf = 0.017 + 0.996 * f.f_ao
            if num <= bf:
                num4 = 3.535 + (1.0 - bf) * 0.445
            else:
                num4 = 3.535 + (1.0 - num) * 0.445
            bf = 0.059 + 1.49 * f.f_ao - 0.552 * f.f_ao ** 2
            if num <= bf:
                d5 = 3.942 + (1.0 - bf) * 0.445
            else:
                d5 = 3.942 + (1.0 - num) * 0.445
            value2 = num4 + (d5 - num4) * ((c - 3.0) / 1.0)
        elif d4 <= 5.0:
            bf = 0.059 + 1.49 * f.f_ao - 0.552 * f.f_ao ** 2
            if num <= bf:
                num4 = 3.942 + (1.0 - bf) * 0.445
            else:
                num4 = 3.942 + (1.0 - num) * 0.445
            bf = 0.21 + 1.348 * f.f_ao - 0.561 * f.f_ao ** 2
            if num <= bf:
                d5 = 4.338 + (1.0 - bf) * 0.445
            else:
                d5 = 4.338 + (1.0 - num) * 0.445
            value2 = num4 + (d5 - num4) * ((c - 4.0) / 1.0)
        elif d4 <= 6.0:
            bf = 0.21 + 1.348 * f.f_ao - 0.561 * f.f_ao ** 2
            if num <= bf:
                num4 = 4.338 + (1.0 - bf) * 0.445
            else:
                num4 = 4.338 + (1.0 - num) * 0.445
            bf = 0.353 + 1.049 * f.f_ao - 0.403 * f.f_ao ** 2
            if num <= bf:
                d5 = 4.487 + (1.0 - bf) * 0.445
            else:
                d5 = 4.487 + (1.0 - num) * 0.445
            value2 = num4 + (d5 - num4) * ((c - 5.0) / 1.0)
        else:
            bf = 0.353 + 1.049 * f.f_ao - 0.403 * f.f_ao ** 2
            if num <= bf:
                value2 = 4.487 + (1.0 - bf) * 0.445
            else:
                value2 = 4.487 + (1.0 - num) * 0.445
        if f.m == 0:
            d3 = value2 / math.tan(0.01)
        elif f.m > 0:
            d3 = value2 / math.tan(f.m)
        else:
            d3 = -1.0 * (value2 / math.tan(f.m))
    x = (f.eff_dia / 2.0) / (f.eff_dia / 2.0 + f.f_ak)
    model.a8 = 1.0 + 0.803 * x + 0.201 * x * x
    model.b3 = (x + 1.0) ** 2 - model.a8
    # count ladder: counts outside 3..8 leave cn_visc/cn_fin untouched
    if f.count == 3:
        part.cn_visc = model.a8 * d3 * (2.0 * f.f_am / model.ref_area) * 0.866
        part.cn_fin = model.b3 * d3 * (2.0 * f.f_am / model.ref_area) * 0.866
    if f.count == 4:
        part.cn_visc = model.a8 * d3 * (2.0 * f.f_am / model.ref_area)
        part.cn_fin = model.b3 * d3 * (2.0 * f.f_am / model.ref_area)
    if f.count == 5:
        part.cn_visc = model.a8 * d3 * (2.0 * f.f_am / model.ref_area) * 1.5388
        part.cn_fin = model.b3 * d3 * (2.0 * f.f_am / model.ref_area) * 1.5388
    if f.count == 6:
        part.cn_visc = model.a8 * d3 * (2.0 * f.f_am / model.ref_area) * 1.7321
        part.cn_fin = model.b3 * d3 * (2.0 * f.f_am / model.ref_area) * 1.7321
    if f.count == 7:
        part.cn_visc = model.a8 * d3 * (2.0 * f.f_am / model.ref_area) * 2.1906
        part.cn_fin = model.b3 * d3 * (2.0 * f.f_am / model.ref_area) * 2.1906
    if f.count == 8:
        part.cn_visc = model.a8 * d3 * (2.0 * f.f_am / model.ref_area) * 2.4142
        part.cn_fin = model.b3 * d3 * (2.0 * f.f_am / model.ref_area) * 2.4142


def fin_cp_super(part: Part, model: RocketModel, mach: float) -> None:
    """Fin CP (supersonic) -> x_visc/x_fin."""
    num = math.sqrt(mach * mach - 1.0)
    f = part.fins
    if f.count == 0 or f.k == 0 or f.l == 0:
        part.x_visc = 0.0
        part.x_fin = 0.0
        return
    if f.m == 0:
        num2 = num / math.tan(0.01)
        num3 = math.tan(0.01) / num
    elif f.m > 0:
        num2 = num / math.tan(f.m)
        num3 = math.tan(f.m) / num
    else:
        num2 = -1.0 * (num / math.tan(f.m))
        num3 = -1.0 * (math.tan(f.m) / num)
    if f.m >= 0:
        model.fin_super_c = f.f_an * math.tan(f.m)
    else:
        model.fin_super_c = -1.0 * (f.f_an * math.tan(f.m))
    c = model.fin_super_c
    ao = f.f_ao
    if ao <= 0.25:
        num5 = 0.1635 * c + 0.0109
        num6 = 0.2049 * c + 0.0171
        num7 = num5 + (num6 - num5) / 0.25 * ao
    elif ao <= 0.33:
        num6 = 0.2049 * c + 0.0171
        num8 = 0.2014 * c + 0.0637
        num7 = num6 + (num8 - num6) / 0.08000000000000002 * (ao - 0.25)
    elif ao <= 0.5:
        num8 = 0.2014 * c + 0.0637
        num9 = 0.2286 * c + 0.0388
        num7 = num8 + (num9 - num8) / 0.16999999999999998 * (ao - 0.33)
    elif ao <= 1.0:
        num9 = 0.2286 * c + 0.0388
        num10 = 0.2659 * c + 0.1148
        num7 = num9 + (num10 - num9) / 0.5 * (ao - 0.5)
    else:
        num7 = 0.2659 * c + 0.1148
    if ao <= 0.25:
        num12 = 0.0832 * c + 0.3256
        num13 = 0.1246 * c + 0.338
        num14 = num12 + (num13 - num12) / 0.25 * ao
    elif ao <= 0.33:
        num13 = 0.1246 * c + 0.338
        num15 = 0.1366 * c + 0.3588
        num14 = num13 + (num15 - num13) / 0.08000000000000002 * (ao - 0.25)
    elif ao <= 0.5:
        num15 = 0.1366 * c + 0.3588
        num16 = 0.1651 * c + 0.38
        num14 = num15 + (num16 - num15) / 0.16999999999999998 * (ao - 0.33)
    elif ao <= 1.0:
        num16 = 0.1651 * c + 0.38
        num17 = 0.2476 * c + 0.4945
        num14 = num16 + (num17 - num16) / 0.5 * (ao - 0.5)
    else:
        num14 = 0.2476 * c + 0.4945
    if num2 <= 1.0:
        num18 = num7 + (num14 - num7) / 2.0 * num2
    else:
        num18 = num7 + (num14 - num7) / 2.0 * (1.0 + (1.0 - num3))
    if f.m >= 0:
        part.x_visc = f.f_al + num18 * f.f_ah
        part.x_fin = part.x_visc
    else:
        part.x_visc = f.f_al + f.f_aj / 2.0 + f.f_ap / 2.0
        part.x_fin = part.x_visc


def fin_newtonian(part: Part, model: RocketModel, mach: float) -> None:
    """Fin modified Newtonian CN/CP -> cn_alt/x_alt."""
    f = part.fins
    if f.count == 0 or f.k == 0 or f.l == 0:
        part.cn_alt = 0.0
        part.x_alt = 0.0
        return
    num = cp_max(mach)
    le_ge_te = part.dia_rear >= part.dia_front    # h() >= b()
    if f.cross_section in WEDGE_FAMILY:
        value = math.atan(0.5 * f.thickness / f.s)
        num2 = 0.06981311
        num3 = (value * 57.295827908797776 + 4.0) * 0.017453277777777776
        num4 = (value * 57.295827908797776 - 4.0) * 0.017453277777777776
        if value <= num2:
            num5 = (num * math.sin(num3) ** 2 * math.cos(value)
                    / 0.0698131111111111)
        else:
            num5 = num * math.sin(num3) ** 2 * math.cos(value)
            num5 = num5 - num * math.sin(num4) ** 2 * math.cos(value)
            num5 = num5 / 0.0698131111111111
        num6 = num * math.sin(0.069813) ** 2 / 0.0698131111111111
        # count ladder: counts outside 3..8 leave num5/num6 RAW
        if f.count == 3:
            if le_ge_te:
                num5 = num5 * (f.s * f.span * 2.0 / model.ref_area) * 0.866
                num6 = num6 * (f.t * f.span * 2.0 / model.ref_area) * 0.866
            else:
                num5 = num5 * (f.s * f.ah * 2.0 / model.ref_area) * 0.866
                num6 = num6 * (f.t * f.ah * 2.0 / model.ref_area) * 0.866
        if f.count == 4:
            if le_ge_te:
                num5 = num5 * (f.s * f.span * 2.0 / model.ref_area)
                num6 = num6 * (f.t * f.span * 2.0 / model.ref_area)
            else:
                num5 = num5 * (f.s * f.ah * 2.0 / model.ref_area)
                num6 = num6 * (f.t * f.ah * 2.0 / model.ref_area)
        if f.count == 5:
            if le_ge_te:
                num5 = num5 * (f.s * f.span * 2.0 / model.ref_area) * 1.5388
                num6 = num6 * (f.t * f.span * 2.0 / model.ref_area) * 1.5388
            else:
                num5 = num5 * (f.s * f.ah * 2.0 / model.ref_area) * 1.5388
                num6 = num6 * (f.t * f.ah * 2.0 / model.ref_area) * 1.5388
        if f.count == 6:
            if le_ge_te:
                num5 = num5 * (f.s * f.span * 2.0 / model.ref_area) * 1.7321
                num6 = num6 * (f.t * f.span * 2.0 / model.ref_area) * 1.7321
            else:
                num5 = num5 * (f.s * f.ah * 2.0 / model.ref_area) * 1.7321
                num6 = num6 * (f.t * f.ah * 2.0 / model.ref_area) * 1.7321
        if f.count == 7:
            if le_ge_te:
                num5 = num5 * (f.s * f.span * 2.0 / model.ref_area) * 2.1906
                num6 = num6 * (f.t * f.span * 2.0 / model.ref_area) * 2.1906
            else:
                num5 = num5 * (f.s * f.ah * 2.0 / model.ref_area) * 2.1906
                num6 = num6 * (f.t * f.ah * 2.0 / model.ref_area) * 2.1906
        if f.count == 8:
            if le_ge_te:
                num5 = num5 * (f.s * f.span * 2.0 / model.ref_area) * 2.4142
                num6 = num6 * (f.t * f.span * 2.0 / model.ref_area) * 2.4142
            else:
                num5 = num5 * (f.s * f.ah * 2.0 / model.ref_area) * 2.4142
                num6 = num6 * (f.t * f.ah * 2.0 / model.ref_area) * 2.4142
        num7 = 0.0
        if le_ge_te:
            d = f.ad + f.sweep_dist / 2.0 + f.s / 2.0
            d2 = f.ad + f.sweep_dist / 2.0 + f.s + f.t / 2.0
        else:
            d = part.x_station + f.ag / 2.0 + f.s / 2.0
            d2 = part.x_station + f.ag / 2.0 + f.s + f.t / 2.0
        d3 = 0.0
    else:
        num6 = (num / 2.0) * (2.0 * math.sin(0.069813) ** 2) \
            / 0.0698131111111111
        if le_ge_te:
            num6 = num6 * (f.k * 2.0 / model.ref_area)
        else:
            num6 = num6 * (f.am * 2.0 / model.ref_area)
        if f.count == 3:
            num6 = num6 * 0.866
        elif f.count == 4:
            pass
        elif f.count == 5:
            num6 = num6 * 1.5388
        elif f.count == 6:
            num6 = num6 * 1.7321
        elif f.count == 7:
            num6 = num6 * 2.1906
        elif f.count == 8:
            num6 = num6 * 2.4142
        else:
            raise ValueError(
                "FinModifiedNewtonianTheroryCNAlphaCP Error-  Fin Count "
                "not handled! (%r)" % f.count)
        num5 = 0.0
        num7 = 0.0
        if le_ge_te:
            d2 = part.x_station + f.sweep_dist / 2.0 + f.ae / 2.0
        else:
            d2 = f.ad + f.ag / 2.0 + f.ae / 2.0
        d = 0.0
        d3 = 0.0
    part.cn_alt = num5 + num6 + num7
    part.x_alt = (num5 * d + num6 * d2 + num7 * d3) / part.cn_alt
