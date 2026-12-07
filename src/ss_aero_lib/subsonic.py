"""Subsonic aero methods (M <= 0.9).

Implemented:
  wetted areas: nose / body / expansion / reducer (on ref area)
  skin friction: body Cf (gates on the forced-turbulent flag)
  nose CN / CP, nose aft-length
  expansion CN / CP, reducer CN / CP, boattail CP (supersonic loop)
  crossflow Cd factor (3 branches, RE-dependent), crossflow CN
  rail guide, launch lug, launch shoe, plate CN
  (the subsonic aggregation itself is RocketModel._subsonic in
  aero.py; fins in fins.py)

Diameter conventions (as loaded from .ras files):
  - NoseCone: dia_front = BASE dia, dia_rear unused (0).
  - Fins: dia_rear = LE dia, dia_front = TE dia.
  - Expansion and Reducer: dia_rear = REAR dia, dia_front = FRONT
    dia. The formulas below read the fields through that mapping.
"""

from __future__ import annotations

import math

from .parts import Part

DEG2RAD = math.pi / 180.0


# ---------------------------------------------------------------------------
# wetted areas (referenced to the reference area), per part kind
# ---------------------------------------------------------------------------

def nose_wetted(p: Part, ref_area: float) -> None:
    """Nose wetted area / planform / centroid, per nose shape."""
    b, c = p.dia_front, p.length        # base dia, length
    shape = p.nose_shape
    if shape in ("Tangent Ogive", "Von Karman Ogive", "LV-Haack"):
        num = b / 4.0 + c ** 2 / b
        g = c - (num - b / 2.0) * math.asin(c / num)
        g = g * (2.0 * num / (b / 2.0) ** 2)
        p.wetted = g * (math.pi * (b / 2.0) ** 2 / ref_area)
        p.planform = 0.6666666666666666 * c * b
        p.centroid = p.x_station + 0.625 * c
    elif shape == "Conical":
        g = 3.14159 * (b / 2.0) * math.sqrt((b / 2.0) ** 2 + c ** 2)
        g = g / (3.14159 * (b / 2.0) ** 2)
        p.wetted = g * (3.14159 * (b / 2.0) ** 2 / ref_area)
        p.planform = 0.5 * c * b
        p.centroid = p.x_station + 0.6666666666666666 * c
    elif shape == "Power Law" and 0.0 <= p.nose_power < 0.5:
        ak = 3.14159 * (b / 2.0) * math.sqrt((b / 2.0) ** 2 + c ** 2)
        ak = ak * (2.0 + -1.3428 * p.nose_power)
        g = ak / (3.14159 * (b / 2.0) ** 2)
        p.wetted = g * (3.14159 * (b / 2.0) ** 2 / ref_area)
        p.planform = (1.0 + -0.6666666666666667 * p.nose_power) * c * b
        p.centroid = p.x_station + (0.5 + 0.19999999999999996 * p.nose_power) * c
    elif shape == "Power Law" and 0.5 <= p.nose_power <= 1.0:
        ak = 3.14159 * (b / 2.0) * math.sqrt((b / 2.0) ** 2 + c ** 2)
        ak = ak * (0.5 * p.nose_power ** 2 - 1.4043 * p.nose_power + 1.9057)
        g = ak / (3.14159 * (b / 2.0) ** 2)
        p.wetted = g * (3.14159 * (b / 2.0) ** 2 / ref_area)
        p.planform = (0.6666666666666666
                      + -0.33333333333333326 * (p.nose_power - 0.5)) * c * b
        p.centroid = p.x_station + (0.6 + 0.1333333333333333
                                    * (p.nose_power - 0.5)) * c
    elif shape == "Parabolic":
        ak = 3.14159 * (b / 2.0) * math.sqrt((b / 2.0) ** 2 + c ** 2)
        ak = 1.3286 * ak
        g = ak / (3.14159 * (b / 2.0) ** 2)
        p.wetted = g * (3.14159 * (b / 2.0) ** 2 / ref_area)
        p.planform = 0.6666666666666666 * c * b
        p.centroid = p.x_station + 0.6 * c
    elif shape == "Elliptical":
        g = math.asin(math.sqrt(1.0 - b ** 2 / (4.0 * c ** 2)))
        g = g * ((2.0 * c / b) / math.sqrt(1.0 - b ** 2 / (4.0 * c ** 2)))
        g = 1.0 + g
        p.wetted = g * (3.14159 * (b / 2.0) ** 2 / ref_area)
        p.planform = 3.14159 * (b / 2.0) * c / 2.0
        p.centroid = p.x_station + (c - (4.0 * c) / 9.424769999999999)


def tube_wetted(p: Part, ref_area: float) -> None:
    """Body tube wetted area / planform / centroid."""
    p.wetted = 2.0 * (p.length / (p.dia_rear / 2.0))
    p.wetted = p.wetted * (3.14159 * (p.dia_rear / 2.0) ** 2 / ref_area)
    p.planform = p.length * p.dia_rear
    p.centroid = p.x_station + 0.5 * p.length


def expansion_wetted(p: Part, ref_area: float) -> None:
    """Expansion wetted area (dia_rear = REAR, dia_front = FRONT)."""
    b, h, c = p.dia_rear, p.dia_front, p.length
    g = 3.14159 * (b / 2.0 + h / 2.0) * math.sqrt(
        c ** 2 + (b / 2.0 - h / 2.0) ** 2)
    g = g / (3.14159 * (h / 2.0) ** 2)
    p.wetted = g * (3.14159 * (h / 2.0) ** 2 / ref_area)
    p.planform = c * (h + b) / 2.0
    p.centroid = p.x_station + (c * (h + 2.0 * b)) / (3.0 * (h + b))


def reducer_wetted(p: Part, ref_area: float) -> None:
    """Reducer wetted area (dia_rear = REAR, dia_front = FRONT)."""
    b, h, c = p.dia_rear, p.dia_front, p.length
    g = 3.14159 * (h / 2.0 + b / 2.0) * math.sqrt(
        c ** 2 + (h / 2.0 - b / 2.0) ** 2)
    g = g / (3.14159 * (h / 2.0) ** 2)
    p.wetted = g * (3.14159 * (h / 2.0) ** 2 / ref_area)
    p.planform = c * (b + h) / 2.0
    p.centroid = p.x_station + (c * (h + 2.0 * b)) / (3.0 * (h + b))


# ---------------------------------------------------------------------------
# skin friction (body; fins in fins.py)
# ---------------------------------------------------------------------------

def skin_friction(re_in: float, len_in: float, mach: float, roughness: float,
                  forced_turbulent: bool) -> float:
    """Body skin friction Cf (laminar/turbulent transition,
    roughness Re clamp)."""
    re = max(re_in, 10000.0)
    if roughness > 0:
        value = len_in / roughness
        if mach < 1.0:
            re_crit = (34.8 + 7.2 * mach) * value ** 1.056
        elif mach < 2.0:
            re_crit = (42.0 + 47.6 * (mach - 1.0)) * value ** 1.056
        elif mach < 3.0:
            re_crit = (89.6 + 90.4 * (mach - 2.0)) * value ** 1.056
        else:
            re_crit = 180.0 * value ** 1.056
        if re_crit > 2580000 or forced_turbulent:      # bi == -1
            if re >= re_crit:
                re = re_crit
        else:
            if re_crit < 182500 and re >= re_crit:
                re = re_crit
            if 182500 <= re_crit <= 2580000:
                if 182500 <= re < 500000:
                    re = 182500
                if re >= 500000:
                    re = 2580000
    if forced_turbulent or re >= 500000:
        if forced_turbulent:
            cf = 0.455 / math.log10(re) ** 2.58
        else:
            cf = 0.455 / math.log10(re) ** 2.58 - 1700.0 / re
    else:
        cf = 1.328 / math.sqrt(re)
    if mach >= 1.05:
        if 1.05 <= mach <= 2.0:
            cf = cf * (1.0 - 0.256 * (mach - 1.0))
        if 2.0 < mach <= 10.0:
            cf = cf / (1.0 + 0.144 * mach * mach) ** 0.65
        if mach > 10.0:
            cf = cf * 0.1691
    return cf


# ---------------------------------------------------------------------------
# per-part CN and CP (subsonic)
# ---------------------------------------------------------------------------

def nose_aft_length(parts: list[Part], idx: int) -> float:
    """Body length aft of the nose (stops at a diameter change;
    Fins do not stop it)."""
    total = 0.0
    stop = False
    for i in range(idx, len(parts) - 1):
        nxt = parts[i + 1]
        if nxt.kind in ("BodyTube", "Fins"):
            if not stop and nxt.kind != "Fins":
                total += nxt.length
        elif nxt.kind in ("Expansion", "Reducer"):
            stop = True
    return total


def nose_cn(p: Part, aft_len: float, viscous: bool, ref_area: float) -> None:
    """Nose potential CN (per rad, ref area)."""
    if viscous:
        f = 2.0 * ((p.length + aft_len) / p.length) ** 0.1
    else:
        f = 2.0
    p.cn_pot = f * (3.14159 * (p.dia_front / 2.0) ** 2 / ref_area)


def nose_cp(p: Part, aft_len: float, viscous: bool) -> None:
    """Nose CP station (potential arm)."""
    c = p.length
    if viscous:
        shape = p.nose_shape
        if shape == "Tangent Ogive":
            k = 0.466
            arm = -(1.0 - k) * (c + 1.75 * aft_len) + c + aft_len
        elif shape == "Conical":
            k = 0.666666666666667
            arm = -(1.0 - k) * (c + 2.8 * aft_len) + c + aft_len
        elif shape == "Von Karman Ogive":
            k = 0.5
            arm = -(1.0 - k) * (c + 1.85 * aft_len) + c + aft_len
        elif shape == "Power Law" and 0.0 <= p.nose_power <= 1.0:
            b = p.dia_front
            vol = 3.14159 * b ** 2 * c / (4.0 * (2.0 * p.nose_power + 1.0))
            k = 1.0 - (vol / (3.14159 * (b / 2.0) ** 2)) / c
            arm = -(1.0 - k) * (c + (1.9 * p.nose_power + 0.9) * aft_len) + c + aft_len
        elif shape == "LV-Haack":
            k = 0.4415
            arm = -(1.0 - k) * (c + 1.65 * aft_len) + c + aft_len
        elif shape == "Parabolic":
            k = 0.5
            arm = -(1.0 - k) * (c + 1.85 * aft_len) + c + aft_len
        elif shape == "Elliptical":
            k = 0.333
            arm = -(1.0 - k) * (c + 1.4 * aft_len) + c + aft_len
        else:
            arm = 0.0
    else:
        shape = p.nose_shape
        frac = {"Tangent Ogive": 0.466, "Conical": 0.6666666666666666,
                "Von Karman Ogive": 0.5, "LV-Haack": 0.4415,
                "Parabolic": 0.5, "Elliptical": 0.333}.get(shape)
        if frac is not None:
            arm = frac * c
        elif shape == "Power Law" and 0.0 <= p.nose_power <= 1.0:
            b = p.dia_front
            vol = 3.14159 * b ** 2 * c / (4.0 * (2.0 * p.nose_power + 1.0))
            arm = (1.0 - (vol / (3.14159 * (b / 2.0) ** 2)) / c) * c
        else:
            arm = 0.0
    p.x_pot = p.x_station + arm


def expansion_cn(p: Part, aft_len: float, viscous: bool, nose_dia: float,
                 ref_area: float) -> None:
    """Expansion CN.

    dia_rear = REAR dia, dia_front = FRONT dia."""
    if viscous:
        value = (p.dia_rear / 2.0) * (
            p.length / ((p.dia_rear - p.dia_front) / 2.0))
        f = 2.0 * ((value + aft_len) / value) ** 0.1
        f = f * ((p.dia_rear / 2.0) ** 2 / (p.dia_front / 2.0) ** 2)
        p.cn_pot = (f - 2.0) * (
            3.14159 * (p.dia_front / 2.0) ** 2 / ref_area)
    else:
        f = 2.0 * ((p.dia_rear / nose_dia) ** 2
                   - (p.dia_front / nose_dia) ** 2)
        p.cn_pot = f * (3.14159 * (nose_dia / 2.0) ** 2 / ref_area)


def expansion_cp(p: Part) -> None:
    """Expansion CP station (subsonic loop).

    dia_rear = REAR dia, dia_front = FRONT dia; the arm reduces to
    the planform centroid c*(front + 2*rear)/(3*(front+rear)) from
    the FRONT station."""
    if p.dia_front != p.dia_rear:
        arm = (p.length / 3.0) * (
            1.0 + (1.0 - p.dia_front / p.dia_rear)
            / (1.0 - (p.dia_front / p.dia_rear) ** 2))
    else:
        arm = p.length
    p.x_pot = p.x_station + arm


def reducer_cn(p: Part, nose_dia: float, ref_area: float) -> None:
    """Reducer CN.

    dia_rear = REAR dia, dia_front = FRONT dia; a boattail (rear <
    front) gives NEGATIVE CN."""
    cv = 2.0 * ((p.dia_rear / nose_dia) ** 2
                - (p.dia_front / nose_dia) ** 2)
    p.cn_pot = cv * (3.14159 * (nose_dia / 2.0) ** 2 / ref_area)


def reducer_cp(p: Part) -> None:
    """Reducer CP station (subsonic loop).

    dia_rear = REAR dia, dia_front = FRONT dia; the arm reduces to
    the planform centroid c*(front + 2*rear)/(3*(front+rear)) from
    the FRONT station."""
    if p.dia_rear != 0:
        arm = (p.length / 3.0) * (
            1.0 + (1.0 - p.dia_front / p.dia_rear)
            / (1.0 - (p.dia_front / p.dia_rear) ** 2))
        p.x_pot = p.x_station + arm


def reducer_cp_super(p: Part) -> None:
    """Reducer CP station in the SUPERSONIC loop.

    Simple x + 0.55*len (unlike the subsonic loop's Barrowman arm
    above)."""
    p.x_pot = p.x_station + 0.55 * p.length


# ---------------------------------------------------------------------------
# protuberances (rail guide, launch lug, launch shoe, plate)
# ---------------------------------------------------------------------------

def railguide_cn(p: Part, mach: float, ref_area: float) -> None:
    """Rail guide CN (width x height area)."""
    area = p.width * p.height
    if mach <= 0.9:
        if mach <= 0.7:
            cn = 4.5 * (1.12 / math.sqrt(1.0 - mach ** 2)) * (area / ref_area)
        elif mach <= 0.8:
            cn = 4.5 * (1.57 - 0.7 * (mach - 0.7)) * (area / ref_area)
        else:
            cn = 4.5 * (1.5 + 6.0 * (mach - 0.8)) * (area / ref_area)
    elif mach >= 1.05:
        if mach <= 1.8:
            cn = 4.5 * (4.715 - 3.7 * mach + 0.986 * mach * mach) * (area / ref_area)
        else:
            cn = 5.625 * (area / ref_area)
    else:
        cn = 0.0
    p.cn_fin = cn


def launchlug_cn(p: Part, mach: float, ref_area: float) -> None:
    """Launch lug CN (frontal area from dia_front)."""
    area = math.pi * (p.dia_front / 2.0) ** 2
    base = 5.75 * (area / ref_area)
    if mach <= 0.9:
        p.cn_fin = base
    elif mach >= 1.05:
        cp = (2.4 / (2.8 * mach ** 2 - 1.4 + 1.0)) ** 2.5000000000000004
        cp = cp * (1.2 * mach ** 2) ** 3.5000000000000004
        cp = 2.0 / (1.4 * mach ** 2) * (cp - 1.0)
        if mach <= 1.15:
            d2 = -0.21
        elif mach <= 6.0:
            d2 = -1.0 * (0.34464 - 0.14358 * mach + 0.024909 * mach ** 2
                         - 0.0015993 * mach ** 3)
        elif mach < 7.0:
            d2 = -1.0 * (0.0344 + -0.0108 * (mach - 6.0))
        else:
            d2 = 2.0 / (1.4 * mach ** 2) * (
                0.7747226539790469 * (1.0 / mach) ** 2.8
                * ((2.8 * mach ** 2 - 0.3999999999999999) / 2.4) - 1.0)
        p.cn_fin = base + 3.0 * (cp / 2.0 - d2) * (area / ref_area)
    p.cn_fin = p.cn_fin


def launchshoe_cn(p: Part, mach: float, ref_area: float) -> None:
    """Launch shoe CN (frontal area).

    The shoe contributes DRAG ONLY - no CN, no CP: the value lands
    in the protuberance drag sum, not in any CN/CP assembly.
    Validated: twostage B rows (CD +0.0231 and CP +0.19 gaps both
    close).
    """
    if mach <= 0.9:
        if mach <= 0.5:
            cn = 9.0 * (p.area / ref_area)
        else:
            cn = 4.5 * (2.446 - 1.864 * mach + 1.917 * mach ** 2) * (
                p.area / ref_area)
    elif mach >= 1.05:
        if mach <= 1.83:
            cn = 4.5 * (7.146 - 7.709 * mach + 3.604 * mach ** 2
                        - 0.546 * mach ** 3) * (
                p.area / ref_area)
        else:
            cn = 7.92 * (p.area / ref_area)
    else:
        cn = 0.0
    p.on_c = cn


def plate_cn(p: Part, mach: float, ref_area: float) -> None:
    """Inclined plate CN (angle deg, area)."""
    ang = p.angle_deg * 0.017453277777777776
    if mach <= 0.9:
        cn = (-0.0001 * p.angle_deg ** 2 + 0.0261 * p.angle_deg + 0.5856)
        cn = 0.75 * cn
        cn = cn * (p.area / ref_area)
    elif mach >= 1.05:
        cp = (2.4 / (2.8 * mach ** 2 - 1.4 + 1.0)) ** 2.5000000000000004
        cp = cp * (1.2 * mach ** 2) ** 3.5000000000000004
        cp = 2.0 / (1.4 * mach ** 2) * (cp - 1.0)
        cn = cp / 2.0 * (4.0 * math.sin(ang) ** 3)
        cn = cn * ((p.area / math.sin(ang)) / p.area)
        if mach < 1.19:
            num6 = -0.46
        elif mach <= 3.0:
            num6 = -1.0 * (1.2622 - 0.98895 * mach + 0.30409 * mach ** 2
                           - 0.033885 * mach ** 3)
        elif mach <= 5.0:
            num6 = -1.0 * (0.117 + -0.06 * ((mach - 3.0) / 2.0))
        else:
            num6 = -1.0 * (1.43 / mach ** 2)
        cn = cn + (-1.0 * num6)
        cn = 0.75 * cn
        cn = cn * (p.area / ref_area)
    else:
        cn = 0.0
    p.cn_fin = cn


# ---------------------------------------------------------------------------
# crossflow factors (used when viscous crossflow is enabled)
# ---------------------------------------------------------------------------

def crossflow_cd_factor(mach_sin_alpha: float, re_sin_alpha: float) -> float:
    """Crossflow drag coefficient factor.

    Three sequential-branch groups on ay = mach*sin(alpha) and
    a0 = RE*sin(alpha):
      1. ay <= 0.6, a0 >= 200000 (turbulent): the bucket table with the
         0.25 subcritical dip.
      2. ay <= 0.6, a0 < 200000 (laminar): no dip, 1.2 up to ay = 0.2
         then the quadratic.
      3. ay > 0.6: 1.5 up to 0.8, cubic through 1.6, else 1.2.
    """
    v = mach_sin_alpha
    a0 = re_sin_alpha
    if v <= 0.6 and a0 >= 200000.0:
        if v <= 0.1:
            ax = 1.2
        elif v <= 0.25:
            ax = 1.2 + -0.95 * ((v - 0.1) / 0.15)
        elif v <= 0.4:
            ax = 0.25
        elif v <= 0.5:
            ax = 0.25 + 1.107 * ((v - 0.4) / 0.09999999999999998)
        else:
            ax = 1.329 - 1.097 * v + 2.307 * v ** 2
    elif v <= 0.6:
        # laminar crossflow (a0 < 200000): no subcritical dip
        if v <= 0.2:
            ax = 1.2
        else:
            ax = 1.329 - 1.097 * v + 2.307 * v ** 2
    elif v <= 0.8:
        ax = 1.5
    elif v <= 1.6:
        ax = -0.5135 * v ** 3 + 2.2825 * v ** 2 - 3.5508 * v + 3.1381
    else:
        ax = 1.2
    return ax


def crossflow_cn_factor(l_over_d: float) -> float:
    """Subsonic crossflow CN per rad."""
    return 0.509 + 0.183 * math.log10(l_over_d)
