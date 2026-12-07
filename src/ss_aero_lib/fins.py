"""Fin aero methods (all seven cross-sections, both regimes).

Subsonic fin path (per-part loop of RocketModel._subsonic in aero.py):
    skin friction  fin_skin_friction -> model.cf_fin
    drag           fin_drag -> drag_a/b/c
    CN             fin_cn -> cn_visc / cn_fin slots (+ model a8/b3)
    CP             fin_cp -> x_visc / x_fin
Preprocessing:
    geometry preprocess_fin (called once from _preprocess);
    supersonic params (f_af/f_ag) and the effective body diameter
    at the fin (eff_dia) are set by _preprocess

The FinSet preprocessing outputs are documented in parts.py. Two
subtleties in the fin model: the fin RE chord (aj) is the MEAN
chord on a straight body but the exposed chord am/ah on a tapered
one, and the wedge geometry reads the mean chord, not the exposed
root chord.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .parts import Part

if TYPE_CHECKING:
    from .aero import RocketModel


def preprocess_fin(part: Part, model: RocketModel) -> None:
    """Fin geometry preprocessing (called once in preprocessing).

    Uses the fields written earlier by _preprocess
    (part.fins.eff_dia, f_af, f_ag).

    DEVIATION (documented): a span-0 fin set is treated as inert;
    the fin aero methods already no-op for count == 0. Such a set is
    only reachable through a finless Booster (the .ras loader adds
    its fin part unconditionally, with all-zero fields; every other
    fin add is guarded by root/count > 0).
    """
    f = part.fins
    if f.span == 0:
        return
    num = f.sweep_dist + f.tip_chord - f.root_chord
    straight = part.dia_rear == part.dia_front
    if straight:
        f.ae = f.root_chord
        f.af = f.tip_chord
        f.ag = f.sweep_dist
        f.ah = f.span
        f.ad = part.x_station
    else:
        # fins on a tapered body: shift to the exposed panel
        if f.span == 0 or f.sweep_dist == 0:
            num2 = 0.0
        else:
            num2 = ((part.dia_rear - f.eff_dia) / 2.0) / (f.span / f.sweep_dist)
        if f.span == 0 or num == 0:
            num3 = 0.0
        else:
            num3 = ((part.dia_rear - f.eff_dia) / 2.0) / (f.span / num)
        f.ae = num2 + f.root_chord - num3
        f.af = f.tip_chord
        f.ag = num2 + f.sweep_dist
        f.ah = f.span + (part.dia_rear - f.eff_dia) / 2.0
        f.ad = part.x_station - num2
    f.k = (f.sweep_dist / 2.0 + num / 2.0
           + (f.tip_chord - num)) * f.span
    if straight:
        f.am = f.k
    else:
        f.am = (f.ag / 2.0 + (num3 + num) / 2.0
                + (f.af - (num3 + num))) * f.ah
    f.l = (f.k
           + (((f.sweep_dist / f.span) * (part.dia_rear / 2.0) / 2.0
               - (num / f.span) * (part.dia_rear / 2.0) / 2.0)
              + f.root_chord) * (part.dia_rear / 2.0))
    f.m = math.atan(f.sweep_dist / f.span)
    cs = f.cross_section
    if cs in ("Double Wedge", "Hexagonal", "Single Wedge",
              "Hexagonal Blunt Base", "Biconvex"):
        d = f.fx1 / ((f.root_chord + f.tip_chord) / 2.0)
    elif cs == "Subsonic NACA":
        d = 0.25
    elif cs in ("Rounded", "Square"):
        d = 0.0
    else:
        d = 0.0    # unassigned local defaults to 0
    if f.m >= 0:
        value = (f.sweep_dist + d * f.tip_chord
                 - d * f.root_chord) / f.span
    else:
        value = (-f.sweep_dist + d * f.tip_chord
                 - d * f.root_chord) / f.span
    f.n = math.atan(value)
    if straight:
        f.o = (2.0 * f.span) ** 2 / (2.0 * f.k)
        f.p = f.tip_chord / f.root_chord
        # the fin RE length aj is the MEAN chord, not the root chord
        # (the fin skin friction and r = thickness/aj in the reuse
        # block use the same mean chord); the exposed root chord
        # stays in f.ae for the CN/CP methods - validated:
        # twostage B CP.
        f.mean_chord = f.k / f.span
        f.aj = f.mean_chord
    else:
        f.o = (2.0 * f.ah) ** 2 / (2.0 * f.am)
        f.p = f.af / f.ae
        f.mean_chord = f.k / f.span
        f.aj = f.am / f.ah                   # mean exposed chord
    # reuse block: exposed-panel values for the supersonic methods
    # (f_ag here is the 1-degree-line offset from _preprocess,
    # not the sweep distance).
    num4 = f.ag + f.af - f.ae
    if f.ah == 0 or f.ag == 0:
        num5 = 0.0
    else:
        num5 = f.f_ag / (f.ah / f.ag)
    if f.ah == 0 or num4 == 0:
        num6 = 0.0
    else:
        num6 = f.f_ag / (f.ah / num4)
    f.f_ah = f.ae - num5 + num6
    f.f_ai = f.af
    f.f_aj = f.ag - num5
    f.f_ak = f.ah - f.f_ag
    f.f_al = f.ad + num5
    f.f_am = (f.f_aj / 2.0 + (num4 - num6) / 2.0
              + (f.f_ai - (num4 - num6))) * f.f_ak
    f.f_an = (2.0 * f.f_ak) ** 2 / (2.0 * f.f_am)
    f.f_ao = f.f_ai / f.f_ah
    if f.f_ao > 1.0:
        f.f_ao = 1.0
    f.f_ap = f.f_am / f.f_ak
    f.r = f.thickness / f.aj
    if cs == "Square":
        part.surface_finish = -1.0
    f.s = f.fx1
    f.u = f.fx3
    # wedge geometry reads the MEAN chord, not the exposed root chord
    # (validated: twostage S supersonic CD exact with the mean-chord
    # Hexagonal x; 2RB t=9 le_wave closes with it too).
    sae = f.mean_chord
    if cs == "Double Wedge":
        if f.s == sae:
            f.s = sae - 0.01
        if f.s == 0:
            f.s = 0.01
        f.u = sae - f.s
        f.t = 0.0
        f.x = (sae / f.s) / (1.0 - f.s / sae)
    elif cs == "Biconvex":
        f.x = 5.33333333333333
        f.s = sae / 2.0
        f.u = f.s
        f.t = 0.0
    elif cs == "Subsonic NACA":
        f.x = 5.33333333333333
    elif cs == "Hexagonal":
        if f.s == 0:
            f.s = 0.01
        if f.u == 0:
            f.u = 0.01
        f.t = sae - f.s - f.u
        f.x = sae * (sae - f.t) / (f.s * f.u)
    elif cs == "Single Wedge":
        f.x = 1.0
        f.s = sae
        f.u = 0.0
        f.t = 0.0
    elif cs == "Hexagonal Blunt Base":
        if f.s == 0:
            f.s = 0.01
        f.t = sae - 2.0 * f.s
        f.x = sae * (sae - f.t) / (f.s * f.s)
        f.u = 0.0
        f.t = sae - f.s
    elif cs == "Rounded":
        f.x = 5.33333333333333
    elif cs == "Square":
        f.x = 5.33333333333333


def fin_skin_friction(part: Part, model: RocketModel, re: float,
                      body_len: float, mach: float) -> float:
    """Fin Cf -> model.cf_fin.

    Gates on the part surface finish (-1 = forced turbulent; set
    for Square cross-sections by preprocessing or globally by the
    model option), NOT on the model flag. Latches the fin
    transition state 1 -> 2 when the fin boundary layer goes
    turbulent.
    """
    f = part.fins
    num2 = re * (f.aj / body_len)
    num3 = num2
    num4 = 10000.0 * (f.aj / body_len)
    if num3 < num4:
        num3 = num4
    if num3 <= 0.0:
        # count-0 fin part (finless Booster): aj = 0 -> num3 = 0.
        # C# float division gives +Infinity here (no exception); the
        # value is unused downstream because the fin drag/CN/CP
        # methods no-op for count == 0. Mirror it instead of crashing.
        return float("inf")
    if model.roughness > 0:
        value = f.aj / model.roughness
        if mach < 1.0:
            num5 = (34.8 + 7.2 * mach) * value ** 1.056
        elif mach < 2.0:
            num5 = (42.0 + 47.6 * (mach - 1.0)) * value ** 1.056
        elif mach < 3.0:
            num5 = (89.6 + 90.4 * (mach - 2.0)) * value ** 1.056
        else:
            num5 = 180.0 * value ** 1.056
        if num5 > 2580000.0 or part.surface_finish == -1.0:
            if num3 >= num5:
                num3 = num5
        else:
            if num5 < 182500.0 and num3 >= num5:
                num3 = num5
            if 182500.0 <= num5 <= 2580000.0:
                if 182500.0 <= num3 < 500000.0:
                    num3 = 182500.0
                if num3 >= 500000.0:
                    num3 = 2580000.0
    if part.surface_finish == -1.0 or num3 >= 500000.0:
        if part.surface_finish == -1.0:
            cf = 0.455 / math.log10(num3) ** 2.58
        else:
            cf = 0.455 / math.log10(num3) ** 2.58 - 1700.0 / num3
        if part.transition_state == 1:
            part.transition_state = 2
    else:
        cf = 1.328 / math.sqrt(num3)
    if mach >= 1.05:
        if 1.05 <= mach <= 2.0:
            cf = cf * (1.0 - 0.256 * (mach - 1.0))
        if 2.0 < mach <= 10.0:
            cf = cf / (1.0 + 0.144 * mach * mach) ** 0.65
        if mach > 10.0:
            cf = cf * 0.1691
    return cf


def fin_drag(part: Part, model: RocketModel, mach: float, re: float,
             body_len: float) -> None:
    """Fin drag -> drag_a/b/c.

    Uses model.cf_fin (set by fin_skin_friction immediately
    before, order matters) and forced_turbulent for the
    Rounded/Square RE scaling.
    """
    f = part.fins
    if f.count == 0 or f.k == 0 or f.l == 0:
        part.drag_a = 0.0
        part.drag_b = 0.0
        part.drag_c = 0.0
        return
    if mach <= 0.25:
        num = 1.044 * math.cos(f.n) ** 0.28
    elif mach <= 0.6:
        num = (1.044 + 0.231 * (mach - 0.25)) * math.cos(f.n) ** 0.28
    elif mach <= 0.9:
        num = (1.125 + 0.634 * (mach - 0.6)) * math.cos(f.n) ** 0.28
    else:
        num = 1.0
    cs = f.cross_section
    cf = model.cf_fin
    if cs == "Subsonic NACA":
        n = 2.0 * cf * ((1.0 + 2.0 * f.r) + 100.0 * f.r ** 4)
    elif cs in ("Biconvex", "Single Wedge"):
        n = 2.0 * cf * (1.0 + 1.2 * f.r + 100.0 * f.r ** 4)
    elif cs == "Rounded":
        n = 0.02 + 0.02 * ((f.r - 0.04) / 0.04)
        n = n - 0.29 * (f.thickness * f.ah / f.am)
        if model.forced_turbulent:
            num2 = re * (f.aj / body_len)
            num3 = 10000.0 * (f.aj / body_len)
            if num2 < num3:
                num2 = num3
            if num2 <= 500000.0:
                n = n * 2.7
            elif num2 < 2580000.0:
                n = n * (2.7 + -8.173076923076924e-07 * (num2 - 500000.0))
    elif cs == "Square":
        n = 0.028 + 0.06 * ((f.r - 0.032) / 0.068)
        n = n - 0.29 * (f.thickness * f.ah / f.am)
        if model.forced_turbulent:
            num5 = re * (f.aj / body_len)
            num6 = 10000.0 * (f.aj / body_len)
            if num5 < num6:
                num5 = num6
            if num5 <= 500000.0:
                n = n * 2.7
            elif num5 < 2580000.0:
                n = n * (2.7 + -8.173076923076924e-07
                         * (num5 - 500000.0))
    elif cs in ("Double Wedge", "Hexagonal", "Hexagonal Blunt Base"):
        num8 = f.fx1 / f.mean_chord
        if num8 < 0.3:
            n = 2.0 * cf * ((1.0 + 2.0 * f.r) + 100.0 * f.r ** 4)
        else:
            n = 2.0 * cf * (1.0 + 1.2 * f.r + 100.0 * f.r ** 4)
    else:
        n = 0.0    # unknown cross-section strings contribute nothing
    n = n * ((f.am * f.count) / model.ref_area) * num
    part.drag_a = n
    part.drag_b = n * ((f.l - f.am) * f.count) / (f.am * f.count)
    if cs in ("Single Wedge", "Hexagonal Blunt Base", "Square", "Rounded"):
        part.drag_c = 0.29 * (f.thickness * f.ah * f.count) / model.ref_area
    else:
        part.drag_c = 0.0


def fin_cn(part: Part, model: RocketModel) -> None:
    """Fin CN -> cn_visc / cn_fin slots.

    Note the two different pi constants: 3.14159 in the
    viscous-crossflow branch, 3.141592653589793 in the potential
    branch. Kept exactly.
    """
    f = part.fins
    if f.count == 0 or f.k == 0 or f.l == 0:
        part.cn_visc = 0.0
        part.cn_fin = 0.0
        return
    cc = model.nose_front_dia
    ce = model.ref_area
    if model.viscous_crossflow:
        num = math.sqrt((f.ag + 0.5 * f.af - 0.5 * f.ae) ** 2
                        + f.ah ** 2)
        num2 = 16.0 * (f.ah / cc) ** 2
        num2 = num2 / (1.0 + math.sqrt(
            1.0 + (2.0 * num / (f.ae + f.af)) ** 2))
        if f.count == 3:
            num2 *= 0.866
        elif f.count == 5:
            num2 *= 1.5388
        elif f.count == 6:
            num2 *= 1.7321
        elif f.count == 7:
            num2 *= 2.1906
        elif f.count == 8:
            num2 *= 2.4142
        x = (f.eff_dia / 2.0) / (f.eff_dia / 2.0 + f.ah)
        model.a8 = 1.0 + 0.803 * x + 0.201 * x * x
        model.b3 = (x + 1.0) ** 2 - model.a8
        part.cn_visc = (model.a8 * num2
                        * (3.14159 * (cc / 2.0) ** 2 / ce))
        part.cn_fin = (model.b3 * num2
                       * (3.14159 * (cc / 2.0) ** 2 / ce))
    else:
        num = math.sqrt((f.ag + 0.5 * f.af - 0.5 * f.ae) ** 2
                        + f.ah * f.ah)
        num2 = 4.0 * f.count * (f.ah / cc) ** 2
        num2 = num2 / (1.0 + math.sqrt(
            1.0 + (2.0 * num / (f.ae + f.af)) ** 2))
        if f.count < 2.5 or f.count > 4.5:
            d = 0.5
        else:
            d = 1.0
        model.a8 = 1.0 + d * (f.eff_dia / 2.0) / (f.ah + f.eff_dia / 2.0)
        model.b3 = 0.0
        part.cn_visc = (model.a8 * num2
                        * (3.141592653589793 * (cc / 2.0) ** 2 / ce))
        part.cn_fin = 0.0


def fin_cp(part: Part, model: RocketModel) -> None:
    """Fin CP -> x_visc / x_fin.

    s = x of the panel root LE + Barrowman MAC quarter-chord arm
    (verified against the RASAero II Users Manual fin CP formula).
    """
    f = part.fins
    if f.count == 0 or f.k == 0 or f.l == 0:
        part.x_visc = 0.0
        part.x_fin = 0.0
        return
    num = f.ag * (f.ae + 2.0 * f.af) / (3.0 * (f.ae + f.af))
    num = num + (1.0 / 6.0) * ((f.ae + f.af)
                               - f.ae * f.af / (f.ae + f.af))
    part.x_visc = f.ad + num
    if model.viscous_crossflow:
        part.x_fin = f.ad + 0.25 * f.ae
    else:
        part.x_fin = 0.0
