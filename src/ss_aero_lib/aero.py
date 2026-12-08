"""Aero engine: RocketModel, the stateful per-state aero core.

Structure (dispatch by Mach regime):
  - set_alpha(deg): angle of attack setter (deg, sign kept)
  - compute(mach, alt): public entry point (altitude -1 = sea level)
  - geometry preprocessing (surface finish, fin effective dia,
    fin set numbering, supersonic fin params, per-type wetted areas;
    the transonic RE-snapshot tail is not implemented)
  - RE helper (Atmosphere + Mach-alt table)
  - base drag table
  - subsonic c(mach,alt), M <= 0.9: full aggregation including
    fins (fin methods in fins.py) and BOTH CN/CP aggregation branches
    (potential-flow and viscous crossflow, the latter with the 4-deg
    CNa/CP recompute)
  - supersonic a(mach,alt), M >= 1.05: nose wave drag / CN / CP,
    expansion and reducer wave drag / CN / CP, boattail wave drag,
    fin friction / LE wave / base / LE drag / CN / CP /
    Newtonian theory, LE-drag selection and the Newtonian swap, the
    unconditional viscous crossflow, drag sums and axis transforms
    (methods in supersonic.py)
  - transonic, 0.9 < M < 1.05: M 0.9 / M 1.05
    snapshots and the transonic blend (drag peak branches, CN/CP
    blends, axis transforms, per-part blends)
  - per-part body helpers in subsonic.py (wetted areas, skin
    friction, nose / expansion / reducer CN+CP, rail guide, launch
    lug, launch shoe, plate)
  - fin methods in fins.py (preprocessing, skin friction, drag,
    CN, CP)
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import cast

from . import fins, subsonic, supersonic
from .atmosphere import Atmosphere
from .parts import Part
from .results import AeroResult

DEG2RAD = math.pi / 180.0


class RocketModel:
    """Stateful aero engine: geometry in, coefficients out.

    Thread safety: NOT thread-safe. The model keeps alpha state and
    per-compute scratch fields, so concurrent
    set_alpha()/compute() calls on one instance race. Use one instance
    per thread (models are cheap to build), or serialize access.
    """

    def __init__(self, parts: Iterable[Part]) -> None:
        self.parts: list[Part] = list(parts)
        self.atmos: Atmosphere = Atmosphere()
        self.mach_alt_table: list[tuple[float, float]] = []          # (mach, alt)

        # OpenRocket import extras (see mass.py / ork.py): the airframe
        # mass and CG the file's own component data yields, and the motors
        # the design mounts as (designation, CG station in inches) - their
        # mass is in the .eng data, not the .ork
        self.ork_warnings: list[str] = []
        self.mass_items: list = []              # mass.MassItem records, SI
        self.airframe_mass_lb: float = 0.0
        self.airframe_cg_in: float = 0.0        # from the nose tip
        self.mounted_motors: list[tuple[str, float]] = []

        self.viscous_crossflow: bool = False
        self.roughness: float = 0.0
        self.forced_turbulent: bool = False
        self.max_mach: float = 3.0
        # alpha state
        self.alpha_deg: float = 0.0              # |alpha|, deg
        self.alpha_sign: float = 1.0
        self.alpha_rad: float = 0.0
        # geometry cache
        self._done = False
        self.body_len: float = 0.0
        self.reducer_angle_deg: float = 0.0
        self.reducer_h: float = 0.0
        self.max_dia: float = 0.0
        self.ref_area: float = 0.0               # in^2
        self.base_dia: float = 0.0
        self.boattail_rear_dia: float | None = None     # None -> base_dia, see below
        self.nose_front_dia: float = 0.0         # nose BASE dia
        self.wetted_total: float = 0.0           # sum of part wetted areas
        self.crossflow_area: float = 0.0         # sum of planform terms
        self.crossflow_centroid: float = 0.0
        # per-compute state
        self.re: float = 0.0
        self.cf_body: float = 0.0
        self.cf_fin: float = 0.0
        self.a8: float = 0.0                     # fin interference factor
        self.b3: float = 0.0                     # fin viscous factor
        self.fin_super_c: float = 0.0
        self.nose_wave_drag: float = 0.0         # NOT reset per compute:
                                                 # stale without a nose
        self.boattail_wave: float = 0.0
        # viscous-crossflow state
        self.crossflow_mach: float = 0.0         # mach*sin(alpha)
        self.crossflow_re: float = 0.0           # RE*sin(alpha)
        self.crossflow_cd: float = 0.0
        self.crossflow_cn: float = 0.0
        self.crossflow_arm: float = 0.0          # crossflow centroid

        self.cd: float = 0.0
        self.cd_po: float = 0.0
        self.cd_pon: float = 0.0
        self.ca_po: float = 0.0
        self.ca_pon: float = 0.0
        self.cn: float = 0.0
        self.cn_visc: float = 0.0
        self.cn_pot: float = 0.0
        self.cp: float = 0.0
        self.cp_0_4: float = 0.0
        self.cna_0_4: float = 0.0
        self.cl: float = 0.0                     # CL power-on
        self.cl_po: float = 0.0                   # CL power-off
        self.base_drag: float = 0.0
        # transonic snapshots, refreshed by
        # _transonic_snapshots before every blend
        self.s09_cd: float = 0.0                  # CD at M 0.9
        self.s09_cd_base: float = 0.0             # CD + base at M 0.9
        self.s09_cna04: float = 0.0               # CNa(0-4) at M 0.9
        self.s09_cp04: float = 0.0                # CP(0-4) at M 0.9
        self.s09_cn_pot: float = 0.0
        self.s09_cn_visc: float = 0.0
        self.s09_cn: float = 0.0
        self.s09_cp: float = 0.0
        self.s09_ae_copy: float = 0.0             # CN copy for the pon axes
        self.s09_ca_pon: float = 0.0
        self.s09_ac_copy: float = 0.0             # CN copy for the po axes
        self.s09_ca_po: float = 0.0
        self.s105_cd: float = 0.0                 # CD at M 1.05
        self.s105_cd_base: float = 0.0
        self.s105_cna04: float = 0.0
        self.s105_cp04: float = 0.0
        self.s105_cn_pot: float = 0.0
        self.s105_cn_visc: float = 0.0
        self.s105_cn: float = 0.0
        self.s105_cp: float = 0.0
        self.s105_ae_copy: float = 0.0
        self.s105_ca_pon: float = 0.0
        self.s105_ac_copy: float = 0.0
        self.s105_ca_po: float = 0.0
        self.s09_cd_10425: float = 0.0            # s09_cd * 1.0425
        self.s09_cd_base_10425: float = 0.0       # s09_cd_base * 1.0425
        self.s09_ca_po_10425: float = 0.0         # s09_ca_po * 1.0425
        self.s09_ca_pon_10425: float = 0.0        # s09_ca_pon * 1.0425

    # ---------------- public API ------------------------------------------
    def set_alpha(self, alpha_deg: float) -> None:
        """Set angle of attack (deg, sign kept)."""
        if self.alpha_deg * self.alpha_sign != alpha_deg:
            self.alpha_deg = abs(alpha_deg)
            self.alpha_sign = -1.0 if alpha_deg < 0 else 1.0
            self.alpha_rad = self.alpha_deg * math.pi / 180.0

    def set_launch_site(self, altitude_ft: float = 0.0, pressure_inhg: float = 0.0) -> None:
        """Launch site elevation (ft) and barometric pressure
        (in-Hg; 0 = standard). Temperature via set_site_temperature;
        the density/temperature offsets refresh once both are set
        (see Atmosphere)."""
        self.atmos.set_elevation_pressure(altitude_ft, pressure_inhg)

    def set_site_temperature(self, temp_f: float) -> None:
        """Launch-site temperature (deg F)."""
        self.atmos.set_temperature_f(temp_f)

    def compute(self, mach: float, altitude: float = -1.0) -> AeroResult:
        """Compute the aero coefficients at one state.
        altitude -1 = sea level."""
        if mach < 0.01:
            mach = 0.01
        if mach > self.max_mach:
            mach = self.max_mach
        self._dispatch(mach, altitude)
        r = AeroResult()
        r.mach = mach
        r.alpha = self.alpha_deg * self.alpha_sign
        r.re = self.re
        r.cd = self.cd
        r.cd_power_off = self.cd_po
        r.cd_power_on = self.cd_pon
        r.ca_power_off = self.ca_po
        r.ca_power_on = self.ca_pon
        # SSAeroLib applies the alpha sign to CN/CL here.
        s = self.alpha_sign
        r.cl = self.cl * s
        r.cl_power_off = self.cl_po * s
        r.cn = self.cn * s
        r.cn_viscous = self.cn_visc * s
        r.cn_potential = self.cn_pot * s
        r.cp = self.cp
        r.cp_0_4 = self.cp_0_4
        r.cn_alpha_0_4 = self.cna_0_4
        return r

    # ---------------- geometry preprocessing --------------------------
    def _preprocess(self):
        self.body_len = 0.0
        self.reducer_angle_deg = 0.0
        for p in self.parts:
            if p.kind in ("NoseCone", "BodyTube", "Expansion", "Reducer"):
                self.body_len += p.length
                if p.kind == "Reducer":
                    # dia_front = FRONT dia, dia_rear = REAR dia
                    self.reducer_h = p.dia_front
                    self.reducer_angle_deg = (math.atan(
                        ((p.dia_front - p.dia_rear) / 2.0) / p.length)
                        * 57.29577951308232)
                else:
                    self.reducer_h = 0.0
                    self.reducer_angle_deg = 0.0
        d = 0.0
        for p in self.parts:
            d = max(d, p.dia_rear, p.dia_front)
        # base diameter: REAR dia of the last axial part
        for p in self.parts:
            if p.kind in ("NoseCone", "BodyTube", "Expansion", "Reducer", "BoatTail"):
                self.base_dia = p.dia_rear
        # boattail rear dia: not derived from the parts list. Default
        # to the base diameter (flat base -> full base drag); override
        # for boattails.
        if self.boattail_rear_dia is None:
            self.boattail_rear_dia = self.base_dia
        # surface finish option on every part
        bk = -1.0 if self.forced_turbulent else 0.0
        for p in self.parts:
            p.surface_finish = bk
        # nose BASE diameter (nose convention)
        self.nose_front_dia = self.parts[0].dia_front if self.parts else 0.0
        self.max_dia = d
        self.ref_area = 3.14159 * (self.max_dia / 2.0) ** 2

        # effective body diameter at each fin set
        for p in self.parts:
            if p.kind == "Fins":
                f = p.fins
                if p.dia_rear == p.dia_front:
                    f.eff_dia = p.dia_rear
                else:
                    value = 0.0
                    d2 = p.x_station
                    d3 = p.dia_rear
                    for q in self.parts:
                        if (q.x_station > d2
                                and q.x_station < p.x_station + f.root_chord
                                and q.kind != "Fins"):
                            value = ((q.x_station - d2) * 1.0471975511965976
                                     * ((d3 / 2.0) ** 2
                                        + (d3 / 2.0) * (q.dia_rear / 2.0)
                                        + (q.dia_rear / 2.0) ** 2))
                            d2 = q.x_station
                            d3 = q.dia_rear
                    value = value + (p.x_station + f.root_chord - d2) * 1.0471975511965976 * (
                        (d3 / 2.0) ** 2
                        + (d3 / 2.0) * (p.dia_front / 2.0)
                        + (p.dia_front / 2.0) ** 2)
                    f.eff_dia = 2.0 * math.sqrt(
                        value / (3.141592653589793 * f.root_chord))
        # fin set numbering
        n = 0
        for p in self.parts:
            if p.kind == "Fins":
                n += 1
                p.fins.fin_set_number = n
        # supersonic fin params
        if self.parts:
            nose = self.parts[0]
            for p in self.parts:
                if p.kind == "Fins":
                    f = p.fins
                    # x/0 -> +/-Infinity (never an exception). Reached
                    # by stage-1 (booster) models: parts[0] is the
                    # shoulder Expansion, whose front dia is 0 when the
                    # file's Booster RailGuideDiameter zeroes
                    # InsideDiameter -> f_af = +inf, the > 10 branch
                    # fires and f_ag = tan(1 deg) * 10 * 0 = 0.
                    num = p.x_station - nose.length
                    den = nose.dia_front
                    if den != 0.0:
                        f.f_af = num / den
                    elif num > 0.0:
                        f.f_af = math.inf
                    elif num < 0.0:
                        f.f_af = -math.inf
                    else:
                        f.f_af = math.nan
                    if f.f_af > 10.0:
                        f.f_ag = math.tan(0.017453277777777776) \
                            * 10.0 * nose.dia_front
                    else:
                        f.f_ag = math.tan(0.017453277777777776) \
                            * (p.x_station - nose.length)

        # per-type preprocessing (wetted areas, fin geometry)
        for p in self.parts:
            if p.kind == "NoseCone":
                subsonic.nose_wetted(p, self.ref_area)
            elif p.kind == "BodyTube":
                subsonic.tube_wetted(p, self.ref_area)
            elif p.kind == "Expansion":
                subsonic.expansion_wetted(p, self.ref_area)
            elif p.kind == "Reducer":
                subsonic.reducer_wetted(p, self.ref_area)
            elif p.kind == "Fins":
                fins.preprocess_fin(p, self)
                # fins contribute no wetted area
        self.wetted_total = sum(p.wetted for p in self.parts)
        # crossflow planform sums (used by the viscous branch)
        self.crossflow_area = sum(p.planform for p in self.parts)
        if self.crossflow_area != 0:
            self.crossflow_centroid = (
                sum(p.planform * p.centroid for p in self.parts)
                / self.crossflow_area)
        # preprocessing tail: fin transition flags reset; the
        # transonic RE-snapshot computes are not implemented (they
        # only feed the transonic snapshots and end in the same
        # resets)
        for p in self.parts:
            if p.kind == "Fins":
                p.transition_state = 1
                p.le_supersonic = 1
        self._done = True

    # ---------------- RE helper --------------------------------
    def _reynolds(self, mach: float, length_in: float, alt: float) -> float:
        """RE = mach * sos(alt) * (length_in/12) / nu(alt); alt interpolated
        from the Mach-altitude table when present."""
        a2 = alt
        if self.mach_alt_table:
            lo = (0.0, 0.0)
            hi = (25.0, 0.0)
            for row in self.mach_alt_table:
                if mach < row[0]:
                    hi = row
                    break
                lo = row
                hi = (hi[0], row[1])
            if hi[0] == lo[0]:
                a2 = hi[1]
            else:
                a2 = lo[1] + (hi[1] - lo[1]) * ((mach - lo[0]) / (hi[0] - lo[0]))
        sos = self.atmos.speed_of_sound(a2)
        nu = self.atmos.kinematic_viscosity(a2)
        return mach * sos * (length_in / 12.0) / nu

    # ---------------- base drag --------------------------------
    def _base_drag(self, mach: float) -> float:
        """Base drag coefficient on ref area."""
        if mach >= 7.5:
            cdb = 2.0 / (1.4 * mach ** 2) * (0.7747226539790469
                                             * (1.0 / mach) ** 2.8
                                             * ((2.8 * mach ** 2 - 0.3999999999999999) / 2.4)
                                             - 1.0)
            cdb = -cdb
        elif mach >= 4.387:
            cdb = 2.0 / (1.4 * mach ** 2) * (0.7747226539790469
                                             * (1.0 / mach) ** 2.8
                                             * ((2.8 * mach ** 2 - 0.3999999999999999) / 2.4)
                                             - 1.0)
            cdb = -cdb
            cdb = (-0.13413327894395483 * (mach - 4.387) + 1.4175568973525314) * cdb
        elif mach >= 3.85:
            cdb = 0.09 + (mach - 3.85) * -0.025512104
        elif mach >= 3.0:
            cdb = 0.1236 + (mach - 3.0) * -0.039529412
        elif mach >= 2.45:
            cdb = 0.166 + (mach - 2.45) * -0.077090909
        elif mach >= 1.97:
            cdb = 0.1478 + (mach - 1.97) * 0.037916667
        elif mach >= 1.1935:
            cdb = 0.1478
        elif mach >= 1.0:
            cdb = 0.1607 + (mach - 1.0) * -0.066666667
        elif mach >= 0.925:
            cdb = 0.0931 + (mach - 0.925) * 0.901333333
        elif mach >= 0.58:
            cdb = 0.0547 + (mach - 0.58) * 0.111304348
        else:
            cdb = 0.0547
        if self.base_dia == 0.0:
            cdb = 0.0
        else:
            # boattail_rear_dia is resolved from None in _preprocess,
            # which always runs before this helper
            cdb = (-cdb) * (3.141592653589793 * (cast(float, self.boattail_rear_dia) / 2.0) ** 2
                            / (3.14159 * (self.base_dia / 2.0) ** 2))
            cdb = cdb * (3.141592653589793 * (self.base_dia / 2.0) ** 2 / self.ref_area)
        return cdb

    # ---------------- dispatcher --------------------------------
    def _dispatch(self, mach: float, alt: float):
        """Dispatch by Mach regime (0.9 / 1.05 boundaries)."""
        if mach < 0.01:
            mach = 0.01
        if not self._done:
            self._preprocess()
        if mach <= 0.9:
            self._subsonic(mach, alt)
        elif mach < 1.05:
            self._transonic(mach, alt)
        else:
            self._supersonic(mach, alt)

    # ---------------- subsonic ---------------------------------
    def _subsonic(self, mach: float, alt: float):
        """Subsonic compute, M <= 0.9. Fins included (fins.py); both
        the potential-flow and viscous-crossflow aggregation branches
        are implemented."""
        for p in self.parts:
            p.reset()

        # RE and body skin friction
        self.re = self._reynolds(mach, self.body_len, alt)
        self.cf_body = subsonic.skin_friction(
            self.re, self.body_len, mach, self.roughness,
            self.forced_turbulent)

        # skin friction drag components (s, t) and boattail term (r)
        l_over_d = self.body_len / self.max_dia
        s = self.cf_body * self.wetted_total
        t = (self.cf_body * self.wetted_total
             * (60.0 / l_over_d ** 3 + 0.0025 * l_over_d))
        r = (0.029 * (self.base_dia / self.max_dia) ** 3
             / math.sqrt(s + t)
             * (3.14159 * (self.max_dia / 2.0) ** 2 / self.ref_area))

        # per-part CN / CP / drag (document part order)
        for i, p in enumerate(self.parts):
            if p.kind == "NoseCone":
                # power-law nose adjusts the skin-friction term
                if p.nose_shape == "Power Law" and 0.0 <= p.nose_power <= 1.0:
                    if p.nose_power <= 0.1:
                        t = 0.8 + -30.000000000000007 * (p.nose_power - 0.1)
                    if 0.1 < p.nose_power <= 0.3:
                        t = 0.2 + (t - 0.2) / 0.19999999999999998 * (p.nose_power - 0.1)
                aft = subsonic.nose_aft_length(self.parts, i)
                subsonic.nose_cn(p, aft, self.viscous_crossflow, self.ref_area)
                subsonic.nose_cp(p, aft, self.viscous_crossflow)
            elif p.kind == "BodyTube":
                pass
            elif p.kind == "Expansion":
                aft = subsonic.nose_aft_length(self.parts, i) \
                    if self.viscous_crossflow else 0.0
                subsonic.expansion_cn(p, aft, self.viscous_crossflow,
                                      self.nose_front_dia, self.ref_area)
                subsonic.expansion_cp(p)
            elif p.kind == "Reducer":
                subsonic.reducer_cn(p, self.nose_front_dia, self.ref_area)
                subsonic.reducer_cp(p)
            elif p.kind == "Fins":
                # order matters: skin friction sets cf_fin
                # before drag uses it
                self.cf_fin = fins.fin_skin_friction(
                    p, self, self.re, self.body_len, mach)
                fins.fin_drag(p, self, mach, self.re, self.body_len)
                fins.fin_cn(p, self)
                fins.fin_cp(p, self)
            elif p.kind == "RailGuide":
                subsonic.railguide_cn(p, mach, self.ref_area)
            elif p.kind == "LaunchLug":
                subsonic.launchlug_cn(p, mach, self.ref_area)
            elif p.kind == "LaunchShoe":
                subsonic.launchshoe_cn(p, mach, self.ref_area)
            elif p.kind == "Plate":
                subsonic.plate_cn(p, mach, self.ref_area)

        # drag sums (cj/ck/cl only get contributions from fin drag;
        # dd/de are boattail areas, zero without fins)
        cj = sum(p.drag_a for p in self.parts)
        ck = sum(p.drag_b for p in self.parts)
        cl_ = sum(p.drag_c for p in self.parts)
        dd = sum(p.area_a4 for p in self.parts)
        de = sum(p.area_a5 for p in self.parts)
        dh = sum(p.on_a + p.on_b + p.on_c + p.on_d for p in self.parts)
        df = (s + t) * dd / self.ref_area if dd != 0 else 0.0
        dg = (s + t + r) * de / self.ref_area if de != 0 else 0.0
        dh += df + dg
        self.cd = s + t + r + cj + ck + cl_ + dh
        cd_total = self.cd

        # base drag, CA power-on
        self.base_drag = self._base_drag(mach)
        ca_total = self.cd + self.base_drag

        # CN / CP aggregation
        g = self.alpha_rad
        cp_sum = sum(p.cn_pot + p.cn_visc + p.cn_fin for p in self.parts)
        ci = sum(p.cn_pot * p.x_pot + p.cn_visc * p.x_visc
                 + p.cn_fin * p.x_fin for p in self.parts)
        if self.viscous_crossflow:
            # viscous crossflow (after base drag, before aggregation):
            #   ay = mach*sin(g), a0 = RE*sin(g) -> crossflow Cd factor,
            #   crossflow CN factor; aj = viscous crossflow CN
            #   (cn factor * cd factor); aw = crossflow centroid
            ay = mach * math.sin(g)
            a0 = self.re * math.sin(g)
            ax = subsonic.crossflow_cd_factor(ay, a0)
            az = subsonic.crossflow_cn_factor(self.body_len / self.max_dia)
            aj = (az * ax * (self.crossflow_area / self.ref_area)
                  * math.sin(g) ** 2)
            aw = self.crossflow_centroid
            self.crossflow_mach = ay
            self.crossflow_re = a0
            self.crossflow_cd = ax
            self.crossflow_cn = az
            self.crossflow_arm = aw
            # ba aggregation: aa = g*sum (potential), ag = aa + aj
            aa = g * cp_sum
            self.cn = aa + aj
            self.cn_pot = aa
            self.cn_visc = aj
            if g == 0.0:
                self.cp = ci / cp_sum if cp_sum != 0 else 0.0
            else:
                cr = g * ci + aj * aw
                self.cp = cr / self.cn
            # 4-deg recompute: CNa(0-4) and CP(0-4)
            f = 0.0698131111111111            # this.f = 4 deg in rad
            ay4 = mach * math.sin(f)
            a04 = self.re * math.sin(f)
            ax4 = subsonic.crossflow_cd_factor(ay4, a04)
            ak = (az * ax4 * (self.crossflow_area / self.ref_area)
                  * math.sin(f) ** 2)
            ah = cp_sum * f + ak              # CN at 4 deg
            self.cna_0_4 = ah / f
            cr4 = f * ci + ak * aw
            self.cp_0_4 = cr4 / ah if ah != 0 else 0.0
        else:
            # potential-flow branch
            self.cn = cp_sum * g
            self.cp = ci / cp_sum if cp_sum != 0 else 0.0
            self.cn_pot = self.cn
            self.cn_visc = 0.0
            self.cna_0_4 = cp_sum
            self.cp_0_4 = self.cp

        # axis transformations (tail of c()):
        #   j = CD/cos^2 (CA po), p = CN*sin + CA_po*cos (CD po),
        #   l = (CD+base)/cos^2 (CA pon), z = CN*cos - CA_pon*sin (CL),
        #   q = CN*sin + CA_pon*cos (CD pon)
        # (common to both branches; uses the TOTAL CN including the
        # viscous crossflow part)
        self.ca_po = cd_total / math.cos(g) ** 2
        self.cd_po = self.cn * math.sin(g) + self.ca_po * math.cos(g)
        self.ca_pon = ca_total / math.cos(g) ** 2
        self.cl_po = self.cn * math.cos(g) - self.ca_po * math.sin(g)
        self.cl = self.cn * math.cos(g) - self.ca_pon * math.sin(g)
        self.cd_pon = self.cn * math.sin(g) + self.ca_pon * math.cos(g)

    # ---------------- supersonic --------------------------------
    def _supersonic(self, mach: float, alt: float):
        """Supersonic compute, M >= 1.05. Nose / expansion / reducer /
        fins / boattail supersonic methods (supersonic.py, fins.py),
        the unconditional viscous crossflow, drag sums and axis
        transforms."""
        for p in self.parts:
            p.reset()

        # RE, body skin friction, beta
        self.re = self._reynolds(mach, self.body_len, alt)
        beta = math.sqrt(mach * mach - 1.0)
        self.cf_body = subsonic.skin_friction(
            self.re, self.body_len, mach, self.roughness,
            self.forced_turbulent)
        s = self.cf_body * self.wetted_total

        # boattail wave drag
        supersonic.boattail_wave_drag(self, mach)
        r = self.boattail_wave

        # nose-derived locals (nose x + len + aft length, nose shape,
        # nose power) - default 0 / "" / 0 when the Reducer branch
        # runs without a nose
        nose_aft_end = 0.0
        nose_shape = ""
        nose_power = 0.0

        for i, p in enumerate(self.parts):
            if p.kind == "NoseCone":
                supersonic.nose_wave_drag(p, self, mach)
                aft = subsonic.nose_aft_length(self.parts, i)
                nose_aft_end = p.x_station + p.length + aft
                nose_shape = p.nose_shape
                nose_power = p.nose_power
                supersonic.nose_cn_super(p, aft, beta, self.ref_area)
                supersonic.nose_cp_super(p, aft, beta)
            elif p.kind == "BodyTube":
                p.cn_pot = 0.0
                p.x_pot = 0.0
            elif p.kind == "Expansion":
                supersonic.expansion_wave_drag(p, mach, self.ref_area)
                aft = subsonic.nose_aft_length(self.parts, i)
                supersonic.expansion_cn_super(p, aft, beta, self.ref_area)
                supersonic.expansion_cp_super(p)
            elif p.kind == "Reducer":
                supersonic.reducer_wave_drag(
                    p, self, i, nose_aft_end, nose_shape, nose_power, mach)
                supersonic.reducer_cn_super(p, beta, self.ref_area)
                subsonic.reducer_cp_super(p)
            elif p.kind == "Fins":
                # order matters: skin friction sets this.x (cf_fin) first
                self.cf_fin = fins.fin_skin_friction(
                    p, self, self.re, self.body_len, mach)
                supersonic.fin_friction_super(
                    p, self, mach, self.re, self.body_len)
                supersonic.fin_le_wave_drag(p, self, mach, beta)
                supersonic.fin_base_drag_super(p, self, mach)
                supersonic.fin_le_drag_super(p, self, mach)
                supersonic.fin_cn_super(p, self, beta)
                supersonic.fin_cp_super(p, self, mach)
                supersonic.fin_newtonian(p, self, mach)
                # LE drag selection (aq.w): shock-attachment drag when the
                # LE is supersonic and it beats the wave drag
                if p.le_wave < p.le_drag_super and mach >= p.le_mach_limit:
                    p.le_select = p.le_drag_super
                else:
                    p.le_select = p.le_wave
                # Newtonian swap: if the Newtonian moment beats the
                # linear-theory moment and the LE is supersonic, replace
                # the fin CN with the Newtonian values
                d = p.cn_visc * p.x_visc + p.cn_fin * p.x_fin
                d2 = p.cn_alt * p.x_alt
                if d2 > d and mach >= p.le_mach_limit:
                    p.cn_visc = p.cn_alt
                    p.x_visc = p.x_alt
                    p.cn_fin = 0.0
                    p.x_fin = 0.0
            elif p.kind == "RailGuide":
                subsonic.railguide_cn(p, mach, self.ref_area)
            elif p.kind == "LaunchLug":
                subsonic.launchlug_cn(p, mach, self.ref_area)
            elif p.kind == "LaunchShoe":
                subsonic.launchshoe_cn(p, mach, self.ref_area)
            elif p.kind == "Plate":
                subsonic.plate_cn(p, mach, self.ref_area)
            # BoatTail kind: no per-part branch (the wave drag comes
            # from boattail_wave_drag above, CN/CP stay 0)

        # drag sums (cz/ck/c0/cl from fins; c2 = wave drag terms; dd/de
        # boattail areas; dh protuberance interference)
        cz = sum(p.drag_i for p in self.parts)
        ck = sum(p.drag_b for p in self.parts)
        c0 = sum(p.le_select for p in self.parts)
        cl_ = sum(p.drag_c for p in self.parts)
        c2 = sum(p.wave_an + p.wave_ao for p in self.parts)
        dd = sum(p.area_a4 for p in self.parts)
        de = sum(p.area_a5 for p in self.parts)
        dh = sum(p.on_a + p.on_b + p.on_c + p.on_d for p in self.parts)
        df = ((s + self.nose_wave_drag + c2) * dd / self.ref_area
              if dd != 0 else 0.0)
        dg = ((s + self.nose_wave_drag + r + c2) * de / self.ref_area
              if de != 0 else 0.0)
        dh += df + dg
        self.cd = (s + self.nose_wave_drag + r + cz + c0 + ck + cl_
                   + c2 + dh)
        cd_total = self.cd

        # base drag, CA power-on
        self.base_drag = self._base_drag(mach)
        ca_total = self.cd + self.base_drag

        # viscous crossflow: UNCONDITIONAL in the supersonic regime
        # (no option flag)
        g = self.alpha_rad
        ay = mach * math.sin(g)
        a0 = self.re * math.sin(g)
        ax = subsonic.crossflow_cd_factor(ay, a0)
        az = subsonic.crossflow_cn_factor(self.body_len / self.max_dia)
        aj = (az * ax * (self.crossflow_area / self.ref_area)
              * math.sin(g) ** 2)
        aw = self.crossflow_centroid
        self.crossflow_mach = ay
        self.crossflow_re = a0
        self.crossflow_cd = ax
        self.crossflow_cn = az
        self.crossflow_arm = aw

        # CN / CP aggregation (same shape as the subsonic ba branch,
        # but unconditional)
        cp_sum = sum(p.cn_pot + p.cn_visc + p.cn_fin for p in self.parts)
        ci = sum(p.cn_pot * p.x_pot + p.cn_visc * p.x_visc
                 + p.cn_fin * p.x_fin for p in self.parts)
        aa = g * cp_sum
        self.cn = aa + aj
        self.cn_pot = aa
        self.cn_visc = aj
        if g == 0.0:
            self.cp = ci / cp_sum if cp_sum != 0 else 0.0
        else:
            cr = g * ci + aj * aw
            self.cp = cr / self.cn
        # 4-deg recompute: CNa(0-4) and CP(0-4)
        f = 0.0698131111111111            # 4 deg in rad
        ay4 = mach * math.sin(f)
        a04 = self.re * math.sin(f)
        ax4 = subsonic.crossflow_cd_factor(ay4, a04)
        ak = (az * ax4 * (self.crossflow_area / self.ref_area)
              * math.sin(f) ** 2)
        ah = cp_sum * f + ak              # CN at 4 deg
        self.cna_0_4 = ah / f
        cr4 = f * ci + ak * aw
        self.cp_0_4 = cr4 / ah if ah != 0 else 0.0

        # axis transformations (identical to the subsonic tail)
        self.ca_po = cd_total / math.cos(g) ** 2
        self.cd_po = self.cn * math.sin(g) + self.ca_po * math.cos(g)
        self.ca_pon = ca_total / math.cos(g) ** 2
        self.cl_po = self.cn * math.cos(g) - self.ca_po * math.sin(g)
        self.cl = self.cn * math.cos(g) - self.ca_pon * math.sin(g)
        self.cd_pon = self.cn * math.sin(g) + self.ca_pon * math.cos(g)

    # ---------------- transonic --------------------------------
    def _transonic_snapshots(self, alt: float):
        """Run the subsonic compute at M 0.9 and the supersonic compute
        at M 1.05 at this altitude, snapshotting the model and per-part
        state for the transonic blend."""
        self._subsonic(0.9, alt)
        self.s09_cd = self.cd
        self.s09_cd_base = self.cd + self.base_drag
        self.s09_cna04 = self.cna_0_4
        self.s09_cp04 = self.cp_0_4
        self.s09_cn_pot = self.cn_pot
        self.s09_cn_visc = self.cn_visc
        self.s09_cn = self.cn
        self.s09_cp = self.cp
        self.s09_ae_copy = self.cn
        self.s09_ca_pon = self.ca_pon
        self.s09_ac_copy = self.cn
        self.s09_ca_po = self.ca_po
        for p in self.parts:
            p.snap09_cn_pot = p.cn_pot
            p.snap09_cn_visc = p.cn_visc
            p.snap09_cn_fin = p.cn_fin
            p.snap09_x_pot = p.x_pot
            p.snap09_x_visc = p.x_visc
            p.snap09_x_fin = p.x_fin

        self._supersonic(1.05, alt)
        self.s105_cd = self.cd
        self.s105_cd_base = self.cd + self.base_drag
        self.s105_cna04 = self.cna_0_4
        self.s105_cp04 = self.cp_0_4
        self.s105_cn_pot = self.cn_pot              # b0 = aa
        self.s105_cn_visc = self.cn_visc
        self.s105_cn = self.cn
        self.s105_cp = self.cp
        self.s105_ae_copy = self.cn                 # b2 = ae
        self.s105_ca_pon = self.ca_pon
        self.s105_ac_copy = self.cn                 # b1 = ac
        self.s105_ca_po = self.ca_po
        for p in self.parts:
            p.snap105_cn_pot = p.cn_pot
            p.snap105_cn_visc = p.cn_visc
            p.snap105_cn_fin = p.cn_fin
            p.snap105_x_pot = p.x_pot
            p.snap105_x_visc = p.x_visc
            p.snap105_x_fin = p.x_fin

        # 1.0425-scaled M 0.9 drag values (bp/bq/bn/bo)
        self.s09_cd_10425 = self.s09_cd * 1.0425
        self.s09_cd_base_10425 = self.s09_cd_base * 1.0425
        self.s09_ca_po_10425 = self.s09_ca_po * 1.0425
        self.s09_ca_pon_10425 = self.s09_ca_pon * 1.0425

    def _transonic(self, mach: float, alt: float):
        """Transonic blend of the M 0.9 / M 1.05 snapshots (0.9 <
        M < 1.05), re-taken at this altitude (self-contained: the
        blend refreshes the snapshots itself, so no preprocessing-
        tail warm-up is needed).

        NOTE: the blend never stores base_drag; after a transonic
        compute base_drag stays at its M 1.05 snapshot value.
        """
        self._transonic_snapshots(alt)
        self.re = self._reynolds(mach, self.body_len, alt)
        t = (mach - 0.9) / 0.15000000000000002
        g = self.alpha_rad

        # drag blends: peak shape depends on whether the M 1.05
        # CD is below the 1.0425-scaled M 0.9 CD; nothing downstream
        # reads the blended base, so only the local cd_base is kept.
        if self.s105_cd < self.s09_cd_10425:
            # linear from the M 0.9 value over (M - 0.9)/0.15
            self.cd = self.s09_cd + (self.s105_cd - self.s09_cd) * t
            cd_base = (self.s09_cd_base
                       + (self.s105_cd_base - self.s09_cd_base) * t)
            self.ca_po = (self.s09_ca_po
                          + (self.s105_ca_po - self.s09_ca_po) * t)
            self.ca_pon = (self.s09_ca_pon
                           + (self.s105_ca_pon - self.s09_ca_pon) * t)
        elif mach <= 0.925:
            # quadratic drag peak growth from the M 0.9 value
            f = 1.0 + 68.0 * (mach - 0.9) ** 2
            self.cd = self.s09_cd * f
            cd_base = self.s09_cd_base * f
            self.ca_po = self.s09_ca_po * f
            self.ca_pon = self.s09_ca_pon * f
        else:
            # linear from the 1.0425-scaled M 0.9 value over
            # (M - 0.925)/0.125
            t2 = (mach - 0.925) / 0.125
            self.cd = (self.s09_cd_10425
                       + (self.s105_cd - self.s09_cd_10425) * t2)
            # the blended base drag is computed but never stored
            # (base_drag keeps the M 1.05 snapshot value)
            cd_base = (self.s09_cd_base_10425   # noqa: F841
                       + (self.s105_cd_base
                          - self.s09_cd_base_10425) * t2)
            self.ca_po = (self.s09_ca_po_10425
                          + (self.s105_ca_po
                             - self.s09_ca_po_10425) * t2)
            self.ca_pon = (self.s09_ca_pon_10425
                           + (self.s105_ca_pon
                              - self.s09_ca_pon_10425) * t2)

        # CN / CP blends: unconditional linear over (M - 0.9)/0.15
        # (cq, ar, aa, aj, ag, au, ae, ac)
        self.cna_0_4 = (self.s09_cna04
                        + (self.s105_cna04 - self.s09_cna04) * t)
        self.cp_0_4 = (self.s09_cp04
                       + (self.s105_cp04 - self.s09_cp04) * t)
        self.cn_pot = (self.s09_cn_pot
                       + (self.s105_cn_pot - self.s09_cn_pot) * t)
        self.cn_visc = (self.s09_cn_visc
                        + (self.s105_cn_visc - self.s09_cn_visc) * t)
        self.cn = self.s09_cn + (self.s105_cn - self.s09_cn) * t
        self.cp = self.s09_cp + (self.s105_cp - self.s09_cp) * t
        ae = self.s09_ae_copy + (self.s105_ae_copy - self.s09_ae_copy) * t
        ac = self.s09_ac_copy + (self.s105_ac_copy - self.s09_ac_copy) * t

        # axis transforms (y = CL po, z = CL pon, both live: f() picks
        # y or z by the power-on flag b8)
        self.cd_po = ac * math.sin(g) + self.ca_po * math.cos(g)
        self.cl_po = ac * math.cos(g) - self.ca_po * math.sin(g)
        self.cl = ae * math.cos(g) - self.ca_pon * math.sin(g)
        self.cd_pon = ae * math.sin(g) + self.ca_pon * math.cos(g)

        # per-part blends (CN contributions + CP arms)
        for p in self.parts:
            p.cn_pot = (p.snap09_cn_pot
                        + (p.snap105_cn_pot - p.snap09_cn_pot) * t)
            p.cn_visc = (p.snap09_cn_visc
                         + (p.snap105_cn_visc - p.snap09_cn_visc) * t)
            p.cn_fin = (p.snap09_cn_fin
                        + (p.snap105_cn_fin - p.snap09_cn_fin) * t)
            p.x_pot = (p.snap09_x_pot
                       + (p.snap105_x_pot - p.snap09_x_pot) * t)
            p.x_visc = (p.snap09_x_visc
                        + (p.snap105_x_visc - p.snap09_x_visc) * t)
            p.x_fin = (p.snap09_x_fin
                       + (p.snap105_x_fin - p.snap09_x_fin) * t)

