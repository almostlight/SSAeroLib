"""Tests for ss_aero_lib.supersonic."""

import math
import unittest


class TestSupersonic(unittest.TestCase):
    """Supersonic compute, hand-checked.

    Reference geometry: Tangent Ogive nose 12x3.0, tube 60x3.0, and
    either a Reducer 4x3.0->2.4 @72 or 4 Double-Wedge fins (rect 6x6,
    span 3, x=42, FX1=FX3=1.5, t=0.25). M 1.5, alpha 2 deg, sea level.
    """

    def _reducer_rocket(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import Part
        return RocketModel([
            Part(kind="NoseCone", length=12, dia_front=3.0, dia_rear=0.0,
                 nose_shape="Tangent Ogive"),
            Part(kind="BodyTube", x_station=12, length=60, dia_front=3.0,
                 dia_rear=3.0),
            Part(kind="Reducer", x_station=72, length=4, dia_front=3.0,
                 dia_rear=2.4),
        ])

    def _boattail_rocket(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import Part
        return RocketModel([
            Part(kind="NoseCone", length=12, dia_front=3.0, dia_rear=0.0,
                 nose_shape="Tangent Ogive"),
            Part(kind="BodyTube", x_station=12, length=60, dia_front=3.0,
                 dia_rear=3.0),
            Part(kind="BoatTail", x_station=72, length=4, dia_front=3.0,
                 dia_rear=2.4),
        ])

    def _finned(self, count=4, cross_section="Double Wedge"):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import FinSet, Part
        return RocketModel([
            Part(kind="NoseCone", length=12, dia_front=3.0, dia_rear=0.0,
                 nose_shape="Tangent Ogive"),
            Part(kind="BodyTube", x_station=12, length=60, dia_front=3.0,
                 dia_rear=3.0),
            Part(kind="Fins", x_station=42.0, length=6.0,
                 dia_rear=3.0, dia_front=3.0,
                 fins=FinSet(count=count, root_chord=6.0, tip_chord=6.0,
                             sweep_dist=0.0, span=3.0,
                             cross_section=cross_section,
                             fx1=1.5, fx3=1.5, thickness=0.25)),
        ])

    def test_reducer_hand_check(self):
        m = self._reducer_rocket()
        m.set_alpha(2.0)
        r = m.compute(1.5)
        ce = 3.14159 * 1.5 ** 2          # == nose base area (factor 1.0)
        beta = math.sqrt(1.5 ** 2 - 1.0)
        g = 2.0 * math.pi / 180.0
        nose, red = m.parts[0], m.parts[2]

        # preprocessing conventions: dc = FRONT dia, db from front->rear,
        # cb = REAR dia of the last axial part
        self.assertAlmostEqual(m.reducer_h, 3.0)
        db = math.atan(((3.0 - 2.4) / 2.0) / 4.0) * 57.29577951308232
        self.assertAlmostEqual(m.reducer_angle_deg, db, places=6)
        self.assertAlmostEqual(m.base_dia, 2.4)

        # nose wave drag (TO fit, num = 0.375 <= 1.1053)
        num = 1.5 * (3.0 / 12.0)
        cy = ((0.013881 + 0.016821 * num + 0.57574 * num ** 2)
              / (1.5 ** 2 * 0.7)) * (3.14159 * 1.5 ** 2 / ce)
        self.assertAlmostEqual(m.nose_wave_drag, cy, places=6)
        self.assertAlmostEqual(nose.drag_x, m.nose_wave_drag, places=9)

        # nose CN/CP (TO bottom ladder, aft = 60)
        num = beta * 3.0 / 12.0
        self.assertAlmostEqual(nose.cn_pot,
            (1.99 + 1.61 * num - 0.985 * num ** 2)
            * (3.14159 * 1.5 ** 2 / ce), places=6)
        self.assertAlmostEqual(nose.x_pot,
            (0.465 + 0.215 * num - 0.145 * num ** 2) * 12.0, places=6)

        # reducer wave drag: /mach, num9 = 0 (tube >= 2.5 cal)
        self.assertAlmostEqual(red.wave_ao,
            (0.001 * db + 0.00071 * db ** 2) / 1.5
            * (1.0 - (2.4 / 3.0) ** 4) * (3.14159 * 1.5 ** 2 / ce),
            places=6)
        # reducer CN (negative) and CP
        num = (4.0 / 3.0) / beta
        self.assertAlmostEqual(red.cn_pot,
            -((0.0084969 + 2.0498 * num - 0.68455 * num ** 2
               + 0.075355 * num ** 3) * (1.0 - (2.4 / 3.0) ** 2))
            * (3.14159 * 1.5 ** 2 / ce), places=6)
        self.assertAlmostEqual(red.x_pot, 72.0 + 0.55 * 4.0, places=6)

        # boattail wave drag: cb=2.4 < 3.0 -> (2.4/3)^3, dc=3
        self.assertAlmostEqual(m.boattail_wave,
            (0.34464 - 0.14358 * 1.5 + 0.024909 * 1.5 ** 2
             - 0.0015993 * 1.5 ** 3) * (2.4 / 3.0) ** 3
            * (3.14159 * 1.5 ** 2 / ce), places=6)

        # base drag (negative); power-on = power-off + base/cos(alpha)
        cdb = (-0.1478 * (3.141592653589793 * 1.44 / (3.14159 * 1.44))
                * (3.141592653589793 * 1.44 / ce))
        self.assertAlmostEqual(m.base_drag, cdb, places=6)
        self.assertLess(r.cd_power_on, r.cd_power_off)
        self.assertAlmostEqual(r.cd_power_on - r.cd_power_off,
                               cdb / math.cos(g), places=6)

        # drag sum: cd = s + cy + r + wave_ao (no fins/protuberances)
        self.assertAlmostEqual(r.cd,
            m.cf_body * m.wetted_total + m.nose_wave_drag
            + m.boattail_wave + red.wave_ao, places=6)

        # unconditional crossflow: az from 76/3, ax = 1.2 (turbulent)
        az = 0.509 + 0.183 * math.log10(76.0 / 3.0)
        cg = m.crossflow_area
        ch = m.crossflow_centroid
        self.assertAlmostEqual(cg, 214.8, places=6)   # 24 + 180 + 10.8
        aj = az * 1.2 * (cg / ce) * math.sin(g) ** 2
        cp_sum = nose.cn_pot + red.cn_pot
        aa = g * cp_sum
        ci = nose.cn_pot * nose.x_pot + red.cn_pot * red.x_pot
        self.assertAlmostEqual(r.cn, aa + aj, places=6)
        self.assertAlmostEqual(r.cp, (g * ci + aj * ch) / (aa + aj),
                               places=6)
        # 4-deg recompute: ax4 from the <= 0.25 rung (ay4 > 0.1)
        f = 0.0698131111111111
        ax4 = 1.2 - 0.95 * (1.5 * math.sin(f) - 0.1) / 0.15
        ak = az * ax4 * (cg / ce) * math.sin(f) ** 2
        self.assertAlmostEqual(r.cn_alpha_0_4, (cp_sum * f + ak) / f,
                               places=5)
        # hand-check magnitudes
        self.assertAlmostEqual(r.cn, 0.0963, places=3)
        self.assertAlmostEqual(r.cp, 3.76, places=2)
        self.assertAlmostEqual(r.cn_alpha_0_4, 3.6834, places=3)

    def test_boattail_kind_corner(self):
        # BoatTail kind: no per-part branch -> cn_pot/wave_ao stay 0,
        # and m() is scaled by dc = 0 (no Reducer) -> boattail wave 0
        m = self._boattail_rocket()
        m.set_alpha(2.0)
        r = m.compute(1.5)
        bt = m.parts[2]
        self.assertEqual(bt.cn_pot, 0.0)
        self.assertEqual(bt.wave_ao, 0.0)
        self.assertEqual(m.boattail_wave, 0.0)
        self.assertAlmostEqual(m.base_dia, 2.4)
        # cd = s + nose wave drag exactly
        self.assertAlmostEqual(r.cd,
            m.cf_body * m.wetted_total + m.nose_wave_drag, places=9)
        self.assertGreater(r.cn, 0.0)     # nose + crossflow only

    def test_finned_fin_terms(self):
        from ss_aero_lib import supersonic
        m = self._finned()
        m.set_alpha(2.0)
        r = m.compute(1.5)
        fp = m.parts[2]
        f = fp.fins
        ce = 3.14159 * 1.5 ** 2
        beta = math.sqrt(1.5 ** 2 - 1.0)
        g = 2.0 * math.pi / 180.0

        # fin friction: planform fields (am = 18, l = 27)
        self.assertAlmostEqual(fp.drag_i, 2.0 * m.cf_fin * (18.0 * 4.0 / ce),
                               places=6)
        self.assertAlmostEqual(fp.drag_b, 2.0 * m.cf_fin * (9.0 * 4.0 / ce),
                               places=6)

        # LE wave drag: M >= aa = 1 -> latch + (x/beta)*r^2*area
        self.assertEqual(fp.le_supersonic, 2)
        self.assertAlmostEqual(fp.le_mach_limit, 1.0, places=9)
        self.assertAlmostEqual(fp.le_wave,
            (f.x / beta) * f.r ** 2 * (18.0 * 4.0 / ce), places=6)
        self.assertAlmostEqual(fp.le_wave, 0.084357, places=5)

        # fin base drag: Double Wedge -> 0
        self.assertEqual(fp.drag_c, 0.0)

        # LE drag: wedge shock-attachment value
        value = math.atan(0.5 * 0.25 / 1.5)
        z = (supersonic.cp_max(1.5) / 2.0) * 4.0 * math.sin(value) ** 3 \
            * (1.5 * 3.0 * 4.0 / ce)
        self.assertAlmostEqual(fp.le_drag_super, z, places=6)
        self.assertAlmostEqual(fp.le_drag_super, 0.004472, places=5)
        # selection: wave drag wins (le_wave > le_drag_super)
        self.assertAlmostEqual(fp.le_select, fp.le_wave, places=9)

        # CN: a8/b3 with x = (d/2)/(d/2+f_ak); d3 num2 <= 1 ladder
        x = 1.5 / (1.5 + f.f_ak)
        self.assertAlmostEqual(m.a8, 1.0 + 0.803 * x + 0.201 * x * x,
                               places=6)
        self.assertAlmostEqual(m.b3, (1.0 + x) ** 2 - m.a8, places=6)
        num2 = math.tan(0.01) / beta
        d3 = (4.025 - 10.145 * num2 + 9.709 * num2 ** 2
              - 3.147 * num2 ** 3) / beta
        self.assertAlmostEqual(fp.cn_visc, m.a8 * d3 * (2.0 * f.f_am / ce),
                               places=5)
        self.assertAlmostEqual(fp.cn_fin, m.b3 * d3 * (2.0 * f.f_am / ce),
                               places=5)
        self.assertAlmostEqual(fp.cn_visc, 19.70, places=2)
        self.assertAlmostEqual(fp.cn_fin, 8.366, places=2)

        # CP: al + num18*ah, c = f_an*tan(m) = 0
        num7 = 0.0388 + (0.1148 - 0.0388) / 0.5 * (1.0 - 0.5)
        num14 = 0.38 + (0.4945 - 0.38) / 0.5 * (1.0 - 0.5)
        num3 = math.tan(0.01) / beta
        num18 = num7 + (num14 - num7) / 2.0 * (1.0 + (1.0 - num3))
        self.assertAlmostEqual(fp.x_visc, 42.0 + num18 * 6.0, places=6)
        self.assertAlmostEqual(fp.x_visc, 44.957, places=2)
        self.assertEqual(fp.x_fin, fp.x_visc)

        # Newtonian: wedge panel term (t = 0 -> num6 = 0);
        # value > 0.06981311 -> the num4 subtraction branch
        num3n = (value * 57.295827908797776 + 4.0) * 0.017453277777777776
        num4n = (value * 57.295827908797776 - 4.0) * 0.017453277777777776
        num5 = supersonic.cp_max(1.5) * math.sin(num3n) ** 2 * math.cos(value)
        num5 = num5 - supersonic.cp_max(1.5) * math.sin(num4n) ** 2 \
            * math.cos(value)
        num5 = num5 / 0.0698131111111111
        num5 = num5 * (1.5 * 3.0 * 2.0 / ce)      # count 4: no factor
        self.assertAlmostEqual(fp.cn_alt, num5, places=6)
        self.assertAlmostEqual(fp.cn_alt, 0.6415, places=3)
        self.assertAlmostEqual(fp.x_alt, 42.75, places=6)
        # swap does NOT fire (linear theory beats Newtonian here)
        self.assertNotEqual(fp.cn_fin, 0.0)

        # boattail wave m(): cb = 3.0 = fin LE dia -> no (2.4/3)^3 term
        self.assertAlmostEqual(m.boattail_wave,
            (0.34464 - 0.14358 * 1.5 + 0.024909 * 1.5 ** 2
             - 0.0015993 * 1.5 ** 3)
            * (3.141592653589793 * 1.5 ** 2 / ce), places=6)

        # drag sum: cd = s + cy + r + drag_i + drag_b + le_select
        self.assertAlmostEqual(r.cd,
            m.cf_body * m.wetted_total + m.nose_wave_drag
            + m.boattail_wave + fp.drag_i + fp.drag_b + fp.le_select,
            places=6)

        # unconditional crossflow + aggregation
        az = 0.509 + 0.183 * math.log10(72.0 / 3.0)
        cg = m.crossflow_area
        ch = m.crossflow_centroid
        self.assertAlmostEqual(cg, 204.0, places=6)
        aj = az * 1.2 * (cg / ce) * math.sin(g) ** 2
        nose = m.parts[0]
        cp_sum = nose.cn_pot + fp.cn_visc + fp.cn_fin
        aa = g * cp_sum
        ci = (nose.cn_pot * nose.x_pot + fp.cn_visc * fp.x_visc
              + fp.cn_fin * fp.x_fin)
        self.assertAlmostEqual(r.cn, aa + aj, places=5)
        self.assertAlmostEqual(r.cp, (g * ci + aj * ch) / (aa + aj),
                               places=5)

    def test_newtonian_swap_count9(self):
        # count 9: e() leaves cn_visc/cn_fin at 0 and the Newtonian count
        # ladder leaves num5/num6 RAW -> the swap fires (d = 0 < d2)
        from ss_aero_lib import supersonic
        m = self._finned(count=9)
        m.set_alpha(2.0)
        r = m.compute(1.5)
        fp = m.parts[2]
        self.assertEqual(fp.cn_fin, 0.0)
        # swap fired: viscous slot now holds the Newtonian values
        self.assertEqual(fp.cn_visc, fp.cn_alt)
        self.assertEqual(fp.x_visc, fp.x_alt)
        self.assertEqual(fp.x_fin, 0.0)
        # raw (unscaled) Newtonian terms (value > 0.06981311 branch)
        value = math.atan(0.5 * 0.25 / 1.5)
        num3 = (value * 57.295827908797776 + 4.0) * 0.017453277777777776
        num4 = (value * 57.295827908797776 - 4.0) * 0.017453277777777776
        num5 = supersonic.cp_max(1.5) * math.sin(num3) ** 2 * math.cos(value)
        num5 = num5 - supersonic.cp_max(1.5) * math.sin(num4) ** 2 \
            * math.cos(value)
        num5 = num5 / 0.0698131111111111
        num6 = (supersonic.cp_max(1.5) * math.sin(0.069813) ** 2
                / 0.0698131111111111)
        self.assertAlmostEqual(fp.cn_alt, num5 + num6, places=6)
        self.assertAlmostEqual(fp.cn_alt, 0.6106, places=3)
        self.assertAlmostEqual(fp.x_alt,
            (num5 * 42.75 + num6 * 43.5) / (num5 + num6), places=5)
        self.assertAlmostEqual(fp.x_alt, 42.88, places=2)
        self.assertGreater(r.cn, 0.0)

    def test_mach_two(self):
        m = self._finned()
        m.set_alpha(2.0)
        r = m.compute(2.0)
        fp = m.parts[2]
        f = fp.fins
        ce = 3.14159 * 1.5 ** 2
        beta = math.sqrt(2.0 ** 2 - 1.0)
        # fresh model: the LE latch fires again at M 2
        self.assertEqual(fp.le_supersonic, 2)
        # nose wave drag decreases with Mach (num = 0.5, TO fit / M^2)
        num = 2.0 * (3.0 / 12.0)
        cy = ((0.013881 + 0.016821 * num + 0.57574 * num ** 2)
              / (2.0 ** 2 * 0.7)) * (3.14159 * 1.5 ** 2 / ce)
        self.assertAlmostEqual(m.nose_wave_drag, cy, places=6)
        self.assertAlmostEqual(m.nose_wave_drag, 0.0594, places=3)
        m15 = self._finned()
        m15.set_alpha(2.0)
        m15.compute(1.5)
        self.assertLess(m.nose_wave_drag, m15.nose_wave_drag)
        # LE wave drag recomputed at beta = sqrt(3)
        self.assertAlmostEqual(fp.le_wave,
            (f.x / beta) * f.r ** 2 * (18.0 * 4.0 / ce), places=6)
        self.assertGreater(r.cd, 0.0)
        self.assertGreater(r.cn, 0.0)

    def test_alpha_zero_supersonic(self):
        m = self._reducer_rocket()
        r = m.compute(1.5)
        self.assertAlmostEqual(r.cn, 0.0, places=9)
        self.assertAlmostEqual(r.cd_power_off, r.cd, places=6)
        self.assertAlmostEqual(r.cd_power_on, r.cd + m.base_drag, places=6)
        # CP = potential weighted average (reducer CN is negative and
        # its CP is aft, so the weighted average lands forward of 0)
        nose, red = m.parts[0], m.parts[2]
        self.assertAlmostEqual(r.cp,
            (nose.cn_pot * nose.x_pot + red.cn_pot * red.x_pot)
            / (nose.cn_pot + red.cn_pot), places=6)

    def test_cross_sections_run_super(self):
        for cs in ("Subsonic NACA", "Biconvex", "Hexagonal", "Single Wedge",
                   "Hexagonal Blunt Base", "Rounded", "Square"):
            m = self._finned(cross_section=cs)
            m.set_alpha(2.0)
            r = m.compute(1.5)
            self.assertGreater(r.cd, 0.0, cs)
            self.assertGreater(r.cn, 0.0, cs)
