"""Tests for ss_aero_lib.subsonic and the crossflow factors."""

import math
import unittest


class TestSubsonic(unittest.TestCase):
    def _rocket(self):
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

    def test_alpha_zero(self):
        m = self._rocket()
        r = m.compute(0.5)
        self.assertGreater(r.cd, 0.0)
        self.assertAlmostEqual(r.cn, 0.0, places=9)
        self.assertAlmostEqual(r.cd_power_off, r.cd, places=6)
        self.assertAlmostEqual(r.ca_power_off, r.cd, places=6)
        # CP between nose tip and base
        self.assertGreater(r.cp, 0.0)
        self.assertLess(r.cp, 76.0)

    def test_alpha_two_deg(self):
        m = self._rocket()
        m.set_alpha(2.0)
        r = m.compute(0.5)
        self.assertGreater(r.cn, 0.0)
        self.assertGreater(r.cl, 0.0)
        self.assertGreater(r.cd_power_off, r.cd)
        # CN-alpha (0 to 4) is the per-radian slope at alpha=0
        self.assertGreater(r.cn_alpha_0_4, 0.0)

    def test_negative_alpha_sign(self):
        # compute() applies the alpha sign to cn / cl / cl_power_off /
        # cn_viscous / cn_potential, while cd / cp / cn_alpha_0_4 /
        # ca_* stay unsigned
        import math as _math
        for mach in (0.5, 0.95, 1.5):
            mp, mn = self._rocket(), self._rocket()
            mp.set_alpha(2.0)
            mn.set_alpha(-2.0)
            rp = mp.compute(mach)
            rn = mn.compute(mach)
            self.assertAlmostEqual(rn.cn, -rp.cn, places=9, msg=mach)
            self.assertAlmostEqual(rn.cl, -rp.cl, places=9, msg=mach)
            self.assertAlmostEqual(rn.cl_power_off, -rp.cl_power_off,
                                   places=9, msg=mach)
            self.assertAlmostEqual(rn.cn_viscous, -rp.cn_viscous,
                                   places=9, msg=mach)
            self.assertAlmostEqual(rn.cn_potential, -rp.cn_potential,
                                   places=9, msg=mach)
            self.assertAlmostEqual(rn.cd, rp.cd, places=9, msg=mach)
            self.assertAlmostEqual(rn.cp, rp.cp, places=9, msg=mach)
            self.assertAlmostEqual(rn.cn_alpha_0_4, rp.cn_alpha_0_4,
                                   places=9, msg=mach)
            self.assertEqual(rn.alpha, -2.0)
        # y (CL po) = CN*cos - CA_po*sin vs z (CL pon) with CA_pon
        m = self._rocket()
        m.set_alpha(2.0)
        r = m.compute(0.5)
        g = 2.0 * _math.pi / 180.0
        self.assertAlmostEqual(r.cl_power_off,
                               r.cn * _math.cos(g)
                               - r.ca_power_off * _math.sin(g), places=9)
        self.assertAlmostEqual(r.cl,
                               r.cn * _math.cos(g)
                               - r.ca_power_on * _math.sin(g), places=9)

    def test_cn_alpha_slope_consistency(self):
        m = self._rocket()
        r0 = m.compute(0.5)
        m.set_alpha(2.0)
        r2 = m.compute(0.5)
        # linear potential flow: CN(2deg) = CNa * 2deg-in-rad
        self.assertAlmostEqual(r2.cn, r0.cn_alpha_0_4 * 2.0 * math.pi / 180.0,
                                 places=6)

    def test_power_law_nose_runs(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import Part
        m = RocketModel([
            Part(kind="NoseCone", length=12, dia_front=3.0, dia_rear=0.0,
                 nose_shape="Power Law", nose_power=0.5),
            Part(kind="BodyTube", x_station=12, length=60, dia_front=3.0,
                 dia_rear=3.0),
        ])
        r = m.compute(0.3)
        self.assertGreater(r.cd, 0.0)


class TestCrossflowFactors(unittest.TestCase):
    """Crossflow Cd factor (3 RE-dependent branches) and CN
    factor."""

    def test_cd_factor_turbulent_bucket(self):
        # a0 >= 200000: subcritical dip table
        from ss_aero_lib.subsonic import crossflow_cd_factor
        self.assertEqual(crossflow_cd_factor(0.05, 3e5), 1.2)
        self.assertAlmostEqual(crossflow_cd_factor(0.15, 3e5),
                               1.2 - 0.95 * (0.05 / 0.15), places=9)
        self.assertAlmostEqual(crossflow_cd_factor(0.3, 3e5), 0.25, places=9)
        self.assertAlmostEqual(crossflow_cd_factor(0.45, 3e5),
                               0.25 + 1.107 * (0.05 / 0.09999999999999998),
                               places=9)
        self.assertAlmostEqual(crossflow_cd_factor(0.6, 3e5),
                               1.329 - 1.097 * 0.6 + 2.307 * 0.36, places=9)

    def test_cd_factor_laminar(self):
        # a0 < 200000: no dip, 1.2 up to ay = 0.2 then the quadratic
        from ss_aero_lib.subsonic import crossflow_cd_factor
        self.assertEqual(crossflow_cd_factor(0.05, 1e5), 1.2)
        self.assertEqual(crossflow_cd_factor(0.2, 1e5), 1.2)
        self.assertAlmostEqual(crossflow_cd_factor(0.3, 1e5),
                               1.329 - 1.097 * 0.3 + 2.307 * 0.09, places=9)

    def test_cd_factor_high_crossflow_mach(self):
        # ay > 0.6: no RE dependence
        from ss_aero_lib.subsonic import crossflow_cd_factor
        self.assertEqual(crossflow_cd_factor(0.7, 1e5), 1.5)
        self.assertEqual(crossflow_cd_factor(0.7, 3e5), 1.5)
        self.assertAlmostEqual(crossflow_cd_factor(1.0, 1e5),
                               -0.5135 + 2.2825 - 3.5508 + 3.1381, places=9)
        self.assertEqual(crossflow_cd_factor(2.0, 1e5), 1.2)

    def test_cn_factor(self):
        from ss_aero_lib.subsonic import crossflow_cn_factor
        self.assertAlmostEqual(crossflow_cn_factor(24.0),
                               0.509 + 0.183 * math.log10(24.0), places=9)


class TestViscousCrossflow(unittest.TestCase):
    """Viscous crossflow branch, hand-checked.

    Body-alone rocket: Tangent Ogive nose 12x3.0, tube 60x3.0,
    BoatTail 4x3.0->2.4; M 0.5, alpha = 2 deg, sea level.
    """

    def _rocket(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import Part
        m = RocketModel([
            Part(kind="NoseCone", length=12, dia_front=3.0, dia_rear=0.0,
                 nose_shape="Tangent Ogive"),
            Part(kind="BodyTube", x_station=12, length=60, dia_front=3.0,
                 dia_rear=3.0),
            Part(kind="BoatTail", x_station=72, length=4, dia_front=3.0,
                 dia_rear=2.4),
        ])
        m.viscous_crossflow = True
        return m

    def _finned(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import FinSet, Part
        m = RocketModel([
            Part(kind="NoseCone", length=12, dia_front=3.0, dia_rear=0.0,
                 nose_shape="Tangent Ogive"),
            Part(kind="BodyTube", x_station=12, length=60, dia_front=3.0,
                 dia_rear=3.0),
            Part(kind="Fins", x_station=42.0, length=6.0,
                 dia_rear=3.0, dia_front=3.0,
                 fins=FinSet(count=4, root_chord=6.0, tip_chord=6.0,
                             sweep_dist=0.0, span=3.0,
                             cross_section="Double Wedge",
                             fx1=1.5, fx3=1.5, thickness=0.25)),
        ])
        m.viscous_crossflow = True
        return m

    def test_body_alone_hand_check(self):
        m = self._rocket()
        m.set_alpha(2.0)
        r = m.compute(0.5)
        # exact reconstruction from first principles:
        #   nose CN (viscous) = 2*((12+60)/12)^0.1 per rad (ref area = nose)
        #   nose CP arm = -0.534*(12+1.75*60)+72 = 9.522
        #   crossflow planform: nose 24 @ 7.5, tube 180 @ 42 -> cg=204
        #   az = 0.509+0.183*log10(72/3); ax = 1.2 (turbulent, ay <= 0.1);
        #   aj = az*ax*(cg/ce)*sin^2(2deg)
        ce = 3.14159 * 1.5 ** 2
        cp_sum = 2.0 * 6.0 ** 0.1
        g = 2.0 * math.pi / 180.0
        az = 0.509 + 0.183 * math.log10(24.0)
        aj = az * 1.2 * (204.0 / ce) * math.sin(g) ** 2
        aa = g * cp_sum
        ci = cp_sum * 9.522
        ch = (24.0 * 7.5 + 180.0 * 42.0) / 204.0
        self.assertAlmostEqual(r.cn, aa + aj, places=6)
        self.assertAlmostEqual(r.cn_potential, aa, places=6)
        self.assertAlmostEqual(r.cn_viscous, aj, places=6)
        self.assertAlmostEqual(r.cp, (g * ci + aj * ch) / (aa + aj),
                                places=6)
        # 4-deg recompute (ax4 = 1.2: turbulent, ay4 <= 0.1)
        f = 0.0698131111111111
        ak = az * 1.2 * (204.0 / ce) * math.sin(f) ** 2
        self.assertAlmostEqual(r.cn_alpha_0_4, (cp_sum * f + ak) / f,
                               places=6)
        self.assertAlmostEqual(r.cp_0_4,
                               (f * ci + ak * ch) / (cp_sum * f + ak),
                               places=6)
        # hand-check magnitudes: CN ~ 0.116, CP ~ 17.4 (aft of the
        # potential-only 5.59), CNa(0-4) ~ 4.23, CP(0-4) ~ 21.9
        self.assertAlmostEqual(r.cn, 0.1156, places=3)
        self.assertAlmostEqual(r.cp, 17.42, places=2)
        self.assertAlmostEqual(r.cn_alpha_0_4, 4.23, places=2)
        self.assertAlmostEqual(r.cp_0_4, 21.88, places=1)

    def test_ba_alpha_zero(self):
        m = self._rocket()
        r = m.compute(0.5)
        self.assertAlmostEqual(r.cn, 0.0, places=9)
        self.assertAlmostEqual(r.cn_viscous, 0.0, places=9)
        # at alpha = 0 the CP is the potential weighted average (9.522)
        self.assertAlmostEqual(r.cp, 9.522, places=6)
        # the 0-4 deg averages are still populated
        self.assertGreater(r.cn_alpha_0_4, 0.0)
        self.assertGreater(r.cp_0_4, 0.0)

    def test_ba_vs_potential(self):
        # viscous crossflow adds CN and moves the CP aft
        m = self._rocket()
        m.set_alpha(2.0)
        r = m.compute(0.5)
        b = self._rocket()
        b.viscous_crossflow = False
        b.set_alpha(2.0)
        rb = b.compute(0.5)
        self.assertGreater(r.cn, rb.cn)
        self.assertGreater(r.cp, rb.cp)
        self.assertGreater(r.cn_alpha_0_4, rb.cn_alpha_0_4)

    def test_finned_ba_hand_check(self):
        m = self._finned()
        m.set_alpha(2.0)
        m.compute(0.5)
        fin_part = m.parts[2]
        # a8 = 1+0.803x+0.201x^2 with x = 1.5/4.5; b3 = (1+x)^2-a8
        x = 1.5 / 4.5
        self.assertAlmostEqual(m.a8, 1.0 + 0.803 * x + 0.201 * x * x,
                               places=6)
        self.assertAlmostEqual(m.b3, (1.0 + x) ** 2 - m.a8, places=6)
        # num2 = 16*(S/cc)^2 / (1+sqrt(1+(2*3/12)^2)); ref area = nose area
        num2 = 16.0 / (1.0 + math.sqrt(1.25))
        self.assertAlmostEqual(fin_part.cn_visc, m.a8 * num2, places=6)
        self.assertAlmostEqual(fin_part.cn_fin, m.b3 * num2, places=6)
        # ba CP slots: Barrowman arm and ad + 0.25*ae, both 43.5 here
        self.assertAlmostEqual(fin_part.x_visc, 43.5, places=6)
        self.assertAlmostEqual(fin_part.x_fin, 43.5, places=6)
        # hand-check magnitudes: cn_visc ~ 9.74, cn_fin ~ 3.68
        self.assertAlmostEqual(fin_part.cn_visc, 9.74, places=2)
        self.assertAlmostEqual(fin_part.cn_fin, 3.68, places=2)

    def test_finned_ba_vs_body_ba(self):
        m = self._finned()
        m.set_alpha(2.0)
        r = m.compute(0.5)
        b = self._rocket()
        b.set_alpha(2.0)
        rb = b.compute(0.5)
        self.assertGreater(r.cn, rb.cn)
        self.assertGreater(r.cp, rb.cp)
        self.assertGreater(r.cn_alpha_0_4, rb.cn_alpha_0_4)
        # CP pulled toward the fin station (43.5)
        self.assertGreater(r.cp, 30.0)
