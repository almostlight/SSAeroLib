"""Tests for ss_aero_lib.si (the SI facade over the imperial engine)."""

import math
import unittest


class TestFactors(unittest.TestCase):
    def test_exact_definitions(self):
        from ss_aero_lib.si import M_PER_FT, M_PER_IN
        self.assertEqual(M_PER_IN, 0.0254)      # 1 in = 25.4 mm
        self.assertEqual(M_PER_FT, 0.3048)      # 1 ft = 12 in


class TestConversions(unittest.TestCase):
    def test_finset_roundtrip(self):
        from ss_aero_lib.parts import FinSet
        from ss_aero_lib.si import FinSetSI
        f = FinSetSI(count=4, root_chord=0.1524, tip_chord=0.1524,
                     span=0.0762, thickness=0.00635, fx1=0.0381,
                     fx3=0.0381, location=0.0254, le_radius=0.00127)
        imp = f.to_imperial()
        self.assertIsInstance(imp, FinSet)
        self.assertEqual(imp.count, 4)
        self.assertAlmostEqual(imp.root_chord, 6.0, places=12)
        self.assertAlmostEqual(imp.span, 3.0, places=12)
        self.assertAlmostEqual(imp.thickness, 0.25, places=12)
        self.assertAlmostEqual(imp.fx1, 1.5, places=12)
        self.assertAlmostEqual(imp.location, 1.0, places=12)
        self.assertAlmostEqual(imp.le_radius, 0.05, places=12)

    def test_finset_default_thickness(self):
        from ss_aero_lib.si import FinSetSI
        self.assertAlmostEqual(FinSetSI().thickness, 0.0625 * 0.0254,
                               places=15)

    def test_part_areas(self):
        from ss_aero_lib.si import PartSI
        p = PartSI(kind="LaunchShoe", area=6.4516e-4).to_imperial()  # 1 in^2
        self.assertAlmostEqual(p.area, 1.0, places=9)
        p2 = PartSI(kind="BodyTube", area_a4=6.4516e-4).to_imperial()
        self.assertAlmostEqual(p2.area_a4, 1.0, places=9)

    def test_part_dimensionless_passthrough(self):
        from ss_aero_lib.si import PartSI
        p = PartSI(kind="Plate", angle_deg=30.0, nose_power=0.5,
                   surface_finish=2.0, transition_state=2).to_imperial()
        self.assertEqual(p.angle_deg, 30.0)
        self.assertEqual(p.nose_power, 0.5)
        self.assertEqual(p.surface_finish, 2.0)
        self.assertEqual(p.transition_state, 2)

    def test_result_roundtrip(self):
        from ss_aero_lib.results import AeroResult
        from ss_aero_lib.si import AeroResultSI
        r = AeroResult(mach=1.5, alpha=2.0, cd=0.5, cp=144.0, cp_0_4=100.0,
                       cn=0.3, re=1e6)
        s = AeroResultSI.from_imperial(r)
        self.assertAlmostEqual(s.cp, 144.0 * 0.0254, places=15)
        self.assertAlmostEqual(s.cp_0_4, 100.0 * 0.0254, places=15)
        self.assertEqual(s.cd, 0.5)
        self.assertEqual(s.cn, 0.3)
        back = s.to_imperial()
        self.assertAlmostEqual(back.cp, 144.0, places=9)
        self.assertEqual(back.mach, 1.5)


def _imperial_parts():
    from ss_aero_lib.parts import FinSet, Part
    return [
        Part(kind="NoseCone", length=12.0, dia_front=3.0, dia_rear=0.0,
             nose_shape="Tangent Ogive"),
        Part(kind="BodyTube", x_station=12.0, length=60.0,
             dia_front=3.0, dia_rear=3.0),
        Part(kind="Fins", x_station=42.0, length=6.0,
             dia_rear=3.0, dia_front=3.0,
             fins=FinSet(count=4, root_chord=6.0, tip_chord=6.0,
                         sweep_dist=0.0, span=3.0,
                         cross_section="Double Wedge",
                         fx1=1.5, fx3=1.5, thickness=0.25)),
    ]


def _si_parts():
    from ss_aero_lib.si import FinSetSI, PartSI
    m = 0.0254
    return [
        PartSI(kind="NoseCone", length=12.0 * m, dia_front=3.0 * m,
               dia_rear=0.0, nose_shape="Tangent Ogive"),
        PartSI(kind="BodyTube", x_station=12.0 * m, length=60.0 * m,
               dia_front=3.0 * m, dia_rear=3.0 * m),
        PartSI(kind="Fins", x_station=42.0 * m, length=6.0 * m,
               dia_rear=3.0 * m, dia_front=3.0 * m,
               fins=FinSetSI(count=4, root_chord=6.0 * m, tip_chord=6.0 * m,
                             sweep_dist=0.0, span=3.0 * m,
                             cross_section="Double Wedge",
                             fx1=1.5 * m, fx3=1.5 * m,
                             thickness=0.25 * m)),
    ]


class TestModelEquivalence(unittest.TestCase):
    """Same rocket in both unit systems must give identical coefficients
    and cp agreeing to the m/in conversion."""

    def test_all_regimes(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.si import RocketModelSI
        m_imp = RocketModel(_imperial_parts())
        m_si = RocketModelSI(_si_parts())
        m_si.set_alpha(2.0)
        m_imp.set_alpha(2.0)
        for mach in (0.3, 0.95, 1.4, 2.5):
            r_imp = m_imp.compute(mach)
            r_si = m_si.compute(mach)
            self.assertAlmostEqual(r_si.cd, r_imp.cd, places=12)
            self.assertAlmostEqual(r_si.cn, r_imp.cn, places=12)
            self.assertAlmostEqual(r_si.cl, r_imp.cl, places=12)
            self.assertAlmostEqual(r_si.re, r_imp.re, places=9)
            self.assertAlmostEqual(r_si.cp, r_imp.cp * 0.0254, places=12)

    def test_altitude_conversion(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.si import FT_PER_M, RocketModelSI
        m_imp = RocketModel(_imperial_parts())
        m_si = RocketModelSI(_si_parts())
        r_imp = m_imp.compute(1.5, 1000.0 * FT_PER_M)
        r_si = m_si.compute(1.5, 1000.0)
        self.assertAlmostEqual(r_si.cd, r_imp.cd, places=12)
        self.assertAlmostEqual(r_si.cp, r_imp.cp * 0.0254, places=12)

    def test_default_sea_level(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.si import RocketModelSI
        r_imp = RocketModel(_imperial_parts()).compute(1.5)
        r_si = RocketModelSI(_si_parts()).compute(1.5)
        self.assertAlmostEqual(r_si.cd, r_imp.cd, places=12)

    def test_negative_altitude_is_sentinel(self):
        from ss_aero_lib.si import RocketModelSI
        m = RocketModelSI(_si_parts())
        r_sl = m.compute(1.5)
        r_neg = m.compute(1.5, -5.0)
        self.assertEqual(r_neg.cd, r_sl.cd)

    def test_imperial_part_rejected(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import Part
        from ss_aero_lib.si import RocketModelSI
        with self.assertRaises(TypeError):
            RocketModelSI(_imperial_parts())
        with self.assertRaises(TypeError):
            RocketModelSI([Part(kind="BodyTube")])
        # the plain engine still accepts imperial parts
        self.assertIsInstance(RocketModel(_imperial_parts()).compute(0.5),
                              object)


class TestSiOptionSetters(unittest.TestCase):
    def test_roughness_m(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.si import RocketModelSI
        m = RocketModelSI(_si_parts())
        m.roughness_m = 0.00000254     # = 0.0001 in
        self.assertAlmostEqual(m.roughness, 0.0001, places=12)
        self.assertAlmostEqual(m.roughness_m, 0.00000254, places=15)
        m_imp = RocketModel(_imperial_parts())
        m_imp.roughness = 0.0001
        self.assertAlmostEqual(m.compute(1.5).cd,
                               m_imp.compute(1.5).cd, places=12)

    def test_boattail_rear_dia_m(self):
        from ss_aero_lib.si import RocketModelSI
        m = RocketModelSI(_si_parts())
        self.assertIsNone(m.boattail_rear_dia_m)
        m.boattail_rear_dia_m = 0.0508      # 2 in
        self.assertAlmostEqual(m.boattail_rear_dia, 2.0, places=12)
        m.boattail_rear_dia_m = None
        self.assertIsNone(m.boattail_rear_dia)

    def test_mach_alt_table_m(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.si import RocketModelSI
        m = RocketModelSI(_si_parts())
        m.mach_alt_table_m = [(1.0, 1524.0), (2.0, 3048.0)]  # 5000/10000 ft
        self.assertEqual(len(m.mach_alt_table), 2)
        self.assertAlmostEqual(m.mach_alt_table[0][1], 5000.0, places=9)
        self.assertAlmostEqual(m.mach_alt_table_m[0][1], 1524.0, places=9)
        m_imp = RocketModel(_imperial_parts())
        m_imp.mach_alt_table = [(1.0, 5000.0), (2.0, 10000.0)]
        self.assertAlmostEqual(m.compute(1.5, 0.0).re,
                               m_imp.compute(1.5, 0.0).re, places=6)


class TestComputeSi(unittest.TestCase):
    def test_on_plain_model(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.si import FT_PER_M, compute_si
        m = RocketModel(_imperial_parts())
        m.set_alpha(2.0)
        r = compute_si(m, 1.5, 1000.0)
        r_ref = m.compute(1.5, 1000.0 * FT_PER_M)
        self.assertAlmostEqual(r.cd, r_ref.cd, places=12)
        self.assertAlmostEqual(r.cp, r_ref.cp * 0.0254, places=12)

    def test_default_sea_level(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.si import compute_si
        m = RocketModel(_imperial_parts())
        r = compute_si(m, 0.8)
        r_ref = m.compute(0.8)
        self.assertAlmostEqual(r.cd, r_ref.cd, places=12)
        self.assertAlmostEqual(r.cp, r_ref.cp * 0.0254, places=12)


class TestLoadedModel(unittest.TestCase):
    def test_compute_si_on_loaded_design(self):
        import os

        from ss_aero_lib.loader import load_design
        from ss_aero_lib.si import compute_si
        # the first design file of the first example subfolder
        root = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "examples")
        path = None
        if os.path.isdir(root):
            for d in sorted(os.listdir(root)):
                folder = os.path.join(root, d)
                if not os.path.isdir(folder):
                    continue
                for f in sorted(os.listdir(folder)):
                    if f.lower().endswith((".cdx1", ".ras", ".ork")):
                        path = os.path.join(folder, f)
                        break
                if path:
                    break
        if path is None:
            self.skipTest("no example design data present")
        m = load_design(path)
        r = compute_si(m, 1.5)
        self.assertGreater(r.cd, 0.0)
        self.assertGreater(r.cp, 0.0)
        # cross-check against the imperial engine directly
        r_imp = m.compute(1.5)
        self.assertAlmostEqual(r.cd, r_imp.cd, places=12)
        self.assertAlmostEqual(r.cp, r_imp.cp * 0.0254, places=12)
        self.assertTrue(math.isfinite(r.cp))


class TestSiLaunchSite(unittest.TestCase):
    def test_si_site_setters(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.si import RocketModelSI
        m_si = RocketModelSI(_si_parts())
        m_si.set_launch_site(altitude_m=500.0, pressure_pa=98000.0)
        m_si.set_site_temperature(25.0)
        m_imp = RocketModel(_imperial_parts())
        m_imp.set_launch_site(altitude_ft=500.0 / 0.3048,
                              pressure_inhg=98000.0 / 3386.389)
        m_imp.set_site_temperature(25.0 * 9.0 / 5.0 + 32.0)
        for field in ("elev", "pressure", "p_off", "temp", "rho",
                      "d_off", "t_off"):
            self.assertAlmostEqual(getattr(m_si.atmos, field),
                                   getattr(m_imp.atmos, field),
                                   places=9, msg=field)
