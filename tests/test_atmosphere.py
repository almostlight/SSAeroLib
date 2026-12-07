"""Tests for the atmosphere model."""

import math
import unittest


class TestAtmosphere(unittest.TestCase):
    def test_sea_level(self):
        from ss_aero_lib.atmosphere import Atmosphere
        a = Atmosphere()
        sos = a.speed_of_sound(0.0)
        self.assertAlmostEqual(sos, math.sqrt(2403.07606 * 518.69), places=4)
        self.assertAlmostEqual(a.rho, 0.002378, places=6)
        self.assertAlmostEqual(a.pressure, 14.6958, places=3)

    def test_36000(self):
        from ss_aero_lib.atmosphere import Atmosphere
        a = Atmosphere()
        a.speed_of_sound(36000.0)
        self.assertAlmostEqual(a.rho, 0.002378 * (1 - 36000 * 6.944e-06) ** 4.2561,
                               places=9)

    def test_nu_monotonic(self):
        from ss_aero_lib.atmosphere import Atmosphere
        a = Atmosphere()
        self.assertLess(a.kinematic_viscosity(0.0), a.kinematic_viscosity(10000.0))
        self.assertLess(a.kinematic_viscosity(50000.0), a.kinematic_viscosity(60000.0))


class TestSiteConditions(unittest.TestCase):
    """Launch-site setters."""

    def test_elevation_standard_pressure(self):
        from ss_aero_lib.atmosphere import Atmosphere
        a = Atmosphere()
        a.set_elevation_pressure(0.0, 0.0)
        self.assertAlmostEqual(a.pressure, 14.6958, places=9)
        self.assertEqual(a.p_off, 0.0)
        # no temperature set yet: t/d offsets stay untouched
        self.assertEqual((a.t_off, a.d_off), (0.0, 0.0))
        a.set_elevation_pressure(5000.0, 0.0)
        self.assertAlmostEqual(a.pressure, 14.6958 * (
            1.0 - 6.8753e-06 * 5000.0) ** 5.2561, places=9)
        self.assertEqual(a.p_off, 5000.0)

    def test_site_pressure_anchoring(self):
        from ss_aero_lib.atmosphere import Atmosphere
        a = Atmosphere()
        a.set_elevation_pressure(0.0, 29.92)     # standard day in-Hg
        # quirks: the 0.49117 factor and the 6.87535e-06
        # re-anchoring constants (not the profile's 6.8735e-06)
        p_off = (((29.92 * 0.49117) / 14.6958) ** 0.19026 - 1.0)             / -6.87535e-06
        self.assertAlmostEqual(a.p_off, p_off, places=9)
        self.assertAlmostEqual(a.pressure, 14.6958 * (
            1.0 - 6.87535e-06 * p_off) ** 5.2561, places=9)

    def test_temperature_and_offsets(self):
        from ss_aero_lib.atmosphere import Atmosphere
        a = Atmosphere()
        a.set_temperature_f(59.0)
        self.assertAlmostEqual(a.temp, 59.0 + 459.69, places=9)  # not .67
        # no pressure yet: offsets not refreshed
        self.assertEqual((a.t_off, a.d_off), (0.0, 0.0))
        a.set_elevation_pressure(5000.0, 0.0)    # refresh fires now
        rho = 1.0 / (1716.4829 * a.temp / (a.pressure * 144.0))
        self.assertAlmostEqual(a.rho, rho, places=12)
        self.assertAlmostEqual(a.d_off,
                               (rho / 0.002378 - 1.0) * -40000.0,
                               places=6)
        # 59 deg F is the standard anchor: t_off == 0
        self.assertAlmostEqual(a.t_off, 0.0, places=9)
        a.set_temperature_f(80.0)                # hot day
        self.assertAlmostEqual(a.t_off,
                               (539.69 / 518.69 - 1.0) * -144000.0,
                               places=6)
        self.assertLess(a.t_off, 0.0)

    def test_setter_order_independent(self):
        from ss_aero_lib.atmosphere import Atmosphere
        a1 = Atmosphere()
        a1.set_elevation_pressure(3000.0, 28.5)
        a1.set_temperature_f(68.0)
        a2 = Atmosphere()
        a2.set_temperature_f(68.0)
        a2.set_elevation_pressure(3000.0, 28.5)
        for field in ("pressure", "p_off", "temp", "rho", "d_off",
                      "t_off"):
            self.assertAlmostEqual(getattr(a1, field), getattr(a2, field),
                                   places=9, msg=field)

    def test_compute_with_site(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import Part
        parts = [Part(kind="NoseCone", length=12.0, dia_front=3.0,
                      dia_rear=0.0, nose_shape="Tangent Ogive"),
                 Part(kind="BodyTube", x_station=12.0, length=60.0,
                      dia_front=3.0, dia_rear=3.0)]
        m_site = RocketModel(list(parts))
        m_std = RocketModel(list(parts))
        # elevation alone: only the pressure branch moves, so RE
        # (sos + nu, temperature/density based) is unchanged
        m_site.set_launch_site(5000.0, 0.0)
        self.assertAlmostEqual(m_site.compute(0.8, 0.0).re,
                              m_std.compute(0.8, 0.0).re, places=6)
        # with temperature + pressure the offsets move and RE shifts
        m_site.set_site_temperature(80.0)
        self.assertNotAlmostEqual(m_site.compute(0.8, 0.0).re,
                                  m_std.compute(0.8, 0.0).re, places=3)
