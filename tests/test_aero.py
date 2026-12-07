"""Tests for ss_aero_lib.aero: base-drag table and geometry preprocessing."""

import unittest


class TestBaseDrag(unittest.TestCase):
    def _model(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import Part
        m = RocketModel([Part(kind="NoseCone", length=10, dia_front=2.0,
                              dia_rear=0.0),
                         Part(kind="BodyTube", x_station=10, length=50,
                              dia_front=2.0, dia_rear=2.0)])
        m._preprocess()
        return m

    def test_breakpoints(self):
        m = self._model()
        m.boattail_rear_dia = 2.0   # a2 = cb -> no area reduction
        # Mach 2.0 falls in the >=1.97 segment; final scaling negates (-1m)
        self.assertAlmostEqual(m._base_drag(2.0), -(0.1478 + (2.0 - 1.97) * 0.037916667), places=6)
        self.assertAlmostEqual(m._base_drag(2.5), -(0.166 + (2.5 - 2.45) * -0.077090909), places=6)
        self.assertAlmostEqual(m._base_drag(1.1935), -0.1478, places=6)
        self.assertAlmostEqual(m._base_drag(0.5), -0.0547, places=6)

    def test_default_full_base(self):
        # a2 defaults to the base diameter: flat base -> full base drag
        m = self._model()
        self.assertEqual(m.boattail_rear_dia, 2.0)
        self.assertAlmostEqual(m._base_drag(2.0), -(0.1478 + (2.0 - 1.97) * 0.037916667), places=6)

    def test_boattail_scaling_zero(self):
        m = self._model()
        m.boattail_rear_dia = 0.0   # a2 == 0 -> scaled by 0 -> no base drag
        self.assertEqual(m._base_drag(2.0), 0.0)

    def test_with_boattail(self):
        m = self._model()
        m.boattail_rear_dia = 1.0   # half the base area
        cdb = m._base_drag(2.0)
        expected = -(0.1478 + (2.0 - 1.97) * 0.037916667) * (1.0 / 2.0) ** 2
        # ~1e-7 agreement is the bar
        self.assertAlmostEqual(cdb, expected, places=6)


class TestPreprocess(unittest.TestCase):
    def test_geometry(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import Part
        m = RocketModel([
            Part(kind="NoseCone", length=12, dia_front=3.0, dia_rear=0.0),
            Part(kind="BodyTube", x_station=12, length=60, dia_front=3.0, dia_rear=3.0),
        ])
        m._preprocess()
        self.assertAlmostEqual(m.body_len, 72.0)
        self.assertAlmostEqual(m.max_dia, 3.0)
        self.assertAlmostEqual(m.ref_area, 3.14159 * 1.5 ** 2)
        self.assertAlmostEqual(m.nose_front_dia, 3.0)   # nose BASE dia (cc)
        self.assertGreater(m.wetted_total, 0.0)
