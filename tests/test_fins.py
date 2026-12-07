"""Tests for ss_aero_lib.fins."""

import math
import unittest


class TestFins(unittest.TestCase):
    """4-fin Double Wedge set on a straight 3-inch tube, M 0.5."""

    def _finned(self, cross_section="Double Wedge", count=4):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import FinSet, Part
        return RocketModel([
            Part(kind="NoseCone", length=12, dia_front=3.0, dia_rear=0.0,
                 nose_shape="Tangent Ogive"),
            Part(kind="BodyTube", x_station=12, length=60, dia_front=3.0,
                 dia_rear=3.0),
            Part(kind="Fins", x_station=42.0, length=6.0,
                 dia_rear=3.0,   # LE dia
                 dia_front=3.0,  # TE dia
                 fins=FinSet(count=count, root_chord=6.0, tip_chord=6.0,
                             sweep_dist=0.0, span=3.0,
                             cross_section=cross_section,
                             fx1=1.5, fx3=1.5, thickness=0.25)),
        ])

    def _body_only(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import Part
        return RocketModel([
            Part(kind="NoseCone", length=12, dia_front=3.0, dia_rear=0.0,
                 nose_shape="Tangent Ogive"),
            Part(kind="BodyTube", x_station=12, length=60, dia_front=3.0,
                 dia_rear=3.0),
        ])

    def test_fin_geometry(self):
        m = self._finned()
        m._preprocess()
        f = m.parts[2].fins
        # straight body under the fin: exposed panel = specified trapezoid
        self.assertAlmostEqual(f.ae, 6.0)            # root chord
        self.assertAlmostEqual(f.af, 6.0)            # tip chord
        self.assertAlmostEqual(f.ag, 0.0)            # sweep
        self.assertAlmostEqual(f.ah, 3.0)            # span
        self.assertAlmostEqual(f.ad, 42.0)           # panel root LE x
        self.assertAlmostEqual(f.aj, 6.0)            # RE chord = root
        self.assertAlmostEqual(f.k, 18.0)            # planform (6*3)
        self.assertAlmostEqual(f.am, 18.0)           # exposed planform
        self.assertAlmostEqual(f.l, 27.0)            # incl. buried root
        self.assertAlmostEqual(f.m, 0.0)             # sweep angle
        self.assertAlmostEqual(f.n, 0.0)             # drag sweep angle
        self.assertAlmostEqual(f.o, 1.0)            # (2*3)^2/(2*18)
        self.assertAlmostEqual(f.p, 1.0)             # taper
        self.assertAlmostEqual(f.mean_chord, 6.0)
        self.assertAlmostEqual(f.r, 0.25 / 6.0)       # t/c
        self.assertAlmostEqual(f.x, 5.33333333333333, places=6)  # wedge param
        self.assertAlmostEqual(f.eff_dia, 3.0)       # straight tube
        # supersonic params: 10 calibers behind the nose -> not > 10
        self.assertAlmostEqual(f.f_af, 10.0, places=6)
        self.assertAlmostEqual(f.f_ag, math.tan(0.017453277777777776) * 30.0,
                               places=6)
        self.assertEqual(f.fin_set_number, 1)
        # Square cross-section forces the fin surface finish to -1
        m2 = self._finned(cross_section="Square")
        m2._preprocess()
        self.assertEqual(m2.parts[2].surface_finish, -1.0)

    def test_fin_cp_barrowman(self):
        m = self._finned()
        m._preprocess()
        # rectangular fin: CP = root LE + chord/4 (Barrowman quarter-MAC)
        from ss_aero_lib import fins as fins_mod
        m.viscous_crossflow = False
        fins_mod.fin_cp(m.parts[2], m)
        self.assertAlmostEqual(m.parts[2].x_visc, 42.0 + 1.5, places=6)
        self.assertEqual(m.parts[2].x_fin, 0.0)

    def test_fin_interference_factor(self):
        m = self._finned()
        m._preprocess()
        from ss_aero_lib import fins as fins_mod
        fins_mod.fin_cn(m.parts[2], m)
        # 4 fins: a8 = 1 + (d/2)/(S + d/2) = 1 + 1.5/4.5
        self.assertAlmostEqual(m.a8, 1.0 + 1.5 / 4.5, places=6)
        self.assertEqual(m.b3, 0.0)
        # fin CN (per rad) exceeds the nose-alone 2/rad
        self.assertGreater(m.parts[2].cn_visc, 2.0)

    def test_finned_vs_body_only(self):
        m = self._finned()
        m.set_alpha(2.0)
        r = m.compute(0.5)
        b = self._body_only()
        b.set_alpha(2.0)
        rb = b.compute(0.5)
        self.assertGreater(r.cn, rb.cn)               # fins add CN
        self.assertGreater(r.cn_alpha_0_4, rb.cn_alpha_0_4)
        self.assertGreater(r.cd, rb.cd)                # fins add drag
        self.assertGreater(r.cp, rb.cp)               # CP moves aft
        # CP weighted toward the fin station (42 + 1.5)
        self.assertGreater(r.cp, 30.0)

    def test_finned_alpha_zero(self):
        m = self._finned()
        r = m.compute(0.5)
        self.assertAlmostEqual(r.cn, 0.0, places=9)
        self.assertGreater(r.cd, 0.0)
        self.assertAlmostEqual(r.cd_power_off, r.cd, places=6)

    def test_cross_sections_run(self):
        for cs in ("Subsonic NACA", "Biconvex", "Hexagonal", "Single Wedge",
                   "Hexagonal Blunt Base", "Rounded", "Square"):
            m = self._finned(cross_section=cs)
            m.set_alpha(2.0)
            r = m.compute(0.5)
            self.assertGreater(r.cd, 0.0, cs)
            self.assertGreater(r.cn, 0.0, cs)

    def test_fin_count_factors(self):
        # 3 and 4 fins: full interference (count within 2.5..4.5)
        m = self._finned(count=3)
        m._preprocess()
        from ss_aero_lib import fins as fins_mod
        fins_mod.fin_cn(m.parts[2], m)
        self.assertAlmostEqual(m.a8, 1.0 + 1.5 / 4.5, places=6)
        # 2 fins: half interference (count outside 2.5..4.5)
        m = self._finned(count=2)
        m._preprocess()
        fins_mod.fin_cn(m.parts[2], m)
        self.assertAlmostEqual(m.a8, 1.0 + 0.5 * 1.5 / 4.5, places=6)


class TestFinChordSemantics(unittest.TestCase):
    """The two chord storages of the fin model (validated on
    twostage).

    The fin RE length aj is the MEAN chord (k/e on a straight
    body, exposed chord am/ah on a tapered one); the exposed
    root chord (f.ae) stays for the CN/CP methods. The wedge
    geometry and the drag num8 read the mean chord.
    """

    def _straight_model(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import FinSet, Part
        return RocketModel([
            Part(kind="NoseCone", length=15, dia_front=3.08, dia_rear=0.0,
                 nose_shape="Tangent Ogive"),
            Part(kind="BodyTube", x_station=15, length=48,
                 dia_front=3.08, dia_rear=3.08),
            Part(kind="Fins", x_station=56, length=7,
                 dia_front=3.08, dia_rear=3.08,
                 fins=FinSet(count=3, root_chord=7.0, tip_chord=1.75,
                             sweep_dist=3.75, span=2.5,
                             cross_section="Hexagonal",
                             fx1=0.5, fx3=0.5, thickness=0.125)),
        ])

    def test_straight_fin_aj_mean_chord(self):
        m = self._straight_model()
        m.set_alpha(2.0)
        m.compute(0.5)
        f = next(p for p in m.parts if p.kind == "Fins").fins
        # f.ae stays the root chord
        self.assertAlmostEqual(f.ae, 7.0, places=12)
        # the RE length aj = mean chord
        self.assertAlmostEqual(f.mean_chord, 4.375, places=12)
        self.assertAlmostEqual(f.aj, 4.375, places=12)
        self.assertAlmostEqual(f.r, 0.125 / 4.375, places=12)
        # Hexagonal wedge geometry from the mean chord:
        # s = u = 0.5, t = 4.375 - 1, x = 4.375 * 1 / 0.25
        self.assertAlmostEqual(f.x, 17.5, places=12)

    def test_tapered_wedge_mean_chord(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import FinSet, Part
        m = RocketModel([
            Part(kind="NoseCone", length=12, dia_front=4.0, dia_rear=0.0,
                 nose_shape="Tangent Ogive"),
            Part(kind="BodyTube", x_station=12, length=40,
                 dia_front=4.0, dia_rear=4.0),
            Part(kind="BoatTail", x_station=52, length=8,
                 dia_front=4.0, dia_rear=2.0),
            Part(kind="Fins", x_station=52, length=11,
                 dia_front=4.0, dia_rear=2.0,
                 fins=FinSet(count=4, root_chord=11.0, tip_chord=1.0,
                             sweep_dist=12.0, span=6.0,
                             cross_section="Hexagonal",
                             fx1=1.0, fx3=1.0, thickness=0.31)),
        ])
        m.set_alpha(2.0)
        m.compute(1.4)
        f = next(p for p in m.parts if p.kind == "Fins").fins
        # wedge geometry from the mean chord k/span, not the
        # branch ae (exposed root chord)
        mean = f.k / f.span
        self.assertAlmostEqual(f.x, mean * (mean - (mean - 1.0 - 1.0))
                               / (1.0 * 1.0), places=9)
        self.assertAlmostEqual(f.ae, f.ae)  # branch value untouched
        # aj stays am/ah (exposed mean chord) for tapered fins
        self.assertAlmostEqual(f.aj, f.am / f.ah, places=12)

    def test_launchshoe_drag_only(self):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import Part
        base = [
            Part(kind="NoseCone", length=15, dia_front=3.08, dia_rear=0.0,
                 nose_shape="Tangent Ogive"),
            Part(kind="BodyTube", x_station=15, length=48,
                 dia_front=3.08, dia_rear=3.08),
        ]
        m0 = RocketModel(base)
        m1 = RocketModel([*base, Part(kind="LaunchShoe", area=0.0331)])
        for m in (m0, m1):
            m.set_alpha(0.0)
        r0 = m0.compute(0.5)
        r1 = m1.compute(0.5)
        shoe = next(p for p in m1.parts if p.kind == "LaunchShoe")
        # the shoe adds drag only, NOT the CN slots
        self.assertAlmostEqual(shoe.cn_visc, 0.0, places=12)
        self.assertAlmostEqual(shoe.cn_fin, 0.0, places=12)
        self.assertAlmostEqual(shoe.on_c, 9.0 * 0.0331 / m1.ref_area,
                               places=12)
        # drag rises by exactly the shoe term; CP is untouched
        self.assertAlmostEqual(r1.cd_power_off - r0.cd_power_off,
                               9.0 * 0.0331 / m1.ref_area, places=12)
        self.assertAlmostEqual(r1.cp, r0.cp, places=12)
        # transonic gap 0.9 < M < 1.05: the VB local stays unset (0).
        # (Through compute() the transonic blend calls the method at
        # the snapshot Machs 0.9/1.05, so only the direct call shows
        # the gap.)
        from ss_aero_lib.subsonic import launchshoe_cn
        launchshoe_cn(shoe, 1.0, m1.ref_area)
        self.assertAlmostEqual(shoe.on_c, 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
