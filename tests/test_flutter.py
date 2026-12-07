"""Fin flutter analysis tests (ss_aero_lib.flutter).

The flutter onset velocity follows Bennett's publication of NACA
Technical Note 4197 (Martin, 1958); the tests pin the geometry
metrics against hand-computed trapezoid values and the formula's
physical scaling.
"""

import math
import unittest

from ss_aero_lib import FinSet, Part, RocketModel
from ss_aero_lib.flutter import fin_flutter, fin_geometry, flutter_mach

# the 2RB-style fin: root 5", tip 2", span 5", sweep 3", t 0.125"
FIN = FinSet(count=4, root_chord=5.0, tip_chord=2.0, span=5.0,
             sweep_dist=3.0, thickness=0.125)

G10_GPA = 3.10
P_SL_PSIA = 14.6958


def _fin_part(fin, station=42.0):
    return Part(kind="Fins", x_station=station, length=6.0,
                dia_rear=3.0, dia_front=3.0, fins=fin)


class GeometryTestCase(unittest.TestCase):

    def test_trapezoid_metrics(self):
        g = fin_geometry(FIN)
        self.assertAlmostEqual(g.area, 17.5)              # (5+2)/2*5
        self.assertAlmostEqual(g.ar, 25.0 / 17.5)        # span^2/area
        self.assertAlmostEqual(g.taper, 0.4)
        self.assertAlmostEqual(g.tr, 0.125 / 5.0)
        # centroid: sweep*(cr/2+(ct-cr)/3) + (cr^2+cr*ct+ct^2)/6,
        # over (cr+ct)/2, then epsilon = cx/cr - 0.25
        cx = 2.0 * (3.0 * (2.5 - 1.0) + (25.0 + 10.0 + 4.0) / 6.0) / 7.0
        self.assertAlmostEqual(g.epsilon, cx / 5.0 - 0.25)

    def test_rectangle_metrics(self):
        g = fin_geometry(FinSet(count=3, root_chord=4.0, tip_chord=4.0,
                                span=3.0, sweep_dist=0.0,
                                thickness=0.125))
        self.assertAlmostEqual(g.ar, 3.0 / 4.0)      # s^2 / (c*s)
        self.assertAlmostEqual(g.taper, 1.0)
        self.assertAlmostEqual(g.epsilon, 0.25)      # cx = cr/2

    def test_no_geometry(self):
        # thickness defaults to 0.0625 in FinSet, so it must be
        # zeroed explicitly to make the geometry unusable
        for fin in (FinSet(),
                    FinSet(root_chord=5.0),
                    FinSet(root_chord=5.0, span=3.0, thickness=0.0)):
            self.assertIsNone(fin_geometry(fin))


class FlutterTestCase(unittest.TestCase):

    def test_hand_computed_mach(self):
        """Full formula by hand for the 2RB-style fin in G10 at sea
        level: DN, Term, GE/Term all recomputed independently."""
        g = fin_geometry(FIN)
        p0 = 14.6958 * 144.0                      # psf
        p = P_SL_PSIA * 144.0
        dn = 24.0 * g.epsilon * 1.4 * p0 / math.pi
        term = (dn * g.ar ** 3 * (g.taper + 1.0) / 2.0 * (p / p0)
                / (g.tr ** 3 * (g.ar + 2.0)))
        ge_psf = 3.10e9 / 47.88025898
        expected = math.sqrt(ge_psf / term)
        got = flutter_mach(g, G10_GPA, P_SL_PSIA)
        self.assertAlmostEqual(got, expected, places=9)
        self.assertAlmostEqual(got, 0.4454, places=3)

    def test_shear_modulus_scaling(self):
        """Vf goes as the square root of the shear modulus."""
        g = fin_geometry(FIN)
        m1 = flutter_mach(g, G10_GPA, P_SL_PSIA)
        m2 = flutter_mach(g, 4.0 * G10_GPA, P_SL_PSIA)
        self.assertAlmostEqual(m2 / m1, 2.0, places=6)

    def test_altitude_scaling(self):
        """Lower ambient pressure raises the flutter Mach."""
        g = fin_geometry(FIN)
        sea = flutter_mach(g, G10_GPA, 14.6958)
        high = flutter_mach(g, G10_GPA, 10.11)     # ~10,000 ft
        self.assertGreater(high, sea)
        self.assertAlmostEqual(high / sea,
                                math.sqrt(14.6958 / 10.11), places=3)

    def test_thickness_dominates(self):
        """The thickness ratio is cubed inside the square root."""
        g = fin_geometry(FIN)
        thin = flutter_mach(g, G10_GPA, P_SL_PSIA)
        thick = flutter_mach(
            fin_geometry(FinSet(count=4, root_chord=5.0, tip_chord=2.0,
                                span=5.0, sweep_dist=3.0,
                                thickness=0.25)),
            G10_GPA, P_SL_PSIA)
        self.assertAlmostEqual(thick / thin, 2.0 ** 1.5, places=6)

    def test_delta_fin_guard(self):
        """epsilon <= 0 (centroid at/ahead of the quarter chord):
        the formula is inapplicable -> no velocity."""
        forward = FinSet(count=3, root_chord=6.0, tip_chord=0.0,
                         span=3.0, sweep_dist=-4.0, thickness=0.25)
        g = fin_geometry(forward)
        self.assertLessEqual(g.epsilon, 0.0)
        self.assertIsNone(flutter_mach(g, G10_GPA, P_SL_PSIA))
        self.assertIsNone(flutter_mach(None, G10_GPA, P_SL_PSIA))


class FinFlutterModelTestCase(unittest.TestCase):
    """fin_flutter(): model-level analysis over the fin parts."""

    def setUp(self):
        self.model = RocketModel([
            Part(kind="NoseCone", length=12.0, dia_front=3.0),
            _fin_part(FIN),
            Part(kind="BodyTube", x_station=48.0, length=12.0,
                 dia_front=3.0, dia_rear=3.0),
        ])

    def test_one_result_per_fin_part(self):
        results = fin_flutter(self.model, G10_GPA)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].part_index, 1)
        g = fin_geometry(FIN)
        self.assertAlmostEqual(results[0].mach,
                               flutter_mach(g, G10_GPA,
                                            self.model.atmos.pressure),
                               places=12)
        # velocity = mach * sos at the evaluation altitude
        self.assertAlmostEqual(results[0].velocity_ft,
                               results[0].mach * self.model.atmos.sos,
                               places=12)

    def test_altitude_raises_mach(self):
        sea = fin_flutter(self.model, G10_GPA, 0.0)[0]
        high = fin_flutter(self.model, G10_GPA, 10000.0)[0]
        self.assertGreater(high.mach, sea.mach)
        self.assertAlmostEqual(
            high.mach / sea.mach,
            math.sqrt(self.model.atmos.pressure / 14.6958) ** -1,
            places=1)

    def test_launch_site_aware(self):
        """The site elevation shifts the atmosphere's pressure branch
        (set_launch_site), so fin_flutter evaluated above the site
        sees the site-corrected pressure."""
        plain = RocketModel([_fin_part(FIN)])
        site = RocketModel([_fin_part(FIN)])
        site.set_launch_site(altitude_ft=5000, pressure_inhg=0.0)
        r_plain = fin_flutter(plain, G10_GPA, 0.0)[0]
        r_site = fin_flutter(site, G10_GPA, 0.0)[0]
        self.assertLess(site.atmos.pressure, plain.atmos.pressure)
        self.assertGreater(r_site.mach, r_plain.mach)

    def test_delta_and_degenerate_parts(self):
        """Delta fins get a row with mach=None; degenerate (chord-0)
        fin parts are skipped outright."""
        model = RocketModel([
            Part(kind="NoseCone", length=12.0, dia_front=3.0),
            _fin_part(FinSet(count=3, root_chord=6.0, tip_chord=0.0,
                            span=3.0, sweep_dist=-4.0, thickness=0.25),
                     station=12.0),
            _fin_part(FinSet(), station=18.0),          # no geometry
        ])
        results = fin_flutter(model, G10_GPA)
        self.assertEqual([r.part_index for r in results], [1])
        self.assertIsNotNone(results[0].geometry)
        self.assertIsNone(results[0].mach)              # delta fin
        self.assertIsNone(results[0].velocity_ft)


if __name__ == "__main__":
    unittest.main()
