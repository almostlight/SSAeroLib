"""Tests for the transonic snapshot/blend in ss_aero_lib.aero."""

import math
import unittest


class TestTransonic(unittest.TestCase):
    """Transonic blend, checked against fresh
    M 0.9 / M 1.05 runs (the snapshot source).

    Reference geometry: the TestSupersonic reducer rocket (TO nose
    12x3.0, tube 60x3.0, Reducer 4x3.0->2.4 @72), alpha 2 deg, sea
    level, unless stated otherwise.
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

    def _finned(self, cross_section="Double Wedge"):
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import FinSet, Part
        return RocketModel([
            Part(kind="NoseCone", length=12, dia_front=3.0, dia_rear=0.0,
                 nose_shape="Tangent Ogive"),
            Part(kind="BodyTube", x_station=12, length=60, dia_front=3.0,
                 dia_rear=3.0),
            Part(kind="Fins", x_station=42.0, length=6.0,
                 dia_rear=3.0, dia_front=3.0,
                 fins=FinSet(count=4, root_chord=6.0, tip_chord=6.0,
                             sweep_dist=0.0, span=3.0,
                             cross_section=cross_section,
                             fx1=1.5, fx3=1.5, thickness=0.25)),
        ])

    def test_blend_hand_check(self):
        m = self._reducer_rocket()
        m.set_alpha(2.0)
        r = m.compute(0.95)
        # fresh snapshot-source runs (preprocessing is deterministic and
        # the per-part reset clears accumulators, so a fresh model at
        # M 0.9 / M 1.05 reproduces the snapshot values exactly)
        m09 = self._reducer_rocket()
        m09.set_alpha(2.0)
        r09 = m09.compute(0.9)
        m105 = self._reducer_rocket()
        m105.set_alpha(2.0)
        r105 = m105.compute(1.05)
        self.assertAlmostEqual(m.s09_cd, r09.cd, places=12)
        self.assertAlmostEqual(m.s105_cd, r105.cd, places=12)
        self.assertAlmostEqual(m.s09_cn, r09.cn, places=12)
        self.assertAlmostEqual(m.s105_cn, r105.cn, places=12)
        self.assertAlmostEqual(m.s09_cp, r09.cp, places=12)
        self.assertAlmostEqual(m.s105_cp, r105.cp, places=12)
        self.assertAlmostEqual(m.s09_cna04, r09.cn_alpha_0_4, places=12)
        self.assertAlmostEqual(m.s105_cna04, r105.cn_alpha_0_4, places=12)
        self.assertAlmostEqual(m.parts[0].snap09_cn_pot,
                               m09.parts[0].cn_pot, places=12)
        self.assertAlmostEqual(m.parts[0].snap105_cn_pot,
                               m105.parts[0].cn_pot, places=12)
        # M 0.95 > 0.925 and bs > bp (wave drag at 1.05): drag blends
        # from the 1.0425-scaled M 0.9 value over (M - 0.925)/0.125
        t = 0.05 / 0.15000000000000002
        t2 = 0.025 / 0.125
        self.assertAlmostEqual(r.cd,
            m.s09_cd_10425 + (m.s105_cd - m.s09_cd_10425) * t2, places=9)
        # CN / CP / CNa(0-4): unconditional linear blends over t
        self.assertAlmostEqual(r.cn,
            m.s09_cn + (m.s105_cn - m.s09_cn) * t, places=9)
        self.assertAlmostEqual(r.cp,
            m.s09_cp + (m.s105_cp - m.s09_cp) * t, places=9)
        self.assertAlmostEqual(r.cn_alpha_0_4,
            m.s09_cna04 + (m.s105_cna04 - m.s09_cna04) * t, places=9)
        # axis transforms from the blended CN copies (= cn) and CA terms
        g = 2.0 * math.pi / 180.0
        ca_po = (m.s09_ca_po_10425
                 + (m.s105_ca_po - m.s09_ca_po_10425) * t2)
        ca_pon = (m.s09_ca_pon_10425
                  + (m.s105_ca_pon - m.s09_ca_pon_10425) * t2)
        self.assertAlmostEqual(r.cd_power_off,
            r.cn * math.sin(g) + ca_po * math.cos(g), places=9)
        self.assertAlmostEqual(r.cl,
            r.cn * math.cos(g) - ca_pon * math.sin(g), places=9)
        self.assertAlmostEqual(r.cd_power_on,
            r.cn * math.sin(g) + ca_pon * math.cos(g), places=9)
        # per-part blends over t
        self.assertAlmostEqual(m.parts[0].cn_pot,
            m.parts[0].snap09_cn_pot
            + (m.parts[0].snap105_cn_pot - m.parts[0].snap09_cn_pot) * t,
            places=9)
        # the blend never sets the base drag; it stays at the M 1.05
        # snapshot value
        self.assertAlmostEqual(m.base_drag,
            m.s105_cd_base - m.s105_cd, places=12)
        # the blended CD sits between the two snapshot CDs
        self.assertGreater(r.cd, r09.cd)
        self.assertLess(r.cd, r105.cd)

    def test_quadratic_peak_branch(self):
        # M 0.92 <= 0.925 with bs > bp: quadratic growth off the M 0.9
        # values (1 + 68*(M - 0.9)^2)
        m = self._reducer_rocket()
        m.set_alpha(2.0)
        r = m.compute(0.92)
        m09 = self._reducer_rocket()
        m09.set_alpha(2.0)
        r09 = m09.compute(0.9)
        f = 1.0 + 68.0 * (0.92 - 0.9) ** 2
        self.assertAlmostEqual(r.cd, r09.cd * f, places=9)
        self.assertAlmostEqual(r.ca_power_off, r09.ca_power_off * f,
                               places=9)
        self.assertGreater(r.cd, r09.cd)
        # CN still blends linearly over t
        t = 0.02 / 0.15000000000000002
        self.assertAlmostEqual(r.cn,
            m.s09_cn + (m.s105_cn - m.s09_cn) * t, places=9)

    def test_bs_lt_bp_branch(self):
        # white box: force bs < bp (M 1.05 CD below the 1.0425-scaled
        # M 0.9 CD) -> direct linear blend from the M 0.9 value over t
        m = self._reducer_rocket()
        m.set_alpha(2.0)
        m._preprocess()
        m._transonic_snapshots(0.0)
        m.s105_cd = m.s09_cd_10425 - 0.01
        m.s105_cd_base = m.s09_cd_base_10425 - 0.01
        m.s105_ca_po = m.s09_ca_po_10425 - 0.005
        m.s105_ca_pon = m.s09_ca_pon_10425 - 0.005
        snap = m._transonic_snapshots
        m._transonic_snapshots = lambda alt: None
        try:
            m._transonic(0.95, 0.0)
        finally:
            m._transonic_snapshots = snap
        t = 0.05 / 0.15000000000000002
        self.assertAlmostEqual(m.cd,
            m.s09_cd + (m.s105_cd - m.s09_cd) * t, places=9)
        self.assertAlmostEqual(m.ca_po,
            m.s09_ca_po + (m.s105_ca_po - m.s09_ca_po) * t, places=9)
        self.assertAlmostEqual(m.ca_pon,
            m.s09_ca_pon + (m.s105_ca_pon - m.s09_ca_pon) * t, places=9)

    def test_alpha_zero_transonic(self):
        m = self._reducer_rocket()
        r = m.compute(0.95)
        self.assertAlmostEqual(r.cn, 0.0, places=12)
        self.assertAlmostEqual(r.cl, 0.0, places=12)
        # alpha = 0: cd_po = ca_po = cd; cd_pon = ca_pon = the blended
        # CD + base (base drag is negative -> power-on below power-off)
        self.assertAlmostEqual(r.cd_power_off, r.cd, places=9)
        t2 = 0.025 / 0.125
        expected_pon = (m.s09_cd_base_10425
                        + (m.s105_cd_base - m.s09_cd_base_10425) * t2)
        self.assertAlmostEqual(r.cd_power_on, expected_pon, places=9)
        self.assertLess(r.cd_power_on, r.cd)

    def test_regime_continuity(self):
        # just inside the band the blend matches the snapshot regimes
        m = self._reducer_rocket()
        m.set_alpha(2.0)
        r = m.compute(0.9001)
        m09 = self._reducer_rocket()
        m09.set_alpha(2.0)
        r09 = m09.compute(0.9)
        self.assertAlmostEqual(r.cd, r09.cd, delta=1e-3)
        self.assertAlmostEqual(r.cn, r09.cn, delta=1e-3)
        r2 = m.compute(1.0499)
        m105 = self._reducer_rocket()
        m105.set_alpha(2.0)
        r105 = m105.compute(1.05)
        self.assertAlmostEqual(r2.cd, r105.cd, delta=1e-3)
        self.assertAlmostEqual(r2.cn, r105.cn, delta=1e-3)

    def test_finned_transonic(self):
        m = self._finned()
        m.set_alpha(2.0)
        r = m.compute(0.95)
        self.assertGreater(r.cd, 0.0)
        self.assertGreater(r.cn, 0.0)
        fp = m.parts[2]
        t = 0.05 / 0.15000000000000002
        self.assertAlmostEqual(fp.cn_visc,
            fp.snap09_cn_visc
            + (fp.snap105_cn_visc - fp.snap09_cn_visc) * t, places=9)
        # the fin CN snapshots differ between the regimes
        self.assertNotAlmostEqual(fp.snap09_cn_visc, fp.snap105_cn_visc)
        # viscous-crossflow subsonic variant flows through the blend too
        m2 = self._finned()
        m2.viscous_crossflow = True
        m2.set_alpha(2.0)
        r2 = m2.compute(0.95)
        self.assertGreater(r2.cn, 0.0)
        for cs in ("Subsonic NACA", "Biconvex", "Hexagonal", "Single Wedge",
                   "Hexagonal Blunt Base", "Rounded", "Square"):
            mm = self._finned(cross_section=cs)
            mm.set_alpha(2.0)
            rr = mm.compute(0.95)
            self.assertGreater(rr.cd, 0.0, cs)
            self.assertGreater(rr.cn, 0.0, cs)
