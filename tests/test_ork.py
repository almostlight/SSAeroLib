"""Tests for ss_aero_lib.ork (the OpenRocket .ork loader)."""

import unittest
import zipfile
from io import BytesIO

DEFINITION = """<openrocket version="1.10">
  <rocket>
    <subcomponents>
      <stage>
        <name>Sustainer</name>
        <subcomponents>
          <nosecone>
            <name>Nose</name>
            <finish>optimum</finish>
            <length>0.2</length>
            <shape>ogive</shape>
            <aftradius>0.05</aftradius>
          </nosecone>
          <bodytube>
            <name>T1</name>
            <length>1.0</length>
            <radius>auto 0.05</radius>
          </bodytube>
          <bodytube>
            <name>T2</name>
            <length>0.5</length>
            <radius>auto 0.05</radius>
          </bodytube>
          <transition>
            <name>Boattail</name>
            <length>0.1</length>
            <shape>conical</shape>
            <foreradius>auto 0.05</foreradius>
            <aftradius>0.03</aftradius>
            <subcomponents>
              <trapezoidfinset>
                <name>Fins</name>
                <fincount>3</fincount>
                <rootchord>0.2</rootchord>
                <tipchord>0.1</tipchord>
                <sweep>0.1</sweep>
                <height>0.08</height>
                <thickness>0.005</thickness>
                <crosssection>diamond</crosssection>
                <position type="bottom">0.0</position>
              </trapezoidfinset>
            </subcomponents>
          </transition>
          <launchlug>
            <name>Lug</name>
            <outerradius>0.01</outerradius>
          </launchlug>
          <masscomponent>
            <name>Ballast</name>
            <mass>0.5</mass>
          </masscomponent>
          <podset>
            <name>Pod</name>
          </podset>
        </subcomponents>
      </stage>
    </subcomponents>
  </rocket>
</openrocket>
"""

IN = 1.0 / 0.0254


class TestContainers(unittest.TestCase):
    def test_plain_xml_and_zip_agree(self):
        from ss_aero_lib.ork import load_ork_bytes, load_ork_string
        m_plain = load_ork_string(DEFINITION)
        buf = BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("rocket.ork", DEFINITION)
        m_zip = load_ork_bytes(buf.getvalue())
        self.assertEqual(
            [(p.kind, round(p.x_station, 6), round(p.length, 6))
             for p in m_plain.parts],
            [(p.kind, round(p.x_station, 6), round(p.length, 6))
             for p in m_zip.parts])

    def test_rejects_non_ork(self):
        from ss_aero_lib.ork import load_ork_string
        with self.assertRaises(ValueError):
            load_ork_string("<foo/>")
        with self.assertRaises(ValueError):
            load_ork_string(DEFINITION, stage=1)


class TestMapping(unittest.TestCase):
    def setUp(self):
        from ss_aero_lib.ork import load_ork_string
        self.model = load_ork_string(DEFINITION)
        self.parts = self.model.parts

    def test_kinds_and_stations(self):
        kinds = [p.kind for p in self.parts]
        self.assertEqual(kinds, ["NoseCone", "BodyTube", "Reducer",
                                 "Fins", "LaunchLug"])
        nose, tube, boattail, _fins, lug = self.parts
        self.assertAlmostEqual(nose.length, 0.2 * IN, places=9)
        self.assertAlmostEqual(nose.dia_front, 0.1 * IN, places=9)
        self.assertEqual(nose.nose_shape, "Tangent Ogive")
        self.assertAlmostEqual(tube.x_station, 0.2 * IN, places=9)
        # the two equal-diameter tubes are merged
        self.assertAlmostEqual(tube.length, 1.5 * IN, places=9)
        self.assertAlmostEqual(boattail.length, 0.1 * IN, places=9)
        self.assertAlmostEqual(boattail.dia_front, 0.1 * IN, places=9)
        self.assertAlmostEqual(boattail.dia_rear, 0.06 * IN, places=9)
        self.assertAlmostEqual(lug.dia_front, 0.02 * IN, places=9)

    def test_fin_on_transition(self):
        fins = self.parts[3]
        # position bottom 0 with root 0.2 on a 0.1 transition: the LE
        # sits 0.1 m forward of the transition, on the tube
        self.assertAlmostEqual(fins.x_station, 1.6 * IN, places=9)
        f = fins.fins
        self.assertEqual(f.count, 3)
        self.assertAlmostEqual(f.root_chord, 0.2 * IN, places=9)
        self.assertAlmostEqual(f.tip_chord, 0.1 * IN, places=9)
        self.assertAlmostEqual(f.sweep_dist, 0.1 * IN, places=9)
        self.assertAlmostEqual(f.span, 0.08 * IN, places=9)
        self.assertEqual(f.cross_section, "Double Wedge")
        # LE dia: on the tube -> tube dia; TE dia: transition end
        # taper -> rear dia (the loader.py fin dia pass behavior)
        self.assertAlmostEqual(fins.dia_rear, 0.1 * IN, places=9)
        self.assertAlmostEqual(fins.dia_front, 0.06 * IN, places=9)
        # location: parent aft end -> LE
        self.assertAlmostEqual(f.location, 0.2 * IN, places=9)
        # wedge apex defaults for a diamond section
        self.assertAlmostEqual(f.fx1, 0.1 * IN, places=9)

    def test_options_and_warnings(self):
        self.assertEqual(self.model.roughness, 5e-05)     # optimum
        warns = " | ".join(self.model.ork_warnings)
        self.assertIn("Pod", warns)
        self.assertNotIn("ballast", warns.lower())   # mass: silent

    def test_compute_runs(self):
        self.model.set_alpha(2.0)
        r = self.model.compute(1.5)
        self.assertGreater(r.cd, 0.0)
        self.assertGreater(r.cp, 0.0)


class TestFitFallbacks(unittest.TestCase):
    def test_unknown_shape_and_freeform(self):
        from ss_aero_lib.ork import load_ork_string
        doc = DEFINITION.replace("<shape>ogive</shape>",
                                 "<shape>turboencabulator</shape>")
        doc = doc.replace(
            "<trapezoidfinset>",
            "<freeformfinset>")
        doc = doc.replace(
            """<fincount>3</fincount>""",
            """<fincount>3</fincount>
              <crosssection>rounded</crosssection>
              <thickness>0.005</thickness>""")
        doc = doc.replace(
            """<rootchord>0.2</rootchord>
                <tipchord>0.1</tipchord>
                <sweep>0.1</sweep>
                <height>0.08</height>
                <thickness>0.005</thickness>
                <crosssection>diamond</crosssection>
                <position type="bottom">0.0</position>""",
            """<position type="bottom">0.0</position>
              <finpoints>
                <point x="0.0" y="0.0"/>
                <point x="0.1" y="0.08"/>
                <point x="0.18" y="0.08"/>
                <point x="0.19" y="0.0"/>
                <point x="0.2" y="0.0"/>
              </finpoints>""")
        doc = doc.replace("</trapezoidfinset>", "</freeformfinset>")
        model = load_ork_string(doc)
        warns = " | ".join(model.ork_warnings)
        self.assertIn("turboencabulator", warns)
        self.assertIn("bounding trapezoid", warns)
        self.assertEqual(model.parts[0].nose_shape, "Tangent Ogive")
        fins = next(p for p in model.parts if p.kind == "Fins")
        self.assertEqual(fins.fins.cross_section, "Rounded")
        # 5-point polygon: bounding fit root = 0.2, sweep = 0.1
        self.assertAlmostEqual(fins.fins.root_chord, 0.2 * IN, places=9)
        self.assertAlmostEqual(fins.fins.sweep_dist, 0.1 * IN, places=9)

    def test_sweep_zero_clamped(self):
        from ss_aero_lib.ork import load_ork_string
        doc = DEFINITION.replace("<sweep>0.1</sweep>", "<sweep>0.0</sweep>")
        model = load_ork_string(doc)
        fins = next(p for p in model.parts if p.kind == "Fins")
        self.assertAlmostEqual(fins.fins.sweep_dist, 0.01, places=12)


class TestNozzleExitDia(unittest.TestCase):
    def test_param_sets_boattail_rear_dia(self):
        from ss_aero_lib.ork import load_ork_string
        model = load_ork_string(DEFINITION)
        self.assertIsNone(model.boattail_rear_dia)
        model = load_ork_string(DEFINITION, nozzle_exit_dia=2.4)
        self.assertAlmostEqual(model.boattail_rear_dia, 2.4, places=12)

    def test_power_on_base_drag_scaling(self):
        # power-on vs power-off CD differ only in the base-drag term,
        # which scales with (a2/base_dia)^2 (the base-drag table);
        # the alpha rotation divides both by cos(alpha), so the ratio of
        # the power-on/power-off differences isolates the area scaling
        from ss_aero_lib.ork import load_ork_string
        m_def = load_ork_string(DEFINITION)
        m_noz = load_ork_string(DEFINITION, nozzle_exit_dia=2.4)
        m_def.set_alpha(2.0)
        m_noz.set_alpha(2.0)
        r_def = m_def.compute(1.5)
        r_noz = m_noz.compute(1.5)
        expected = (r_def.cd_power_off
                   + (r_def.cd_power_on - r_def.cd_power_off)
                   * (2.4 / m_def.base_dia) ** 2)
        self.assertAlmostEqual(r_noz.cd_power_on, expected, places=12)
        # the base-drag term carries the engine's sign (negative here:
        # the M 1.5 cdb branch subtracts), so a nozzle wider than the
        # base grows its magnitude and lowers cd_power_on
        self.assertLess(r_noz.cd_power_on, r_def.cd_power_on)
        # power-off is untouched by the nozzle
        self.assertEqual(r_noz.cd_power_off, r_def.cd_power_off)
