"""Tests for ss_aero_lib.ork (the OpenRocket .ork loader)."""

import math
import unittest
import zipfile
from io import BytesIO

import ss_aero_lib
from ss_aero_lib.mass import KG_TO_LB, M_TO_IN
from ss_aero_lib.ork import load_ork_string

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
        # the stage-level mass component has no <position>: it is
        # counted, and the missing position is called out
        self.assertIn("ballast", warns.lower())
        self.assertEqual([item.name for item in self.model.mass_items],
                         ["Ballast"])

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
        self.assertIn("trapezoid through its root and tip corners",
                      warns)
        self.assertEqual(model.parts[0].nose_shape, "Tangent Ogive")
        fins = next(p for p in model.parts if p.kind == "Fins")
        self.assertEqual(fins.fins.cross_section, "Rounded")
        # 5-point polygon: bounding fit root = 0.2, sweep = 0.1
        self.assertAlmostEqual(fins.fins.root_chord, 0.2 * IN, places=9)
        self.assertAlmostEqual(fins.fins.sweep_dist, 0.1 * IN, places=9)

    def test_root_chord_measures_the_outline_along_the_body(self):
        """A root that tucks below the body line (the 2RBULENCE fin
        ends at y = -0.025) still has its chord taken at y = 0, so the
        span and sweep are the visible ones, not the bounding box."""
        from ss_aero_lib.ork import load_ork_string
        doc = DEFINITION.replace(
            "<trapezoidfinset>", "<freeformfinset>")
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
                <point x="0.15" y="0.08"/>
                <point x="0.17" y="0.08"/>
                <point x="0.14" y="-0.01"/>
              </finpoints>""")
        doc = doc.replace("</trapezoidfinset>", "</freeformfinset>")
        model = load_ork_string(doc)
        fins = next(p for p in model.parts if p.kind == "Fins").fins
        # the outline meets y = 0 at 0.0 and where the trapezoid's
        # trailing edge cuts it (0.17 - 0.03 * 0.08 / 0.09), not at 0.17
        root = 0.17 - 0.03 * 0.08 / 0.09
        self.assertAlmostEqual(fins.root_chord, root * IN, places=9)
        self.assertAlmostEqual(fins.tip_chord, 0.02 * IN, places=9)
        self.assertAlmostEqual(fins.sweep_dist, 0.15 * IN, places=9)
        self.assertAlmostEqual(fins.span, 0.08 * IN, places=9)

    def test_sweep_zero_clamped(self):
        from ss_aero_lib.ork import load_ork_string
        doc = DEFINITION.replace("<sweep>0.1</sweep>", "<sweep>0.0</sweep>")
        model = load_ork_string(doc)
        fins = next(p for p in model.parts if p.kind == "Fins")
        self.assertAlmostEqual(fins.fins.sweep_dist, 0.01, places=12)


class TestFinCrossSections(unittest.TestCase):
    """OpenRocket's three fin sections onto the engine's: its "airfoil"
    is the engine's Subsonic NACA, the mapping OpenRocket's own RASAero
    exporter makes."""

    def section(self, crosssection):
        from ss_aero_lib.ork import load_ork_string
        doc = DEFINITION.replace("<crosssection>diamond</crosssection>",
                                 "<crosssection>%s</crosssection>"
                                 % crosssection)
        model = load_ork_string(doc)
        fins = next(p for p in model.parts if p.kind == "Fins")
        return fins.fins

    def test_the_three_openrocket_sections_map(self):
        self.assertEqual(self.section("square").cross_section, "Square")
        self.assertEqual(self.section("rounded").cross_section, "Rounded")
        self.assertEqual(self.section("airfoil").cross_section,
                         "Subsonic NACA")

    def test_the_airfoil_carries_no_wedge_faces(self):
        # fx1/fx3 are the LE/TE faces of the sharp sections; a NACA
        # section has neither, so the loader leaves them at zero
        fins = self.section("airfoil")
        self.assertEqual(fins.fx1, 0.0)
        self.assertEqual(fins.fx3, 0.0)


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

MASS_ORK = """<openrocket version="22.02">
  <rocket>
    <subcomponents>
      <stage>
        <name>Sustainer</name>
        <subcomponents>
          <nosecone>
            <name>Nose</name>
            <length>0.2</length>
            <shape>conical</shape>
            <aftradius>0.05</aftradius>
            <thickness>0.002</thickness>
            <material type="bulk" density="1840.0">G10</material>
          </nosecone>
          <bodytube>
            <name>Tube</name>
            <length>1.0</length>
            <radius>auto 0.05</radius>
            <thickness>0.001</thickness>
            <material type="bulk" density="1840.0">G10</material>
            <subcomponents>
              <innertube configid="mount1">
                <name>Mount</name>
                <length>0.3</length>
                <radius>0.02</radius>
                <thickness>0.001</thickness>
                <material type="bulk" density="1400.0">Cardboard</material>
              </innertube>
              <masscomponent>
                <name>Ballast</name>
                <length>0.05</length>
                <radius>0.02</radius>
                <mass>0.5</mass>
                <position type="top">0.1</position>
              </masscomponent>
              <trapezoidfinset>
                <name>Fins</name>
                <fincount>4</fincount>
                <rootchord>0.2</rootchord>
                <tipchord>0.1</tipchord>
                <sweep>0.1</sweep>
                <height>0.1</height>
                <thickness>0.003</thickness>
                <material type="bulk" density="700.0">Plywood</material>
                <position type="bottom">0.0</position>
              </trapezoidfinset>
            </subcomponents>
          </bodytube>
        </subcomponents>
      </stage>
    </subcomponents>
    <motorconfiguration configid="c1">
      <stage>
        <motor mount="mount1">
          <designation>Z5K-combined</designation>
          <length>0.3</length>
        </motor>
      </stage>
    </motorconfiguration>
  </rocket>
</openrocket>
"""


def _items(model):
    return {item.name: item for item in model.mass_items}


class TestMass(unittest.TestCase):
    """Component mass / CG: the .ork's own material data only."""

    def test_shell_masses_match_the_analytic_values(self):
        items = _items(ss_aero_lib.load_ork_string(MASS_ORK))
        # conical nose shell: the wall stays normal to the surface, so
        # the radial wall is t * sqrt(1 + (R / L)^2) and V = pi L (R h - h^2)
        wall = 0.002 * math.sqrt(1.0 + (0.05 / 0.2) ** 2)
        self.assertAlmostEqual(
            items["Nose"].mass_kg,
            math.pi * 0.2 * (0.05 * wall - wall * wall) * 1840.0, places=3)
        # tube annulus
        self.assertAlmostEqual(
            items["Tube"].mass_kg,
            math.pi * (0.05 ** 2 - 0.049 ** 2) * 1.0 * 1840.0, places=6)
        # 4 fins of (0.2 + 0.1) / 2 * 0.1 m^2
        self.assertAlmostEqual(items["Fins"].mass_kg, 0.126, places=6)
        self.assertAlmostEqual(items["Ballast"].mass_kg, 0.5, places=6)

    def test_cg_offsets_follow_the_stations(self):
        items = _items(ss_aero_lib.load_ork_string(MASS_ORK))
        # the cone's wall centre sits just aft of 2/3 L (a finite wall
        # holds more material near the base than a thin-shell model)
        self.assertAlmostEqual(items["Nose"].cg_m, 0.2 * 2.0 / 3.0,
                               delta=0.002)
        # the tube starts after the 0.2 m nose
        self.assertAlmostEqual(items["Tube"].cg_m, 0.7, places=4)
        # the mount defaults to the parent's rear: 1.2 - 0.3, mid-length
        self.assertAlmostEqual(items["Mount"].cg_m, 1.05, places=4)
        # ballast at position type="top" 0.1 m into the tube
        self.assertAlmostEqual(items["Ballast"].cg_m, 0.325, places=4)
        # fins at the tube's rear: 1.2 - 0.2 root chord, then the
        # trapezoid centroid (0.12222 m into the chord)
        self.assertAlmostEqual(items["Fins"].cg_m, 1.122222, places=5)

    def test_airframe_summary_and_motor_mount(self):
        model = ss_aero_lib.load_ork_string(MASS_ORK)
        total = sum(item.mass_kg for item in model.mass_items)
        self.assertAlmostEqual(model.airframe_mass_lb, total * KG_TO_LB,
                               places=6)
        moment = sum(item.mass_kg * item.cg_m for item in model.mass_items)
        self.assertAlmostEqual(model.airframe_cg_in,
                               moment / total * M_TO_IN, places=5)
        # pre-1.10 motor reference: <motorconfiguration> -> mount configid
        self.assertEqual([designation for designation, _centre
                          in model.mounted_motors], ["Z5K-combined"])
        self.assertAlmostEqual(model.mounted_motors[0][1], 1.05 * M_TO_IN,
                               places=5)

    def test_override_mass_wins_over_geometry(self):
        # a tape-weighed nose replaces its material-derived mass
        ork = MASS_ORK.replace("<thickness>0.002</thickness>",
                               "<override mass=\"0.25\" cg=\"0.1\"/>")
        items = _items(ss_aero_lib.load_ork_string(ork))
        self.assertAlmostEqual(items["Nose"].mass_kg, 0.25, places=6)
        # the override CG is measured from the component's own front
        self.assertAlmostEqual(items["Nose"].cg_m, 0.1, places=6)

    def test_surface_material_uses_area(self):
        ork = MASS_ORK.replace(
            "<material type=\"bulk\" density=\"700.0\">Plywood</material>",
            "<material type=\"surface\" density=\"0.3\">Paint</material>")
        items = _items(ss_aero_lib.load_ork_string(ork))
        # both faces of 4 fins, 0.015 m^2 each, 0.3 kg/m^2
        self.assertAlmostEqual(items["Fins"].mass_kg,
                               2.0 * 0.015 * 0.3 * 4, places=6)

    def test_missing_material_is_reported_not_guessed(self):
        for material in (
                "<material>G10</material>",
                "<material type=\"bulk\">G10</material>",
                "<material type=\"bulk\" density=\"0\">G10</material>"):
            ork = MASS_ORK.replace(
                "<material type=\"bulk\" density=\"1840.0\">G10</material>",
                material, 1)
            model = ss_aero_lib.load_ork_string(ork)
            self.assertNotIn("Nose", _items(model))
            self.assertTrue(any("nose cone" in warning and
                                "no material density" in warning
                                for warning in model.ork_warnings))

    def test_pre_2202_design_reports_no_shell_masses(self):
        """The 15.03-style definition carries no materials, so only the
        explicit mass component weighs anything and the shells are
        reported instead of estimated."""
        model = load_ork_string(DEFINITION)
        self.assertEqual([item.kind for item in model.mass_items],
                         ["MassComponent"])
        self.assertAlmostEqual(model.airframe_mass_lb, 0.5 * KG_TO_LB,
                               places=6)
        self.assertTrue(any("no material density" in warning
                            for warning in model.ork_warnings))
        # nothing to weigh at all is called out, not silently zero
        empty = load_ork_string(DEFINITION.replace("<mass>0.5</mass>",
                                                   ""))
        self.assertEqual(empty.mass_items, [])
        self.assertEqual(empty.airframe_mass_lb, 0.0)
        self.assertTrue(any("no component mass could be read" in warning
                            for warning in empty.ork_warnings))


# inner structure: a motor mount, two couplers, a ring and a bulkhead
# inside a 1.5 mm cardboard tube, all with OpenRocket's "auto" radii
COUPLER_ORK = """<openrocket version="22.02">
  <rocket>
    <subcomponents>
      <stage>
        <subcomponents>
          <nosecone>
            <name>Nose</name>
            <length>0.2</length>
            <shape>ogive</shape>
            <aftradius>0.05</aftradius>
            <thickness>0.002</thickness>
            <material type="bulk" density="1400.0">G10</material>
          </nosecone>
          <bodytube>
            <name>Tube</name>
            <length>1.0</length>
            <radius>0.05</radius>
            <thickness>0.0015</thickness>
            <material type="bulk" density="420.0">Cardboard</material>
            <subcomponents>
              <innertube configid="mount1">
                <name>Motor mount</name>
                <length>0.3</length>
                <radius>0.02</radius>
                <thickness>0.0015</thickness>
                <material type="bulk" density="680.0">Cardboard</material>
                <axialoffset method="top">0.6</axialoffset>
              </innertube>
              <tubecoupler>
                <name>Coupler numbered</name>
                <length>0.1</length>
                <radius>auto 0.0485</radius>
                <thickness>0.0015</thickness>
                <material type="bulk" density="680.0">Cardboard</material>
                <axialoffset method="top">0.2</axialoffset>
              </tubecoupler>
              <tubecoupler>
                <name>Coupler bare auto</name>
                <length>0.1</length>
                <radius>auto</radius>
                <thickness>0.0015</thickness>
                <material type="bulk" density="680.0">Cardboard</material>
                <axialoffset method="top">0.4</axialoffset>
              </tubecoupler>
              <centeringring>
                <name>Ring on mount</name>
                <length>0.005</length>
                <outerradius>auto</outerradius>
                <innerradius>auto</innerradius>
                <material type="bulk" density="680.0">Cardboard</material>
                <axialoffset method="top">0.7</axialoffset>
              </centeringring>
              <bulkhead>
                <name>Bulkhead</name>
                <length>0.003</length>
                <radius>auto</radius>
                <material type="bulk" density="680.0">Cardboard</material>
                <axialoffset method="top">0.05</axialoffset>
              </bulkhead>
            </subcomponents>
          </bodytube>
        </subcomponents>
      </stage>
    </subcomponents>
  </rocket>
</openrocket>
"""

TUBE_INNER = 0.05 - 0.0015      # the body tube's inner radius

# the axial methods OpenRocket writes: "bottom" measures the parent's
# rear end to the component's rear end, "middle" centres it, "top" and
# "absolute" measure the component's front
POSITION_ORK = """<openrocket version="22.02">
  <rocket>
    <subcomponents>
      <stage>
        <subcomponents>
          <nosecone>
            <name>Nose</name>
            <length>0.2</length>
            <shape>ogive</shape>
            <aftradius>0.05</aftradius>
            <thickness>0.002</thickness>
            <material type="bulk" density="1400.0">G10</material>
          </nosecone>
          <bodytube>
            <name>Tube</name>
            <length>1.0</length>
            <radius>0.05</radius>
            <thickness>0.0015</thickness>
            <material type="bulk" density="420.0">Cardboard</material>
            <subcomponents>
              <innertube>
                <name>Bottom</name>
                <length>0.1</length>
                <axialoffset method="bottom">0.05</axialoffset>
                <outerradius>0.04</outerradius>
                <thickness>0.001</thickness>
                <overridemass>0.1</overridemass>
                <material type="bulk" density="680.0">Cardboard</material>
              </innertube>
              <innertube>
                <name>Middle</name>
                <length>0.1</length>
                <axialoffset method="middle">0.2</axialoffset>
                <outerradius>0.04</outerradius>
                <thickness>0.001</thickness>
                <overridemass>0.1</overridemass>
                <material type="bulk" density="680.0">Cardboard</material>
              </innertube>
              <innertube>
                <name>Top</name>
                <length>0.1</length>
                <axialoffset method="top">0.3</axialoffset>
                <outerradius>0.04</outerradius>
                <thickness>0.001</thickness>
                <overridemass>0.1</overridemass>
                <material type="bulk" density="680.0">Cardboard</material>
              </innertube>
              <innertube>
                <name>Absolute</name>
                <length>0.1</length>
                <axialoffset method="absolute">0.75</axialoffset>
                <outerradius>0.04</outerradius>
                <thickness>0.001</thickness>
                <overridemass>0.1</overridemass>
                <material type="bulk" density="680.0">Cardboard</material>
              </innertube>
            </subcomponents>
          </bodytube>
        </subcomponents>
      </stage>
    </subcomponents>
  </rocket>
</openrocket>
"""


class TestAxialMethods(unittest.TestCase):
    """Where a component sits along the parent, per OpenRocket's
    AxialMethod (position/axialoffset with a method attribute)."""

    def setUp(self):
        self.items = _items(ss_aero_lib.load_ork_string(POSITION_ORK))

    def cg(self, name):
        # the overrides carry no CG, so each sits at its own mid-length
        return self.items[name].cg_m

    def test_bottom_counts_back_from_the_parents_rear(self):
        # tube 0.2..1.2: the 0.1 m part ends 0.05 m behind the tube's
        # rear (a coupler bridging into the next tube), so its centre
        # sits at the rear + 0.05 - 0.05
        self.assertAlmostEqual(self.cg("Bottom"),
                               0.2 + 0.05 + (1.0 - 0.1) + 0.05, places=6)

    def test_middle_centres_the_part_in_the_parent(self):
        # 0.2 m behind the tube's front, then centred in it
        self.assertAlmostEqual(self.cg("Middle"),
                               0.2 + 0.2 + (1.0 - 0.1) / 2 + 0.05, places=6)

    def test_top_counts_forward_from_the_parents_front(self):
        self.assertAlmostEqual(self.cg("Top"), 0.2 + 0.3 + 0.05, places=6)

    def test_absolute_ignores_the_parent(self):
        self.assertAlmostEqual(self.cg("Absolute"), 0.75 + 0.05, places=6)



# a body tube that is itself a motor mount (OpenRocket 24.12 writes
# <motormount> straight into the component)
SEAT_ORK = """<openrocket version="1.10" creator="OpenRocket 24.12">
  <rocket>
    <subcomponents>
      <stage>
        <subcomponents>
          <nosecone>
            <name>Nose</name>
            <length>0.2</length>
            <shape>ogive</shape>
            <aftradius>0.05</aftradius>
            <thickness>0.002</thickness>
            <material type="bulk" density="1400.0">G10</material>
          </nosecone>
          <bodytube>
            <name>Bay</name>
            <length>0.5</length>
            <radius>0.05</radius>
            <thickness>0.001</thickness>
            <material type="bulk" density="1780.0">Carbon</material>
            <motormount>
              <overhang>OVERHANG</overhang>
              <motor configid="active">
                <designation>Tank</designation>
                <diameter>0.05</diameter>
                <length>MOTORLENGTH</length>
              </motor>
            </motormount>
          </bodytube>
        </subcomponents>
      </stage>
    </subcomponents>
    <motorconfiguration configid="active" default="true">
      <stage number="0" active="true"/>
    </motorconfiguration>
  </rocket>
</openrocket>
"""


class TestMotorSeat(unittest.TestCase):
    """Where a motor sits in its mount: OpenRocket puts the motor's rear
    end at the mount's rear end plus the <overhang>, so a motor longer
    than the mount reaches forward past the mount's front. The one floor
    is the nose tip.
    """

    def centre(self, motor_length, overhang):
        """The motor's centre, in inches (the loader reports inches)."""
        ork = (SEAT_ORK.replace("MOTORLENGTH", str(motor_length))
               .replace("OVERHANG", str(overhang)))
        return ss_aero_lib.load_ork_string(ork).mounted_motors[0][1]

    def assert_centre_m(self, motor_length, overhang, expected_m):
        self.assertAlmostEqual(self.centre(motor_length, overhang),
                               expected_m / 0.0254, places=6)

    def test_overhang_pushes_the_motor_past_the_mounts_rear(self):
        # bay 0.2..0.7, a 0.4 m motor: 0.05 m of overhang out the back
        self.assert_centre_m(0.4, 0.05, 0.2 + 0.5 + 0.05 - 0.2)

    def test_a_motor_longer_than_its_mount_reaches_past_its_front(self):
        # 0.6 m motor in the 0.5 m bay: its rear end stays at 0.7 and it
        # reaches 0.1 m forward of the bay's front, into the nose
        self.assert_centre_m(0.6, 0.0, 0.2 + 0.5 - 0.3)

    def test_a_motor_never_starts_ahead_of_the_nose_tip(self):
        # 1.0 m motor would start 0.3 m before the tip: floored at the tip
        self.assert_centre_m(1.0, 0.0, 0.5)



class TestInnerStructure(unittest.TestCase):
    """Couplers, rings and bulkheads, whose radii OpenRocket writes as
    "auto" (= the parent's inner surface) or "auto <value>"."""

    def setUp(self):
        self.items = _items(ss_aero_lib.load_ork_string(COUPLER_ORK))

    def coupler_mass(self, radius):
        return (math.pi * (radius ** 2 - (radius - 0.0015) ** 2)
                * 0.1 * 680.0)

    def test_coupler_with_a_numbered_auto_radius(self):
        self.assertAlmostEqual(self.items["Coupler numbered"].mass_kg,
                               self.coupler_mass(0.0485), places=6)

    def test_coupler_with_a_bare_auto_radius_uses_the_parent_wall(self):
        self.assertAlmostEqual(self.items["Coupler bare auto"].mass_kg,
                               self.coupler_mass(TUBE_INNER), places=6)

    def test_coupler_cg_is_its_axial_offset(self):
        # 0.2 m nose + 0.4 m into the tube, then half its length
        self.assertAlmostEqual(self.items["Coupler bare auto"].cg_m,
                               0.65, places=6)

    def test_centering_ring_takes_the_bore_of_the_tube_it_centres(self):
        expected = (math.pi * (TUBE_INNER ** 2 - 0.02 ** 2) * 0.005 * 680.0)
        self.assertAlmostEqual(self.items["Ring on mount"].mass_kg,
                               expected, places=6)

    def test_bulkhead_with_auto_radius_is_a_disk_of_the_parent_bore(self):
        expected = math.pi * TUBE_INNER ** 2 * 0.003 * 680.0
        self.assertAlmostEqual(self.items["Bulkhead"].mass_kg, expected,
                               places=6)

    def test_nothing_is_silently_dropped(self):
        self.assertEqual(list(self.items),
                         ["Nose", "Tube", "Motor mount", "Coupler numbered",
                          "Coupler bare auto", "Ring on mount", "Bulkhead"])
        model = ss_aero_lib.load_ork_string(COUPLER_ORK)
        self.assertEqual(model.ork_warnings, [])

    def test_ring_without_an_inner_tube_is_a_disk_with_a_note(self):
        # drop the motor mount: nothing is left to size the ring's bore
        head, _, rest = COUPLER_ORK.partition("<innertube")
        _, _, tail = rest.partition("</innertube>")
        model = ss_aero_lib.load_ork_string(head + tail)
        ring = _items(model)["Ring on mount"]
        self.assertAlmostEqual(ring.mass_kg,
                               math.pi * TUBE_INNER ** 2 * 0.005 * 680.0,
                               places=6)
        self.assertTrue(any("auto inner radius with no inner tube" in warning
                            for warning in model.ork_warnings))


# OpenRocket 24.12 (format 1.10): mass overrides are elements, motors
# live in the component tree, parachutes carry canopy + line data
MODERN_ORK = """<openrocket version="1.10" creator="OpenRocket 24.12">
  <rocket>
    <subcomponents>
      <stage>
        <subcomponents>
          <nosecone>
            <name>Nose</name>
            <length>1.0</length>
            <shape>ogive</shape>
            <aftradius>0.05</aftradius>
            <thickness>0.002</thickness>
            <material type="bulk" density="1780.0">Carbon fiber</material>
          </nosecone>
          <bodytube>
            <name>Bay</name>
            <length>1.0</length>
            <radius>0.05</radius>
            <thickness>0.0015</thickness>
            <material type="bulk" density="1600.0">Cardboard</material>
            <subcomponents>
              <tubecoupler>
                <name>Weighed coupler</name>
                <length>0.1</length>
                <overridemass>0.988</overridemass>
                <overridesubcomponentsmass>false</overridesubcomponentsmass>
                <outerradius>auto</outerradius>
                <thickness>0.0</thickness>
                <material type="bulk" density="680.0">Cardboard</material>
              </tubecoupler>
              <innertube>
                <name>Cage</name>
                <length>0.39</length>
                <overridemass>0.0</overridemass>
                <outerradius>0.045</outerradius>
                <thickness>0.0</thickness>
                <material type="bulk" density="2700.0">Aluminum</material>
                <motormount>
                  <overhang>0.0</overhang>
                  <motor configid="active">
                    <designation>Z5K-Nitrogen</designation>
                    <diameter>0.1</diameter>
                    <length>0.3</length>
                  </motor>
                  <motor configid="empty">
                    <designation>Unused</designation>
                    <diameter>0.1</diameter>
                    <length>0.3</length>
                  </motor>
                </motormount>
              </innertube>
              <parachute>
                <name>Drogue</name>
                <packedlength>0.1</packedlength>
                <material type="surface" density="0.067">Ripstop</material>
                <diameter>1.52</diameter>
                <linecount>16</linecount>
                <linelength>1.52</linelength>
                <linematerial type="line" density="0.0018">Cord</linematerial>
              </parachute>
            </subcomponents>
          </bodytube>
        </subcomponents>
      </stage>
    </subcomponents>
    <motorconfiguration configid="active" default="true">
      <name>Z5000</name>
      <stage number="0" active="true" />
    </motorconfiguration>
    <motorconfiguration configid="empty">
      <name>Empty</name>
      <stage number="0" />
    </motorconfiguration>
  </rocket>
</openrocket>
"""


class TestOpenRocket24(unittest.TestCase):
    """The format OpenRocket 24.12 writes: <overridemass> elements,
    zero-wall shells, motors inside <motormount>, weighed parachutes."""

    def setUp(self):
        self.model = ss_aero_lib.load_ork_string(MODERN_ORK)
        self.items = _items(self.model)

    def test_overridemass_element_wins_over_geometry(self):
        # the coupler states no wall at all, so only the override counts
        self.assertAlmostEqual(self.items["Weighed coupler"].mass_kg, 0.988,
                               places=6)

    def test_declared_weightless_parts_raise_no_note(self):
        # <thickness>0.0</thickness> is a stated zero wall, not a
        # missing one: nothing is weighed and nothing is reported
        model = ss_aero_lib.load_ork_string(
            MODERN_ORK.replace("<overridemass>0.0</overridemass>", "", 1))
        self.assertNotIn("Cage", _items(model))
        self.assertEqual([warning for warning in model.ork_warnings
                          if "Cage" in warning], [])

    def test_zero_mass_override_is_still_listed(self):
        # an <overridemass> of 0 is a statement, not a gap in the file
        self.assertEqual(self.items["Cage"].mass_kg, 0.0)

    def test_parachute_weighs_its_canopy_and_lines(self):
        # the canopy is a flat disc of fabric, plus its suspension lines
        radius = 1.52 / 2.0
        canopy = math.pi * radius * radius * 0.067
        lines = 16 * 1.52 * 0.0018
        self.assertAlmostEqual(self.items["Drogue"].mass_kg, canopy + lines,
                               places=6)

    def test_motor_comes_from_the_component_tree(self):
        self.assertEqual([designation for designation, _centre
                          in self.model.mounted_motors], ["Z5K-Nitrogen"])
        # the cage ends at the bay's rear (1.0 + 1.0), so the 0.3 m
        # motor is centred 0.15 m forward of it
        self.assertAlmostEqual(self.model.mounted_motors[0][1],
                               1.85 * M_TO_IN, places=4)

    def test_other_motor_configurations_are_ignored(self):
        self.assertNotIn("Unused", [designation for designation, _centre
                                    in self.model.mounted_motors])

    def test_airframe_total(self):
        total = sum(item.mass_kg for item in self.model.mass_items)
        self.assertAlmostEqual(self.model.airframe_mass_lb, total * KG_TO_LB,
                               places=6)
