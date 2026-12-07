"""Tests for ss_aero_lib.loader (.ras/.CDX1 document loader)."""

import os
import tempfile
import unittest


class TestLoader(unittest.TestCase):
    """Document -> model loader (.ras readers)."""

    def _doc(self, design_children, simulations=""):
        return (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            "<RASAeroDocument>\n"
            "<FileVersion>RASAero II Version 1.0.6.0</FileVersion>\n"
            "<RocketDesign>\n"
            "<Surface>Smooth (Zero Roughness)</Surface>\n"
            "<ModifiedBarrowman>False</ModifiedBarrowman>\n"
            "<Turbulence>False</Turbulence>\n"
            + design_children +
            "</RocketDesign>\n"
            + simulations +
            "</RASAeroDocument>\n"
        )

    def _reducer_xml(self):
        # the TestSupersonic reducer rocket as a .ras document
        # (BoatTail loads as kind "Reducer")
        return self._doc(
            "<NoseCone><Length>12</Length><Diameter>3</Diameter>"
            "<Shape>Tangent Ogive</Shape><BluntRadius>0</BluntRadius>"
            "<PowerLaw>0</PowerLaw></NoseCone>\n"
            "<BodyTube><Length>60</Length><Diameter>3</Diameter>"
            "<Location>12</Location><LaunchLugDiameter>0"
            "</LaunchLugDiameter><LaunchShoeArea>0</LaunchShoeArea>"
            "<RailGuideDiameter>0</RailGuideDiameter>"
            "<RailGuideHeight>0</RailGuideHeight></BodyTube>\n"
            "<BoatTail><Length>4</Length><Diameter>3</Diameter>"
            "<RearDiameter>2.4</RearDiameter><Location>72</Location>"
            "</BoatTail>\n",
            simulations=(
                "<SimulationList><Simulation>"
                "<SustainerNozzleDiameter>2.4</SustainerNozzleDiameter>"
                "</Simulation></SimulationList>\n"),
        )

    def test_parts_and_options(self):
        from ss_aero_lib import load_ras_string
        m = load_ras_string(self._reducer_xml())
        self.assertEqual([p.kind for p in m.parts],
                         ["NoseCone", "BodyTube", "Reducer"])
        nose, tube, tail = m.parts
        self.assertEqual((nose.length, nose.dia_front, nose.dia_rear),
                         (12.0, 3.0, 0.0))
        self.assertEqual(nose.nose_shape, "Tangent Ogive")
        self.assertEqual((tube.x_station, tube.length,
                          tube.dia_front, tube.dia_rear),
                         (12.0, 60.0, 3.0, 3.0))
        self.assertEqual((tail.x_station, tail.length,
                          tail.dia_front, tail.dia_rear),
                         (72.0, 4.0, 3.0, 2.4))
        # options (defaults here: Surface smooth, no barrowman)
        self.assertEqual(m.roughness, 0.0)
        self.assertFalse(m.viscous_crossflow)
        self.assertFalse(m.forced_turbulent)
        # a2 = SustainerNozzleDiameter (base-drag scale dia)
        self.assertEqual(m.boattail_rear_dia, 2.4)
        # smoke: all three regimes run on the loaded model
        for mach in (0.5, 0.95, 1.5):
            r = m.compute(mach)
            self.assertGreater(r.cd, 0.0, mach)

    def test_options_wiring(self):
        from ss_aero_lib import load_ras_string
        xml = self._reducer_xml().replace(
            "<Surface>Smooth (Zero Roughness)</Surface>",
            "<Surface>Smooth Paint</Surface>").replace(
            "<ModifiedBarrowman>False</ModifiedBarrowman>",
            "<ModifiedBarrowman>True</ModifiedBarrowman>").replace(
            "<Turbulence>False</Turbulence>",
            "<Turbulence>True</Turbulence>")
        m = load_ras_string(xml)
        self.assertEqual(m.roughness, 0.00025)   # combo table
        self.assertTrue(m.viscous_crossflow)
        self.assertTrue(m.forced_turbulent)

    def test_numeric_equivalence(self):
        # loaded model == the hand-built TestSupersonic reducer rocket
        from ss_aero_lib import load_ras_string
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import Part
        loaded = load_ras_string(self._reducer_xml())
        hand = RocketModel([
            Part(kind="NoseCone", length=12, dia_front=3.0, dia_rear=0.0,
                 nose_shape="Tangent Ogive"),
            Part(kind="BodyTube", x_station=12, length=60, dia_front=3.0,
                 dia_rear=3.0),
            Part(kind="Reducer", x_station=72, length=4, dia_front=3.0,
                 dia_rear=2.4),
        ])
        for mach in (0.5, 0.95, 1.5):
            loaded.set_alpha(2.0)
            hand.set_alpha(2.0)
            rl = loaded.compute(mach)
            rh = hand.compute(mach)
            for attr in ("cd", "cn", "cp", "cd_power_off", "cd_power_on",
                         "ca_power_off", "ca_power_on", "cl", "re"):
                self.assertAlmostEqual(getattr(rl, attr),
                                       getattr(rh, attr), places=9,
                                       msg="%s at M %s" % (attr, mach))

    def test_fin_loading(self):
        from ss_aero_lib import load_ras_string
        # 4 Double-Wedge fins, rect 6x6, span 3, at x=42:
        # Location is measured from the AFT end of the parent tube
        # (tube ends at 72), so Location 30 -> x = 72 - 30 = 42
        xml = self._doc(
            "<NoseCone><Length>12</Length><Diameter>3</Diameter>"
            "<Shape>Tangent Ogive</Shape></NoseCone>\n"
            "<BodyTube><Length>60</Length><Diameter>3</Diameter>"
            "<Location>12</Location>"
            "<Fin><Count>4</Count><Chord>6</Chord><TipChord>6</TipChord>"
            "<Span>3</Span><SweepDistance>0.01</SweepDistance>"
            "<Thickness>0.25</Thickness><LERadius>0</LERadius>"
            "<Location>30</Location><AirfoilSection>Double Wedge"
            "</AirfoilSection><FX1>1.5</FX1><FX3>1.5</FX3></Fin>"
            "</BodyTube>\n")
        m = load_ras_string(xml)
        fins = [p for p in m.parts if p.kind == "Fins"]
        self.assertEqual(len(fins), 1)
        f = fins[0].fins
        self.assertEqual(fins[0].x_station, 42.0)
        self.assertEqual((f.count, f.root_chord, f.tip_chord, f.span),
                         (4, 6.0, 6.0, 3.0))
        self.assertEqual(f.sweep_dist, 0.01)
        self.assertEqual((f.thickness, f.fx1, f.fx3, f.le_radius),
                         (0.25, 1.5, 1.5, 0.0))
        self.assertEqual(f.cross_section, "Double Wedge")
        # LE/TE dias are never written to XML; the loader replicates
        # the fin dia pass -> l = m = tube diameter
        self.assertEqual((fins[0].dia_rear, fins[0].dia_front), (3.0, 3.0))
        # fin x from the aft end: identical numbers to the hand-built
        # finned rocket at M 1.5
        from ss_aero_lib.aero import RocketModel
        from ss_aero_lib.parts import FinSet, Part
        hand = RocketModel([
            Part(kind="NoseCone", length=12, dia_front=3.0, dia_rear=0.0,
                 nose_shape="Tangent Ogive"),
            Part(kind="BodyTube", x_station=12, length=60, dia_front=3.0,
                 dia_rear=3.0),
            Part(kind="Fins", x_station=42.0, length=6.0,
                 dia_rear=3.0, dia_front=3.0,
                 fins=FinSet(count=4, root_chord=6.0, tip_chord=6.0,
                             sweep_dist=0.01, span=3.0,
                             cross_section="Double Wedge",
                             fx1=1.5, fx3=1.5, thickness=0.25)),
        ])
        for mm in (m, hand):
            mm.set_alpha(2.0)
        self.assertAlmostEqual(m.compute(1.5).cd, hand.compute(1.5).cd,
                               places=9)

    def test_fin_sweep_zero_clamp(self):
        from ss_aero_lib import load_ras_string
        xml = self._doc(
            "<NoseCone><Length>12</Length><Diameter>3</Diameter>"
            "<Shape>Tangent Ogive</Shape></NoseCone>\n"
            "<BodyTube><Length>60</Length><Diameter>3</Diameter>"
            "<Location>12</Location>"
            "<Fin><Count>4</Count><Chord>6</Chord><TipChord>6</TipChord>"
            "<Span>3</Span><SweepDistance>0</SweepDistance>"
            "<Thickness>0.25</Thickness><Location>30</Location>"
            "<AirfoilSection>Double Wedge</AirfoilSection>"
            "<FX1>1.5</FX1><FX3>1.5</FX3></Fin></BodyTube>\n")
        m = load_ras_string(xml)
        # sweep 0 clamps to 0.01
        self.assertEqual(
            [p.fins.sweep_dist for p in m.parts if p.kind == "Fins"],
            [0.01])

    def test_boattail_fin_dias(self):
        from ss_aero_lib import load_ras_string
        # BoatTail branch: num6 = (front-rear)/len,
        # num7 = len - fin.location, num8 = root + num7;
        # l = front - num6*num7, m = front - num6*num8
        xml = self._doc(
            "<NoseCone><Length>12</Length><Diameter>3</Diameter>"
            "<Shape>Tangent Ogive</Shape></NoseCone>\n"
            "<BodyTube><Length>60</Length><Diameter>3</Diameter>"
            "<Location>12</Location></BodyTube>\n"
            "<BoatTail><Length>4</Length><Diameter>3</Diameter>"
            "<RearDiameter>2.4</RearDiameter><Location>72</Location>"
            "<Fin><Count>4</Count><Chord>6</Chord><TipChord>6</TipChord>"
            "<Span>3</Span><SweepDistance>0.01</SweepDistance>"
            "<Thickness>0.25</Thickness><Location>0</Location>"
            "<AirfoilSection>Double Wedge</AirfoilSection>"
            "<FX1>1.5</FX1><FX3>1.5</FX3></Fin></BoatTail>\n")
        m = load_ras_string(xml)
        fins = [p for p in m.parts if p.kind == "Fins"]
        self.assertEqual(len(fins), 1)
        # fin x = num + length - location (BoatTail only)
        self.assertEqual(fins[0].x_station, 76.0)
        # num6 = 0.15, num7 = 4, num8 = 10 ->
        # l = 3 - 0.6 = 2.4, m = 3 - 1.5 = 1.5
        self.assertAlmostEqual(fins[0].dia_rear, 2.4, places=9)
        self.assertAlmostEqual(fins[0].dia_front, 1.5, places=9)
        # tapered-body fin path: eff_dia/ah set by preprocessing
        m.set_alpha(2.0)
        m.compute(0.5)
        self.assertGreater(fins[0].fins.eff_dia, 0.0)
        self.assertGreater(fins[0].fins.ah, 0.0)
        self.assertGreater(m.compute(1.5).cd, 0.0)

    def test_tube_fin_overhang(self):
        from ss_aero_lib import load_ras_string
        # BodyTube branch with Overhang > 0: the TE
        # dia comes from the first BoatTail found scanning past the
        # tube (num4 = (front-rear)/len; te = front - num4*overhang)
        xml = self._doc(
            "<NoseCone><Length>12</Length><Diameter>3</Diameter>"
            "<Shape>Tangent Ogive</Shape></NoseCone>\n"
            "<BodyTube><Length>60</Length><Diameter>3</Diameter>"
            "<Location>12</Location><Overhang>2</Overhang>"
            "<Fin><Count>4</Count><Chord>6</Chord><TipChord>6</TipChord>"
            "<Span>3</Span><SweepDistance>0.01</SweepDistance>"
            "<Thickness>0.25</Thickness><Location>30</Location>"
            "<AirfoilSection>Double Wedge</AirfoilSection>"
            "<FX1>1.5</FX1><FX3>1.5</FX3></Fin></BodyTube>\n"
            "<BoatTail><Length>4</Length><Diameter>3</Diameter>"
            "<RearDiameter>2.4</RearDiameter><Location>72</Location>"
            "</BoatTail>\n")
        m = load_ras_string(xml)
        fins = [p for p in m.parts if p.kind == "Fins"]
        self.assertEqual(len(fins), 1)
        # le = tube dia 3.0; te = 3 - 0.15*2 = 2.7
        self.assertEqual((fins[0].dia_rear, fins[0].dia_front),
                         (3.0, 2.7))
        # Overhang itself is never an aero part (drawing-only in a6)
        self.assertNotIn("Overhang", [p.kind for p in m.parts])

    def test_transition_kinds(self):
        from ss_aero_lib import load_ras_string
        nose = ("<NoseCone><Length>12</Length><Diameter>3</Diameter>"
                "<Shape>Tangent Ogive</Shape></NoseCone>\n")
        # front < rear -> Expansion
        m = load_ras_string(self._doc(
            nose +
            "<Transition><Length>4</Length><Diameter>3</Diameter>"
            "<FrontDiameter>2.4</FrontDiameter><Location>12</Location>"
            "</Transition>\n"))
        self.assertEqual(m.parts[-1].kind, "Expansion")
        self.assertEqual((m.parts[-1].dia_front, m.parts[-1].dia_rear),
                         (2.4, 3.0))
        # front >= rear -> Reducer
        m = load_ras_string(self._doc(
            nose +
            "<Transition><Length>4</Length><Diameter>2.4</Diameter>"
            "<FrontDiameter>3</FrontDiameter><Location>12</Location>"
            "</Transition>\n"))
        self.assertEqual(m.parts[-1].kind, "Reducer")
        # writer quirk: FrontDiameter is never written, so front
        # loads as 0 -> always the Expansion branch
        m = load_ras_string(self._doc(
            nose +
            "<Transition><Length>4</Length><Diameter>3</Diameter>"
            "<Location>12</Location></Transition>\n"))
        self.assertEqual(m.parts[-1].kind, "Expansion")
        self.assertEqual(m.parts[-1].dia_front, 0.0)

    def test_fincan(self):
        from ss_aero_lib import load_ras_string
        xml = self._doc(
            "<NoseCone><Length>12</Length><Diameter>3</Diameter>"
            "<Shape>Tangent Ogive</Shape></NoseCone>\n"
            "<BodyTube><Length>60</Length><Diameter>3</Diameter>"
            "<Location>12</Location></BodyTube>\n"
            "<FinCan><Length>6</Length><Diameter>3</Diameter>"
            "<InsideDiameter>2.4</InsideDiameter>"
            "<ShoulderLength>1</ShoulderLength><Location>72</Location>"
            "<Fin><Count>4</Count><Chord>6</Chord><TipChord>6</TipChord>"
            "<Span>3</Span><SweepDistance>0.01</SweepDistance>"
            "<Thickness>0.25</Thickness><Location>6</Location>"
            "<AirfoilSection>Double Wedge</AirfoilSection>"
            "<FX1>1.5</FX1><FX3>1.5</FX3></Fin></FinCan>\n")
        m = load_ras_string(xml)
        kinds = [p.kind for p in m.parts]
        self.assertEqual(kinds,
                         ["NoseCone", "BodyTube", "Expansion", "BodyTube",
                          "Fins"])
        # 5-arg adder: the last BodyTube (index >= 1) is shortened by
        # (length + shoulder) = 7
        self.assertEqual(m.parts[1].length, 53.0)
        exp, can, fins = m.parts[2], m.parts[3], m.parts[4]
        self.assertEqual((exp.x_station, exp.length,
                          exp.dia_front, exp.dia_rear),
                         (65.0, 1.0, 2.4, 3.0))
        self.assertEqual((can.x_station, can.length), (66.0, 6.0))
        # fin x = num - location (num stays 72: FinCan does not
        # advance the running length)
        self.assertEqual(fins.x_station, 66.0)
        # FinCan branch: l = m = FinCan diameter
        self.assertEqual((fins.dia_rear, fins.dia_front), (3.0, 3.0))
        r = m.compute(1.5)
        self.assertGreater(r.cd, 0.0)

    def test_protuberances(self):
        from ss_aero_lib import load_ras_string
        xml = self._doc(
            "<NoseCone><Length>12</Length><Diameter>3</Diameter>"
            "<Shape>Tangent Ogive</Shape></NoseCone>\n"
            "<BodyTube><Length>60</Length><Diameter>3</Diameter>"
            "<Location>12</Location><LaunchLugDiameter>1.1"
            "</LaunchLugDiameter><LaunchShoeArea>2.5</LaunchShoeArea>"
            "<RailGuideDiameter>0.5</RailGuideDiameter>"
            "<RailGuideHeight>1.0</RailGuideHeight>"
            "<Protuberance><StreamlinedNoBaseDrag>1.5"
            "</StreamlinedNoBaseDrag><StreamlinedWithBaseDrag>0.8"
            "</StreamlinedWithBaseDrag><InclinedPlate1Angle>10"
            "</InclinedPlate1Angle>"
            "<InclinedPlate1FrontalArea>2</InclinedPlate1FrontalArea>"
            "<InclinedPlate2Angle>20</InclinedPlate2Angle>"
            "<InclinedPlate2FrontalArea>3</InclinedPlate2FrontalArea>"
            "</Protuberance></BodyTube>\n")
        m = load_ras_string(xml)
        self.assertEqual([p.kind for p in m.parts],
                         ["NoseCone", "BodyTube", "LaunchLug",
                          "LaunchShoe", "RailGuide",
                          "Streamlined_No_Base_Drag",
                          "Streamlined_With_Base_Drag",
                          "Plate", "Plate"])
        lug, shoe, rail, s4, s5, p1, p2 = m.parts[2:]
        self.assertEqual(lug.dia_front, 1.1)
        self.assertEqual(shoe.area, 2.5)
        self.assertEqual((rail.width, rail.height), (0.5, 1.0))
        self.assertEqual((s4.area_a4, s5.area_a5), (1.5, 0.8))
        self.assertEqual((p1.angle_deg, p1.area), (10.0, 2.0))
        self.assertEqual((p2.angle_deg, p2.area), (20.0, 3.0))
        # a4/a5 are load-time fields: they survive reset() across
        # computes (the reset loops never touch them)
        m.set_alpha(2.0)
        m.compute(0.5)
        m.compute(1.5)
        self.assertEqual(s4.area_a4, 1.5)
        self.assertEqual(s5.area_a5, 0.8)
        self.assertGreater(m.compute(0.5).cd, 0.0)

    def test_stage_split_and_nozzle_gating(self):
        from ss_aero_lib import load_ras_string
        xml = self._doc(
            "<NoseCone><Length>12</Length><Diameter>3</Diameter>"
            "<Shape>Tangent Ogive</Shape></NoseCone>\n"
            "<BodyTube><Length>60</Length><Diameter>3</Diameter>"
            "<Location>12</Location></BodyTube>\n"
            "<Booster><Length>30</Length><Diameter>3</Diameter>"
            "<InsideDiameter>2.4</InsideDiameter>"
            "<ShoulderLength>2</ShoulderLength><Location>72</Location>"
            "<LaunchShoeArea>0</LaunchShoeArea></Booster>\n",
            simulations=(
                "<SimulationList><Simulation>"
                "<SustainerNozzleDiameter>2.4</SustainerNozzleDiameter>"
                "<Booster1NozzleDiameter>1.2</Booster1NozzleDiameter>"
                "</Simulation></SimulationList>\n"),
        )
        # stage 0 = parts before the first Booster
        m0 = load_ras_string(xml, stage=0)
        self.assertEqual([p.kind for p in m0.parts],
                         ["NoseCone", "BodyTube"])
        self.assertEqual(m0.boattail_rear_dia, 2.4)
        # stage 1 = the FULL design (sustainer + Booster): the clone
        # taken at the Booster holds every part, so the model is nose +
        # tube + shoulder Expansion + booster tube + an UNCONDITIONAL
        # count-0 Fins part (last)
        m1 = load_ras_string(xml, stage=1)
        self.assertEqual([p.kind for p in m1.parts],
                         ["NoseCone", "BodyTube", "Expansion", "BodyTube",
                          "Fins"])
        exp, tube, fins = m1.parts[2], m1.parts[3], m1.parts[4]
        self.assertEqual((exp.x_station, exp.length,
                          exp.dia_front, exp.dia_rear),
                         (72.0, 2.0, 2.4, 3.0))
        self.assertEqual((tube.x_station, tube.length), (74.0, 30.0))
        self.assertEqual(fins.fins.count, 0)
        # nozzle wiring: the 1st "B" stage <-
        # Booster1NozzleDiameter with NO Booster-count gating
        self.assertEqual(m1.boattail_rear_dia, 1.2)
        self.assertGreater(m1.compute(1.5).cd, 0.0)
        # out of range
        with self.assertRaises(ValueError):
            load_ras_string(xml, stage=2)

    def test_mach_alt_table(self):
        from ss_aero_lib import load_ras_string
        xml = self._doc(
            "<NoseCone><Length>12</Length><Diameter>3</Diameter>"
            "<Shape>Tangent Ogive</Shape></NoseCone>\n"
            "<BodyTube><Length>60</Length><Diameter>3</Diameter>"
            "<Location>12</Location></BodyTube>\n")
        xml = xml.replace(
            "</RocketDesign>\n",
            "</RocketDesign>\n<MachAlt><Item>0.05, 0</Item>"
            "<Item>0.1, 1000</Item><Item>0.3, 2500</Item></MachAlt>\n")
        m = load_ras_string(xml)
        self.assertEqual(m.mach_alt_table,
                         [(0.05, 0.0), (0.1, 1000.0), (0.3, 2500.0)])

    def test_value_parser(self):
        from ss_aero_lib.loader import _bool, _val
        # a6.a(string): locale ',' -> '.', Conversion.Val prefix parse
        self.assertEqual(_val("1,5"), 1.5)
        self.assertEqual(_val(" 2.75xyz"), 2.75)
        self.assertEqual(_val(None), 0.0)
        self.assertEqual(_val(""), 0.0)
        self.assertEqual(_val("-3"), -3.0)
        self.assertTrue(_bool("True"))
        self.assertTrue(_bool("true"))
        self.assertFalse(_bool("False"))
        self.assertTrue(_bool("1"))
        self.assertFalse(_bool("0"))
        self.assertFalse(_bool(None))

    def test_launch_site_wiring(self):
        from ss_aero_lib.loader import load_ras_string
        doc = self._reducer_xml().replace(
            "</RASAeroDocument>",
            "<LaunchSite><Altitude>5000</Altitude><Pressure>0</Pressure>"
            "<Temperature>74</Temperature></LaunchSite>"
            "</RASAeroDocument>")
        # default: standard day (the validated reference behavior)
        m_default = load_ras_string(doc)
        self.assertEqual((m_default.atmos.t_off, m_default.atmos.d_off,
                          m_default.atmos.p_off), (0.0, 0.0, 0.0))
        # opt-in: the site setters, wired from the document
        m = load_ras_string(doc, launch_site=True)
        self.assertAlmostEqual(m.atmos.temp, 74.0 + 459.69, places=9)
        self.assertAlmostEqual(m.atmos.elev, 5000.0, places=9)
        self.assertEqual(m.atmos.p_off, 5000.0)   # pressure 0 -> std
        # temperature offset from the ab.c(float) linearized form
        self.assertAlmostEqual(
            m.atmos.t_off, (533.69 / 518.69 - 1.0) * -144000.0, places=6)
        rho = 1.0 / (1716.4829 * m.atmos.temp / (m.atmos.pressure * 144.0))
        self.assertAlmostEqual(m.atmos.d_off,
                               (rho / 0.002378 - 1.0) * -40000.0,
                               places=6)

    def test_launch_site_pressure_inhg(self):
        from ss_aero_lib.loader import load_ras_string
        doc = self._reducer_xml().replace(
            "</RASAeroDocument>",
            "<LaunchSite><Altitude>0</Altitude><Pressure>29.92</Pressure>"
            "<Temperature>59</Temperature></LaunchSite>"
            "</RASAeroDocument>")
        m = load_ras_string(doc, launch_site=True)
        # in-Hg with the 0.49117 factor
        self.assertAlmostEqual(m.atmos.pressure, 29.92 * 0.49117,
                               delta=0.001)
        self.assertAlmostEqual(m.atmos.t_off, 0.0, places=6)  # 59 F std


ORK_DOC = """<openrocket version="1.10">
  <rocket>
    <subcomponents>
      <stage>
        <name>Sustainer</name>
        <subcomponents>
          <nosecone>
            <length>0.2</length>
            <shape>ogive</shape>
            <aftradius>0.05</aftradius>
          </nosecone>
          <bodytube>
            <length>1.0</length>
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
        </subcomponents>
      </stage>
    </subcomponents>
  </rocket>
</openrocket>
"""


class TestLoadDesign(unittest.TestCase):
    """ss_aero_lib.load_design: format sniffing + consumer overrides."""

    _doc = TestLoader._doc
    _reducer_xml = TestLoader._reducer_xml

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _write_ork(self, name):
        import zipfile
        path = os.path.join(self.tmp.name, name)
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("rocket.ork", ORK_DOC)
        return path

    def test_sniffing(self):
        from ss_aero_lib import load_design
        ork = self._write_ork("rocket.ork")
        self.assertEqual([p.kind for p in load_design(ork).parts],
                         ["NoseCone", "BodyTube", "Reducer", "Fins"])
        ras = os.path.join(self.tmp.name, "rocket.cdx1")
        with open(ras, "w") as fh:
            fh.write(self._reducer_xml())
        self.assertEqual([p.kind for p in load_design(ras).parts],
                         ["NoseCone", "BodyTube", "Reducer"])

    def test_nozzle_override_both_formats(self):
        from ss_aero_lib import load_design
        ras = os.path.join(self.tmp.name, "rocket.cdx1")
        with open(ras, "w") as fh:
            fh.write(self._reducer_xml())    # wires 2.4 from Simulation
        m = load_design(ras)
        self.assertAlmostEqual(m.boattail_rear_dia, 2.4, places=9)
        m = load_design(ras, nozzle_exit_dia=1.5)   # consumer override
        self.assertAlmostEqual(m.boattail_rear_dia, 1.5, places=9)
        ork = self._write_ork("rocket.ork")
        self.assertIsNone(load_design(ork).boattail_rear_dia)
        self.assertAlmostEqual(
            load_design(ork, nozzle_exit_dia=1.5).boattail_rear_dia,
            1.5, places=9)

    def test_launch_site_ras_only(self):
        from ss_aero_lib import load_design
        doc = self._reducer_xml().replace(
            "</RASAeroDocument>",
            "<LaunchSite><Altitude>5000</Altitude><Pressure>0</Pressure>"
            "<Temperature>74</Temperature></LaunchSite>"
            "</RASAeroDocument>")
        ras = os.path.join(self.tmp.name, "rocket.cdx1")
        with open(ras, "w") as fh:
            fh.write(doc)
        self.assertAlmostEqual(
            load_design(ras, launch_site=True).atmos.p_off, 5000.0,
            places=9)
        # an .ork has no launch-site data: the flag is ignored
        ork = self._write_ork("rocket.ork")
        self.assertEqual(
            load_design(ork, launch_site=True).atmos.p_off, 0.0)
