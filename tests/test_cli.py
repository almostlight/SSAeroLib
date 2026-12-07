"""End-to-end tests for the rasaero-validate console front end:
the CLI sniffs the design format and compares a self-generated
reference table (all errors zero -> exit 0)."""

import csv
import os
import tempfile
import unittest
import zipfile

HEADER = ["Mach", "Alpha", "CD", "RE", "CA Power Off", "CA Power On",
          "CL", "CD Power Off", "CD Power On", "CN", "CP",
          "CN Potential", "CN Viscous", "CN Alpha (0 to 4)",
          "CP (0 to 4)"]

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
        </subcomponents>
      </stage>
    </subcomponents>
  </rocket>
</openrocket>
"""

RAS_DOC = """<RASAeroDocument>
  <RocketDesign>
    <Surface>Smooth (Zero Roughness)</Surface>
    <NoseCone><Length>12</Length><Diameter>3</Diameter>
      <Shape>Tangent Ogive</Shape><BluntRadius>0</BluntRadius>
      <PowerLaw>0</PowerLaw></NoseCone>
    <BodyTube><Length>60</Length><Diameter>3</Diameter>
      <Location>12</Location><LaunchLugDiameter>0</LaunchLugDiameter>
      <LaunchShoeArea>0</LaunchShoeArea></BodyTube>
  </RocketDesign>
</RASAeroDocument>
"""


def _write_reference(path, model):
    rows = []
    for mach in (0.5, 1.5):
        model.set_alpha(2.0)
        r = model.compute(mach)
        rows.append([mach, 2.0, r.cd, r.re, r.ca_power_off,
                     r.ca_power_on, r.cl, r.cd_power_off,
                     r.cd_power_on, r.cn, r.cp, r.cn_potential,
                     r.cn_viscous, r.cn_alpha_0_4, r.cp_0_4])
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        for row in rows:
            w.writerow(row)


class TestCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _run(self, design_path):
        from ss_aero_lib import load_design
        from ss_aero_lib.cli import main
        ref = os.path.join(self.tmp.name, "reference.csv")
        _write_reference(ref, load_design(design_path))
        return main(["rasaero-validate", ref, design_path])

    def test_ork_zip_sniffed(self):
        path = os.path.join(self.tmp.name, "rocket.ork")
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("rocket.ork", ORK_DOC)
        self.assertEqual(self._run(path), 0)

    def test_ras_sniffed(self):
        path = os.path.join(self.tmp.name, "rocket.cdx1")
        with open(path, "w") as fh:
            fh.write(RAS_DOC)
        self.assertEqual(self._run(path), 0)
