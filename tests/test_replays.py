"""Replay-runner tests (run-example.py).

The runner replays each subfolder of examples/ against its RASAero II
flight-sim reference CSV. The real reference data may not
be present in a checkout, so these tests drive the runner with a
synthetic example (self-generated reference, machine-precision
thresholds) plus the repo's own examples/ folder in discovery mode.
"""

import csv
import json
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
RUNNER = os.path.join(ROOT, "run-example.py")
EXAMPLES = os.path.join(ROOT, "examples")

# the RASAero II flight-sim export header
HEADER = ["Time (sec)", "Stage", "Stage Time (sec)", "Mach Number",
          "Angle of Attack (deg)", "CD", "CL", "Thrust (lb)",
          "Weight (lb)", "Drag (lb)", "Lift (lb)", "CG (in)", "CP (in)",
          "Stability Margin (cal)", "Accel (ft/sec^2)",
          "Accel-V (ft/sec^2)", "Accel-H (ft/sec^2)", "Velocity (ft/sec)",
          "Vel-V (ft/sec)", "Vel-H (ft/sec)", "Pitch Attitude (deg)",
          "Flight Path Angle (deg)", "Altitude (ft)", "Distance (ft)"]

DESIGN = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    "<RASAeroDocument>\n"
    "<FileVersion>RASAero II Version 1.0.6.0</FileVersion>\n"
    "<RocketDesign>\n"
    "<Surface>Smooth (Zero Roughness)</Surface>\n"
    "<NoseCone><Length>12</Length><Diameter>3</Diameter>"
    "<Shape>Tangent Ogive</Shape><BluntRadius>0</BluntRadius>"
    "<PowerLaw>0</PowerLaw></NoseCone>\n"
    "<BodyTube><Length>60</Length><Diameter>3</Diameter>"
    "<Location>12</Location><LaunchLugDiameter>0</LaunchLugDiameter>"
    "<LaunchShoeArea>0</LaunchShoeArea></BodyTube>\n"
    "</RocketDesign>\n"
    "</RASAeroDocument>\n"
)

# (t, mach, thrust, alt): AoA 2 deg everywhere, strictly increasing
# altitude (no descent phase)
STATES = [
    (0, 0.0, 200.0, 0.0),        # M=0 rest row: skipped by the runner
    (1, 0.8, 200.0, 1000.0),     # powered
    (2, 1.2, 100.0, 3000.0),     # powered
    (3, 1.5, 0.0, 6000.0),       # coast: power-off CD/CL
    (4, 0.9, 0.0, 9000.0),       # coast, transonic blend
]


def _write_example(folder, with_check=True, reference_aoa_lag_rows=0,
                   aoas=None):
    """A synthetic example: design + self-generated reference CSV
    (+ optional example.json with check settings)."""
    from ss_aero_lib import load_ras_string
    os.makedirs(folder)
    with open(os.path.join(folder, "single.CDX1"), "w") as fh:
        fh.write(DESIGN)
    model = load_ras_string(DESIGN)
    aoas = aoas or [2.0] * len(STATES)
    rows = []
    for i, (t, mach, thrust, alt) in enumerate(STATES):
        if mach <= 0.0:
            cd = cl = cp = 0.0
        else:
            alpha_index = max(0, i - reference_aoa_lag_rows)
            model.set_alpha(aoas[alpha_index])
            r = model.compute(mach, alt)
            power_on = thrust > 0.0
            cd = r.cd_power_on if power_on else r.cd_power_off
            cl = r.cl if power_on else r.cl_power_off
            cp = r.cp
        rows.append([t, "S", t, mach, aoas[i], cd, cl, thrust, 0, 0, 0, 0,
                     cp, 0, 0, 0, 0, 0, 0, 0, 0, 0, alt, 0])
    with open(os.path.join(folder, "single.CSV"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        w.writerows(rows)
    if with_check:
        with open(os.path.join(folder, "example.json"), "w") as fh:
            config = {
                "check": {
                    metric: {
                        "atol": 1e-9,
                        "rtol": 0,
                        "max_exceedances": 3,
                    }
                    for metric in ("cd", "cl", "cp")
                }
            }
            if reference_aoa_lag_rows:
                config["reference_aoa_lag_rows"] = reference_aoa_lag_rows
            json.dump(config, fh)


def _perturb_cd(path, count):
    """Perturb the first count compared CD rows in a reference CSV."""
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    perturbed = 0
    for row in rows[1:]:
        if float(row[3]) <= 0:
            continue
        row[5] = "%.7g" % (float(row[5]) + 1.0)
        perturbed += 1
        if perturbed == count:
            break
    with open(path, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)


def _run(args):
    env = dict(os.environ, PYTHONPATH=SRC)
    return subprocess.run([sys.executable, RUNNER, *args],
                          capture_output=True, text=True, env=env,
                          cwd=ROOT)


@unittest.skipUnless(os.path.isfile(RUNNER),
                     "run-example.py not present")
class TestReplayRunner(unittest.TestCase):

    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_check_passes_on_reference(self):
        """The replay reproduces its own reference exactly -> --check
        passes and the per-row output CSV is written."""
        folder = os.path.join(self.tmp.name, "synthetic")
        _write_example(folder, with_check=True)
        out = _run(["--check", folder])
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("check ok", out.stdout)
        self.assertTrue(os.path.isfile(
            os.path.join(folder, "synthetic_ssaerolib.csv")))

    def test_check_fails_without_settings(self):
        """A reference CSV without example.json check thresholds is a
        config error -> --check fails loudly."""
        folder = os.path.join(self.tmp.name, "synthetic")
        _write_example(folder, with_check=False)
        out = _run(["--check", folder])
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("CHECK FAILED", out.stdout)

    def test_check_allows_configured_anomalies(self):
        folder = os.path.join(self.tmp.name, "synthetic")
        _write_example(folder, with_check=True)
        _perturb_cd(os.path.join(folder, "single.CSV"), 1)
        out = _run(["--check", folder])
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("1/4 exceedances (max 3)", out.stdout)

    def test_regression_detection(self):
        """More out-of-tolerance rows than allowed make --check fail."""
        folder = os.path.join(self.tmp.name, "synthetic")
        _write_example(folder, with_check=True)
        _perturb_cd(os.path.join(folder, "single.CSV"), 4)
        out = _run(["--check", folder])
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("CD 4 exceedances > 3", out.stdout)

    def test_check_detects_uniform_bias(self):
        """A uniform shift fails even though it has no statistical outliers."""
        folder = os.path.join(self.tmp.name, "synthetic")
        _write_example(folder, with_check=True)
        path = os.path.join(folder, "single.CSV")
        with open(path, newline="") as fh:
            rows = list(csv.reader(fh))
        for row in rows[1:]:
            row[5] = "%.7g" % (float(row[5]) + 0.01)
        with open(path, "w", newline="") as fh:
            csv.writer(fh).writerows(rows)
        out = _run(["--check", folder])
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("CD 4 exceedances > 3", out.stdout)

    def test_reference_aoa_lag(self):
        """Aero calculations can use the prior reference AoA sample."""
        folder = os.path.join(self.tmp.name, "synthetic")
        aoas = [0.0, 0.0, 4.0, -2.0, 1.0]
        _write_example(folder, reference_aoa_lag_rows=1, aoas=aoas)
        out = _run(["--check", folder])
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("AoA lag: 1 reference row(s)", out.stdout)

    def test_descent_starts_at_apogee_plateau(self):
        """The descent convention begins at the row before altitude falls."""
        from ss_aero_lib import load_ras_string
        folder = os.path.join(self.tmp.name, "synthetic")
        _write_example(folder, with_check=True)
        path = os.path.join(folder, "single.CSV")
        with open(path, newline="") as fh:
            rows = list(csv.reader(fh))
        rows[3][22] = "2000"
        rows[4][22] = "2000"
        rows[5][22] = "1900"
        model = load_ras_string(DESIGN)
        for i, row in enumerate(rows[1:]):
            mach = float(row[3])
            if mach <= 0:
                continue
            descent = i >= 3
            alpha = (float(row[4]) / 57.29577951308232 if descent
                     else float(row[4]))
            model.set_alpha(alpha)
            result = model.compute(mach, float(row[22]))
            power_on = not descent and float(row[7]) > 0
            row[5] = str(result.cd_power_on if power_on else
                         result.cd_power_off)
            row[6] = str(result.cl if power_on else result.cl_power_off)
            row[12] = str(result.cp)
        with open(path, "w", newline="") as fh:
            csv.writer(fh).writerows(rows)
        out = _run(["--check", folder])
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("descent phase from t=3.0", out.stdout)

    @unittest.skipUnless(os.path.isdir(os.path.join(EXAMPLES, "single-stage")),
                         "examples/single-stage not present")
    def test_discovery_over_repo_examples(self):
        """No-arg mode: every subfolder of examples/ is discovered;
        folders without a reference CSV are skipped, exit 0."""
        out = _run([])
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("single-stage", out.stdout)


if __name__ == "__main__":
    unittest.main()
