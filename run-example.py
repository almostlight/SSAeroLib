"""Run SSAeroLib on every example design at each state point of its
RASAero II flight-sim reference CSV and compare CD / CL / CP.

Usage:
  python run-example.py                  # every example in ./examples/*
  python run-example.py single-stage      # one example (folder name or path)
  python run-example.py --check [...]    # exit 1 outside the validated
                                         # envelope (CI runs this)

An example is a subfolder of ./examples containing:
  - a design file (.ras/.CDX1 or .ork; auto-detected, or named in
    example.json as "design")
  - a reference CSV: a RASAero II flight simulation export
    (auto-detected as the folder's *.csv excluding the
    <example>_ssaerolib.csv output; or named in example.json as
    "reference")
  - an optional example.json:
      {"design": "...", "reference": "...",
       "descent_alpha_radians": true,      # default true, see below
       "reference_aoa_lag_rows": 1,
       "check": {
         "cd": {"atol": 0.00175, "rtol": 0, "max_exceedances": 3},
         "cl": {"atol": 0.0003, "rtol": 0, "max_exceedances": 3},
         "cp": {"atol": 0.0001, "rtol": 0.00005, "max_exceedances": 3}}}

Per example the runner:
  - loads the design with ss_aero_lib.load_design (format sniffed); the
    CSV Stage column picks the model per row ("S" -> stage 0,
    "B" -> stage 1)
  - replays every row: set_alpha(AoA) + compute(mach, altitude);
    optionally lags AoA by a configured number of CSV rows to align
    it with the reference calculation state. Descent starts at the
    apogee row (the row before altitude first falls); descent AoA is
    fed as AoA/57.29578 to match the reference export's descent AoA
    values (opt out with "descent_alpha_radians": false)
  - compares CD/CL/CP per row: power-off CD/CL on the descent and on
    unpowered rows, power-on otherwise (the thrust column decides)
  - writes <example>/<name>_ssaerolib.csv with per-row values + deltas
    and prints worst/mean errors per column and power bucket
  - with --check: each metric uses a per-row tolerance of
    atol + rtol * abs(reference); the check fails when the number of
    rows outside tolerance exceeds max_exceedances. A reference CSV
    without check settings fails loudly; a folder without a reference
    CSV is skipped (not a replay example yet).

Known reference artifacts (NOT SSAeroLib errors): the reference can
report aerodynamic values from the prior AoA sample while reporting
the current Mach/altitude. Use "reference_aoa_lag_rows" when the CSV
cadence matches the sim sub-step; the skin-friction Re clamp hides
state lag above Re ~ 7e7.
"""

import csv
import json
import math
import os
import sys

from ss_aero_lib import load_design

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES_ROOT = os.path.join(HERE, "examples")

RAD_2 = 57.29577951308232        # degrees per radian (descent-phase AoA)

# RASAero II flight-sim export column names
COLUMNS = {
    "t": "Time (sec)",
    "stage": "Stage",
    "mach": "Mach Number",
    "aoa": "Angle of Attack (deg)",
    "cd": "CD",
    "cl": "CL",
    "thrust": "Thrust (lb)",
    "cp": "CP (in)",
    "alt": "Altitude (ft)",
}

# CSV Stage column -> design stage index (RASAero II convention:
# "S" = sustainer alone, "B" = full rocket with the first booster)
STAGE_MODEL = {"S": 0, "B": 1}

DESIGN_EXTS = (".ork", ".cdx1", ".ras")


def _config(folder):
    """example.json, when present."""
    path = os.path.join(folder, "example.json")
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _find_design(folder, cfg):
    """The design file: cfg override, else the folder's single
    .ork/.cdx1/.ras file."""
    name = cfg.get("design")
    if name:
        return os.path.join(folder, name)
    found = [f for f in sorted(os.listdir(folder))
             if f.lower().endswith(DESIGN_EXTS)]
    if len(found) == 1:
        return os.path.join(folder, found[0])
    if not found:
        return None
    raise SystemExit("ERROR: multiple design files in %s (%s); pick one "
                     "with example.json \"design\"" % (folder, ", ".join(found)))


def _find_reference(folder, cfg, out_name):
    """The reference CSV: cfg override, else the folder's *.csv
    excluding the output file."""
    name = cfg.get("reference")
    if name:
        return os.path.join(folder, name)
    found = [f for f in sorted(os.listdir(folder))
             if f.lower().endswith(".csv") and f != out_name]
    if not found:
        return None
    if len(found) == 1:
        return os.path.join(folder, found[0])
    raise SystemExit("ERROR: multiple reference CSVs in %s (%s); pick one "
                     "with example.json \"reference\""
                     % (folder, ", ".join(found)))


def _read_reference(path):
    """(column index map, data rows) from a RASAero II export."""
    with open(path, newline="") as fh:
        rows = [r for r in csv.reader(fh) if r and r[0].strip()]
    if not rows:
        raise SystemExit("ERROR: empty reference %s" % path)
    header, data = rows[0], rows[1:]
    index = {}
    for key, name in COLUMNS.items():
        if name not in header:
            raise SystemExit("ERROR: %s has no \"%s\" column (a RASAero II "
                             "flight-sim export is expected)" % (path, name))
        index[key] = header.index(name)
    return index, data


def run_example(folder, check=False):
    """Replay one example folder. Returns 0 (ok / skipped), 1 (check
    failure or config error) or None (no reference CSV -> skip)."""
    name = os.path.basename(os.path.normpath(folder))
    cfg = _config(folder)
    design = _find_design(folder, cfg)
    if design is None:
        print("\n== %s: no design file, skipped" % name)
        return None
    out_name = "%s_ssaerolib.csv" % name
    reference = _find_reference(folder, cfg, out_name)
    if reference is None:
        print("\n== %s: no reference CSV yet, skipped (drop the RASAero II "
              "flight-sim export into the folder to enable "
              "the replay)" % name)
        return None

    print("\n== %s" % name)
    index, data = _read_reference(reference)
    models = {}

    def model_for(letter):
        stage = STAGE_MODEL.get(letter)
        if stage is None:
            raise SystemExit("ERROR: unknown Stage value %r in %s (expected "
                             "one of %s)" % (letter, reference,
                                            "/".join(STAGE_MODEL)))
        if stage not in models:
            models[stage] = load_design(design, stage)
            print("Loaded %s (stage %d): %d parts" % (
                os.path.basename(design), stage, len(models[stage].parts)))
        return models[stage]

    # the reference export switches to descent at apogee, before
    # altitude falls.
    radians_descent = cfg.get("descent_alpha_radians", True)
    descent_from = None
    prev_alt = None
    for row_index, r in enumerate(data):
        alt = float(r[index["alt"]])
        if prev_alt is not None and alt < prev_alt and descent_from is None:
            descent_from = float(data[row_index - 1][index["t"]])
        prev_alt = alt
    if descent_from is not None:
        print("descent phase from t=%s (alpha fed as radians)"
              % descent_from)

    aoa_lag_rows = cfg.get("reference_aoa_lag_rows", 0)
    if (isinstance(aoa_lag_rows, bool) or not isinstance(aoa_lag_rows, int)
            or aoa_lag_rows < 0):
        print("\nERROR: %s example.json reference_aoa_lag_rows must be a "
              "non-negative integer" % name)
        return 1
    if aoa_lag_rows:
        print("AoA lag: %d reference row(s)" % aoa_lag_rows)

    out_rows = []
    stats = {"cd": [], "cl": [], "cp": []}
    skipped = 0

    for row_index, r in enumerate(data):
        t = float(r[index["t"]])
        stage_letter = r[index["stage"]].strip()
        mach = float(r[index["mach"]])
        aoa_row = data[max(0, row_index - aoa_lag_rows)]
        aoa = float(aoa_row[index["aoa"]])
        aoa_reported = float(r[index["aoa"]])
        cd_ref = float(r[index["cd"]])
        cl_ref = float(r[index["cl"]])
        thrust = float(r[index["thrust"]])
        cp_ref = float(r[index["cp"]])
        alt = float(r[index["alt"]])

        if mach <= 0.0:
            # t = 0 rest state: reference CD/CL are 0 by definition and
            # the engine clamps M < 0.01 -> not a meaningful comparison
            skipped += 1
            out_rows.append([t, stage_letter, mach, aoa_reported, alt, thrust,
                             "", cd_ref, "", "", cl_ref, "",
                             "", cp_ref, "skip (M=0)", aoa])
            continue

        descent = descent_from is not None and t >= descent_from
        alpha = aoa / RAD_2 if (descent and radians_descent) else aoa
        model = model_for(stage_letter)
        model.set_alpha(alpha)
        res = model.compute(mach, alt)
        # descent loop: power-off CD/CL; ascent: power flag follows thrust
        power_on = (not descent) and thrust > 0.0
        cd_aero = res.cd_power_on if power_on else res.cd_power_off
        cl_aero = res.cl if power_on else res.cl_power_off
        cp_aero = res.cp

        dcd = cd_aero - cd_ref
        dcl = cl_aero - cl_ref
        dcp = cp_aero - cp_ref
        out_rows.append([t, stage_letter, mach, aoa_reported, alt, thrust,
                         cd_aero, cd_ref, dcd,
                         cl_aero, cl_ref, dcl,
                         cp_aero, cp_ref, dcp, aoa])
        bucket = "%s-%s" % (stage_letter, "on" if power_on else "off")
        stats["cd"].append((abs(dcd), dcd, t, cd_aero, cd_ref, bucket))
        stats["cl"].append((abs(dcl), dcl, t, cl_aero, cl_ref, bucket))
        stats["cp"].append((abs(dcp), dcp, t, cp_aero, cp_ref, bucket))

    out_path = os.path.join(folder, out_name)
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Time (sec)", "Stage", "Mach", "AoA (deg)", "Alt (ft)",
                    "Thrust (lb)", "CD_aero", "CD_ref", "dCD",
                    "CL_aero", "CL_ref", "dCL", "CP_aero", "CP_ref",
                    "dCP", "AoA_source (deg)"])
        for row in out_rows:
            w.writerow(["%s" % v if not isinstance(v, float) else "%.7g" % v
                        for v in row])

    print("Compared %d rows (skipped %d: M=0 rest state) -> %s" % (
        len(stats["cd"]), skipped, os.path.relpath(out_path, HERE)))
    buckets = sorted({e[5] for e in stats["cd"]})
    for col in ("cd", "cl", "cp"):
        errs = stats[col]
        worst = max(errs)
        print("\n%s: worst |err| = %.3g at t=%s (aero=%.7g ref=%.7g)" % (
            col.upper(), worst[0], worst[2], worst[3], worst[4]))
        for bucket in buckets:
            group = [e for e in errs if e[5] == bucket]
            if not group:
                continue
            w_b = max(group)
            mean = sum(e[0] for e in group) / len(group)
            print("  %-7s n=%-3d worst=%.3g (t=%s) mean=%.3g" % (
                bucket, len(group), w_b[0], w_b[2], mean))

    # a few sample rows for eyeballing
    print("\nSamples (t, M, AoA, CD_aero, CD_ref, CL_aero, CL_ref):")
    shown = 0
    for row in out_rows:
        if shown >= 9:
            break
        if round(row[0]) % 10 == 1 and isinstance(row[6], float):
            print("  t=%-6s M=%-8s AoA=%-9s CD %s vs %s | CL %s vs %s" % (
                row[0], "%.4f" % row[2], "%.4f" % row[3],
                "%.6f" % row[6], "%.6f" % row[7],
                "%.6f" % row[9], "%.6f" % row[10]))
            shown += 1

    if not check:
        return 0

    check_cfg = cfg.get("check")
    if not isinstance(check_cfg, dict):
        print("\nCHECK FAILED: %s has a reference CSV but no \"check\" "
              "settings in example.json (the envelope is per-example "
              "validation data)" % name)
        return 1
    tolerances = {}
    for col in ("cd", "cl", "cp"):
        settings = check_cfg.get(col)
        if not isinstance(settings, dict):
            print("\nCHECK FAILED: %s example.json check.%s must define "
                  "atol, rtol, and max_exceedances" % (name, col))
            return 1
        atol = settings.get("atol")
        rtol = settings.get("rtol")
        max_exceedances = settings.get("max_exceedances")
        if (isinstance(atol, bool) or not isinstance(atol, (int, float))
                or not math.isfinite(atol) or atol <= 0):
            print("\nCHECK FAILED: %s example.json check.%s.atol must be "
                  "a finite positive number" % (name, col))
            return 1
        if (isinstance(rtol, bool) or not isinstance(rtol, (int, float))
                or not math.isfinite(rtol) or rtol < 0):
            print("\nCHECK FAILED: %s example.json check.%s.rtol must be "
                  "a finite non-negative number" % (name, col))
            return 1
        if (isinstance(max_exceedances, bool)
                or not isinstance(max_exceedances, int)
                or max_exceedances < 0):
            print("\nCHECK FAILED: %s example.json check.%s."
                  "max_exceedances must be a non-negative integer" % (
                      name, col))
            return 1
        tolerances[col] = (atol, rtol, max_exceedances)

    failed = []
    for col in ("cd", "cl", "cp"):
        atol, rtol, max_exceedances = tolerances[col]
        entries = stats[col]
        normalized = []
        exceedances = []
        signed_errors = []
        for entry in entries:
            tolerance = atol + rtol * abs(entry[4])
            ratio = entry[0] / tolerance
            normalized.append(ratio)
            signed_errors.append(entry[1])
            if ratio > 1.0:
                exceedances.append(entry)
        normalized.sort()
        count = len(entries)
        bias = sum(signed_errors) / count
        mae = sum(entry[0] for entry in entries) / count
        rmse = math.sqrt(sum(error * error for error in signed_errors) / count)
        p95 = normalized[math.ceil(0.95 * count) - 1]
        worst_ratio = max(normalized)
        print("%s: bias=%.4g MAE=%.4g RMSE=%.4g "
              "normalized p95=%.4g max=%.4g; %d/%d exceedances "
              "(max %d)" % (
                  col.upper(), bias, mae, rmse, p95, worst_ratio,
                  len(exceedances), count, max_exceedances))
        if len(exceedances) > max_exceedances:
            worst = max(
                exceedances,
                key=lambda entry: entry[0] / (
                    atol + rtol * abs(entry[4])))
            failed.append("%s %d exceedances > %d (worst %.4g at t=%s)" % (
                col.upper(), len(exceedances), max_exceedances,
                worst[0], worst[2]))
    if failed:
        print("\nCHECK FAILED: " + "; ".join(failed))
        return 1
    print("\ncheck ok: CD/CL/CP within tolerances and anomaly budgets")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    check = "--check" in argv
    argv = [a for a in argv if a != "--check"]
    if not argv:
        if not os.path.isdir(EXAMPLES_ROOT):
            print("no examples folder: %s" % EXAMPLES_ROOT)
            return 1
        folders = [os.path.join(EXAMPLES_ROOT, d)
                   for d in sorted(os.listdir(EXAMPLES_ROOT))
                   if os.path.isdir(os.path.join(EXAMPLES_ROOT, d))]
    else:
        folders = []
        for arg in argv:
            if os.path.isdir(arg):
                folders.append(os.path.normpath(arg))
            else:
                path = os.path.join(EXAMPLES_ROOT, arg)
                if not os.path.isdir(path):
                    print("ERROR: no example %r in %s" % (arg, EXAMPLES_ROOT))
                    return 1
                folders.append(path)

    ran = failed = 0
    for folder in folders:
        result = run_example(folder, check=check)
        if result is None:
            continue
        ran += 1
        if result:
            failed += 1
    if not ran:
        print("\nno replayable examples (each needs a design + a reference "
              "CSV in its folder)")
        return 1 if check else 0
    if failed:
        print("\n%d of %d example(s) FAILED" % (failed, ran))
        return 1
    if check and ran:
        print("\nall %d example(s) within the validated envelope" % ran)
    return 0


if __name__ == "__main__":
    sys.exit(main())
