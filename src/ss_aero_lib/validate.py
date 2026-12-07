"""Validation harness: compare SSAeroLib against a reference table
exported from RASAero II.

How to produce the reference CSV:
  1. Open your rocket design in RASAero II, open the Aero Plots screen.
  2. The data grid ("Aero Data Table") shows one row per (Mach, Alpha) point.
  3. Select-all, copy, paste into a .csv (comma- or tab-separated) with
     RASAero II's column headers, e.g.:
     Mach,Alpha,CD,RE,CA Power Off,CA Power On,CL,CD Power Off,CD Power On,
     CN,CP,CN Potential,CN Viscous,CN Alpha (0 to 4),CP (0 to 4)

Library module: load_reference() reads such a CSV, compare() runs a
RocketModel over it and reports the worst relative error per column.
The console front end is ss_aero_lib.cli (command `rasaero-validate`).
"""

import csv

from .aero import RocketModel

COLUMN_MAP = {
    "mach": "mach",
    "alpha": "alpha",
    "cd": "cd",
    "re": "re",
    "ca power off": "ca_power_off",
    "ca power on": "ca_power_on",
    "cl": "cl",
    "cd power off": "cd_power_off",
    "cd power on": "cd_power_on",
    "cn": "cn",
    "cp": "cp",
    "cn potential": "cn_potential",
    "cn viscous": "cn_viscous",
    "cn alpha (0 to 4)": "cn_alpha_0_4",
    "cp (0 to 4)": "cp_0_4",
}


def load_reference(path: str) -> list[dict[str, float]]:
    rows = []
    with open(path, newline="") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        dialect = csv.Sniffer().sniff(sample, ",\t;") \
            if any(c in sample for c in ",\t;") else csv.excel
        reader = csv.reader(fh, dialect)
        header = next(reader)
        cols = [COLUMN_MAP.get(h.strip().lower(), None) for h in header]
        for raw in reader:
            if not raw or not raw[0].strip():
                continue
            try:
                row = {c: float(v) for c, v in zip(cols, raw) if c}
            except ValueError:
                continue
            rows.append(row)
    return rows


def compare(model: RocketModel, reference: list[dict[str, float]],
            rel_tol: float = 2e-3) -> tuple[
                dict[str, tuple[float, float, float]], int, int]:
    """Run the model on each reference point and report worst relative error
    per column. Skips points whose regime is not yet implemented."""
    worst: dict[str, tuple[float, float, float]] = {}
    n_ok = n_skip = 0
    for ref in reference:
        mach, alpha = ref.get("mach"), ref.get("alpha", 0.0)
        if mach is None:
            continue
        model.set_alpha(alpha)
        try:
            got = model.compute(mach)
        except NotImplementedError:
            n_skip += 1
            continue
        n_ok += 1
        for key, refval in ref.items():
            if key in ("mach", "alpha") or refval in (None, 0.0):
                continue
            val = getattr(got, key, None)
            if val is None:
                continue
            err = abs(val - refval) / max(abs(refval), 1e-12)
            if key not in worst or err > worst[key][0]:
                worst[key] = (err, mach, alpha)
    return worst, n_ok, n_skip
