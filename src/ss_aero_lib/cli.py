"""Console front end for the validation harness (ss_aero_lib.validate).

Command:
    rasaero-validate reference.csv design.ras|.ork [stage]

Loads the model from the design - a RASAero II .ras/.CDX1 or an
OpenRocket .ork (zip container or plain XML; the format is sniffed,
see ss_aero_lib.load_design) - with stage 0 = sustainer by default, and
prints the worst relative error per column.
"""

import sys
from typing import Optional, Sequence

from .loader import load_design
from .validate import compare, load_reference


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None:
        argv = sys.argv
    if len(argv) not in (3, 4):
        print(__doc__)
        return 1
    stage = int(argv[3]) if len(argv) == 4 else 0
    model = load_design(argv[2], stage)
    reference = load_reference(argv[1])
    worst, n_ok, n_skip = compare(model, reference)
    print("reference rows: %d  (compared: %d, skipped: %d)"
          % (len(reference), n_ok, n_skip))
    if not worst:
        print("no comparable columns found")
        return 1
    failed = 0
    for key, (err, mach, alpha) in sorted(worst.items(),
                                          key=lambda kv: -kv[1][0]):
        flag = "FAIL" if err > 2e-3 else "ok"
        failed += err > 2e-3
        print("%-14s worst rel err %9.2e  at M=%.3f alpha=%.2f  %s"
              % (key, err, mach, alpha, flag))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
