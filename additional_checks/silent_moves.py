"""Largest number of silent moves Q in the selected alignments (stored case results).

The cost of an alignment is C = K*D + Q with K = 10,000.  This script reports the
largest Q = C - K*D over the stored case details, where D is the number of visible
deviations.  Q < K for every case means that D = floor(C/K).

Usage:
  python additional_checks/silent_moves.py --bpi2012 runs/bpi2012 --bpi2015 runs --out runs/silent_moves.json
"""

import argparse
import json
from pathlib import Path

import pandas as pd

K = 10000


def max_silent(files):
    worst = None
    for f in files:
        d = pd.read_csv(f, usecols=["cost", "deviating_visible_moves"])
        q = d.cost.astype(int) - K * d.deviating_visible_moves.astype(int)
        if (q < 0).any():
            raise ValueError(f"{f}: negative number of silent moves")
        worst = int(q.max()) if worst is None else max(worst, int(q.max()))
    if worst is None:
        raise SystemExit("No case details found")
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bpi2012", type=Path, required=True, help="output folder of run_bpi2012.py")
    ap.add_argument("--bpi2015", type=Path, required=True, help="folder with the bpi2015_* local_step runs")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    controlled = sorted((a.bpi2012 / "controlled").glob("*/*/*/case_details_*.csv.gz"))
    evaluation = [a.bpi2012 / "random_assignment" / "aligned_case_details.csv.gz"]
    bpi2015 = sorted(a.bpi2015.glob("bpi2015_*/case_details_*.csv.gz"))
    report = {
        "bpi2015_max_silent_moves": max_silent(bpi2015),
        "bpi2012_controlled_max_silent_moves": max_silent(controlled),
        "bpi2012_max_silent_moves_including_evaluation_alignment": max_silent(controlled + evaluation),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
