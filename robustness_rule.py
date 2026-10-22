"""Robustness of the BPI 2015 findings across the 13 conditions (uses only shared outputs).

A finding is an organization-specific or systematic label in the primary condition
(code/0).  It is robust if it keeps its label in every condition and, for an
organization-specific label, every municipality of the primary H(e) remains in H(e).

Usage:
  python robustness_rule.py --primary code/0 \
      code/0=<run folder> code/1=<run folder> ... day-random-502/0=<run folder> \
      [--expected 13] --out results/bpi2015/robustness

Each run folder is a completed local_step run (after finalize): the profile is read from
<run>/profile/profile.csv and completeness (no failed case in any organization) from
<run>/status.json.  Output: robustness_categories.csv (one row per activity) and
robustness_summary.json.  No test is computed across conditions.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from fedexp.protocol import robustness


def load_condition(path):
    path = Path(path)
    profile = path / "profile" / "profile.csv"
    status_file = path / "status.json"
    if not profile.is_file() or not status_file.is_file():
        raise SystemExit(
            f"{path}: supply a completed local_step run folder (profile/profile.csv and status.json)"
        )
    status = json.loads(status_file.read_text())
    if status.get("status") != "completed":
        raise SystemExit(f"{path}: run not completed")
    return pd.read_csv(profile, dtype={"H": str}), bool(status.get("complete", False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("conditions", nargs="+", help="NAME=FOLDER")
    ap.add_argument("--primary", required=True)
    ap.add_argument("--expected", type=int, default=13)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    profiles, complete = {}, {}
    for item in a.conditions:
        name, _, folder = item.partition("=")
        if not folder or name in profiles:
            raise SystemExit(f"bad or repeated condition: {item}")
        profiles[name], complete[name] = load_condition(folder)
    table = robustness(profiles, a.primary, complete, expected_conditions=a.expected)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "robustness_categories.csv", index=False)
    summary = {
        "primary": a.primary,
        "conditions": sorted(profiles),
        "complete": complete,
        "categories": table.category.value_counts().to_dict(),
        "robust_findings": table.loc[table.category == "robust finding", "element"].tolist(),
    }
    (out / "robustness_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
