"""Pooled rates of the BPI 2015 activities in the 13 conditions (no event data are read).

For every activity, the pooled unmatched-event rate mu(e) of each condition is
recomputed from the five shared count tables with fedexp.protocol, as the aggregator
does.  The output gives the label and mu in code/0, mu in every condition, and the
smallest and largest mu over the ten timestamp-preserving conditions (code and source
order, selection seeds 0-4) and over the three date-only conditions.

Usage (from the repository root):
  python additional_checks/bpi2015_rate_ranges.py --out runs/bpi2015_rate_ranges.csv
  python additional_checks/bpi2015_rate_ranges.py --results results/bpi2015 --out results/additional_checks/bpi2015_rate_ranges.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedexp import protocol  # noqa: E402

ORGS = [f"BPIC15_{j}" for j in range(1, 6)]  # local_001.csv ... local_005.csv
PRIMARY = "code/0"
TIMESTAMP = [f"{o}/{s}" for o in ("code", "source") for s in range(5)]
DATE_ONLY = ["day-code/0", "day-random-501/0", "day-random-502/0"]


def profiles(results):
    conditions = pd.read_csv(results / "conditions.csv")
    missing = set(TIMESTAMP + DATE_ONLY) - set(conditions.condition)
    if missing:
        raise SystemExit(f"Missing conditions: {sorted(missing)}")
    out = {}
    for c in conditions.itertuples():
        folder = results / c.folder
        tables = {o: pd.read_csv(folder / f"local_{j:03d}.csv") for j, o in enumerate(ORGS, start=1)}
        out[c.condition] = protocol.federated_profile(tables).set_index("element")
    return out


def rate_ranges(profs):
    mu = pd.DataFrame({c: p.mu for c, p in profs.items()})[TIMESTAMP + DATE_ONLY]
    table = pd.DataFrame(
        {
            "label_code_0": profs[PRIMARY].label,
            "mu_code_0": mu[PRIMARY],
            "mu_timestamp_min": mu[TIMESTAMP].min(axis=1),
            "mu_timestamp_max": mu[TIMESTAMP].max(axis=1),
            "mu_date_only_min": mu[DATE_ONLY].min(axis=1),
            "mu_date_only_max": mu[DATE_ONLY].max(axis=1),
        }
    )
    table = table.join(mu.add_prefix("mu "))
    table.index.name = "element"
    return table.sort_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "bpi2015")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    table = rate_ranges(profiles(a.results))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out)
    findings = table[table.label_code_0.isin(protocol.FINDINGS)]
    cols = ["label_code_0", "mu_code_0", "mu_timestamp_min", "mu_timestamp_max", "mu_date_only_min", "mu_date_only_max"]
    print(findings[cols].round(3).to_string())


if __name__ == "__main__":
    main()
