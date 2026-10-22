"""Consistency of the stored BPI 2012 case results (additional check; no new alignment).

1. Every clean-base case has the same cost, deviations and indicators in every
   controlled run in which it was not edited as in the pooled alignment of the
   evaluation cases (random-assignment control).
2. Every edited trace that occurs in more than one run has the same cost, deviations
   and indicators in every run.  An edited trace is identified by (case_uid, target,
   operator): one deterministic move-to-end edit of the same source case.
This compares stored costs and indicators, not complete alignments.

Usage: python additional_checks/bpi2012_consistency.py runs/bpi2012 --out runs/bpi2012_consistency.json
"""

import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

FIELDS = ("cost", "deviating_visible_moves", "omission", "violation", "unmatched", "executed", "required")


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def signature(row):
    return (
        int(float(row["cost"])),
        int(float(row["deviating_visible_moves"])),
        *(tuple(sorted(t for t in row[k].split("|") if t)) for k in FIELDS[2:]),
    )


def require(condition, message):
    """Stop with an error (unlike assert, this also works with python -O)."""
    if not condition:
        raise RuntimeError(message)


def check(root):
    pooled = {
        r["case_uid"]: signature(r) for r in rows(root / "random_assignment/aligned_case_details.csv.gz")
    }
    require(len(pooled) == 9161, "Pooled coverage differs")
    clean = {uid for uid, sig in pooled.items() if sig[1] == 0}
    require(len(clean) == 8022, "Clean base size differs")
    compared_clean = set()
    edits = {}
    repeats = Counter()
    unedited_rows = edited_rows = design_runs = 0
    for typ in ("B2", "B4", "B8", "U2", "U4", "U8"):
        for seed in range(101, 111):
            group = root / "controlled" / typ / str(seed)
            status = json.loads((group / "status.json").read_text())["status"]
            require(status == "completed", f"Controlled run not completed: {typ}/{seed}")
            for design in ("R", "D", "H", "E_common", "E_split"):
                folder = group / design
                manifest = {r["case_uid"]: r for r in rows(folder / "injection_manifest.csv")}
                require(
                    len(manifest) == 8022 and set(manifest) == clean,
                    f"Injection manifest differs: {typ}/{seed}/{design}",
                )
                seen = set()
                for file in sorted(folder.glob("case_details_*.csv.gz")):
                    for row in rows(file):
                        uid = row["case_uid"]
                        require(uid not in seen, "Duplicate local case")
                        seen.add(uid)
                        m = manifest[uid]
                        require(row["organization"] == m["organization"], f"Organization differs: {uid}")
                        sig = signature(row)
                        if m["modified"].lower() == "true":
                            require(m["operator"] == "move_first_to_end", f"Unexpected edit: {uid}")
                            require(
                                int(m["before_length"]) == int(m["after_length"]),
                                f"Edit changed the length: {uid}",
                            )
                            key = (uid, m["target"], m["operator"])
                            if key in edits:
                                require(
                                    edits[key] == sig, f"Edited trace mismatch: {typ}/{seed}/{design}/{uid}"
                                )
                            else:
                                edits[key] = sig
                            repeats[key] += 1
                            edited_rows += 1
                        else:
                            require(
                                pooled[uid] == sig, f"Unedited trace mismatch: {typ}/{seed}/{design}/{uid}"
                            )
                            compared_clean.add(uid)
                            unedited_rows += 1
                require(seen == clean, "Local coverage differs")
                design_runs += 1
    require(design_runs == 300 and compared_clean == clean, "Not all runs or clean cases were compared")
    return {
        "status": "passed",
        "design_runs": design_runs,
        "clean_cases_checked": len(compared_clean),
        "unedited_case_comparisons": unedited_rows,
        "edited_case_records": edited_rows,
        "distinct_case_target_operator_keys": len(edits),
        "repeated_deviating_edited_traces": sum(n > 1 and edits[k][1] > 0 for k, n in repeats.items()),
        "cost_or_indicator_mismatches": 0,
        "compared_fields": list(FIELDS),
        "scope": "Saved costs and indicators; not a comparison of complete BPI 2012 alignments.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="output folder of run_bpi2012.py (runs/bpi2012)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = check(args.results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
