"""Control for the held-out check: the evaluation half under the ORIGINAL reference model.

The held-out check (heldout_reference_bpi2015.py) changes two things at once compared
with the main analysis: the reference model (learned on the reference half) and the
cases (only the evaluation half).  This script separates the two effects without any
new alignment.  It takes the case-level results of the main code/0 run (original
model, all cases), keeps only the evaluation-half cases of the held-out split, and
computes their profile with the same rule.  Alignments are trace-local, so these are
exactly the counts that the original model gives on the evaluation half.

For every activity, three profiles can then be compared:
  A  original model, all cases          (main analysis, code/0)
  B  original model, evaluation half    (this script)
  C  held-out model, evaluation half    (heldout_reference_bpi2015.py)
A -> B shows the effect of using half of the cases; B -> C the effect of the reference.

Before using the case details, the script recomputes the count tables of all cases from
them and checks that they equal the stored tables of the paper
(results/bpi2015/code_0/local_00j.csv).  It stops if they differ, so a wrong run
folder cannot be used by mistake.

Usage (from the repository root):
  python additional_checks/heldout_original_model.py <code/0 run folder> --heldout runs/heldout_bpi2015

<code/0 run folder> is the folder of the main code/0 run that holds case_details_001.csv.gz
... case_details_005.csv.gz (kept locally, not in the repository).  Outputs go to
<heldout>/original_model_on_evaluation_half/: local_00j.csv, profile.csv,
decomposition.csv and summary.json.
"""

import argparse
import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedexp import protocol  # noqa: E402

ORGS = [f"BPIC15_{j}" for j in range(1, 6)]
CHECKED = ["executed_cases", "log_move_cases", "unmatched_count", "omission_count",
           "violation_count", "required_cases", "n_cases"]


def split(value):
    return [x for x in (value or "").split("|") if x]


def read_details(path):
    """One record per case: case id and the sets / counts of its indicators."""
    out = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        if not {"case_uid", "executed", "unmatched"} <= fields:
            raise SystemExit(f"{path} lacks the columns case_uid, executed or unmatched")
        for row in reader:
            _, _, cid = json.loads(row["case_uid"])
            unmatched = {}
            for x in split(row.get("unmatched")):
                k, n = x.rsplit(":", 1)
                unmatched[k] = int(n)
            out.append(
                {
                    "case_id": str(cid),
                    "executed": set(split(row.get("executed"))),
                    "required": set(split(row.get("required"))),
                    "omission": set(split(row.get("omission"))),
                    "violation": set(split(row.get("violation"))),
                    "unmatched": unmatched,
                }
            )
    return out, fields


def count_table(records, elements):
    c = {k: Counter() for k in ("executed", "required", "omission", "violation", "lam", "rho")}
    for r in records:
        for k in ("executed", "required", "omission", "violation"):
            c[k].update(r[k])
        c["lam"].update(e for e, n in r["unmatched"].items() if n > 0)
        c["rho"].update(r["unmatched"])
    return pd.DataFrame(
        [
            {
                "element": e,
                "n_cases": len(records),
                "omission_count": c["omission"][e],
                "violation_count": c["violation"][e],
                "unmatched_count": c["rho"][e],
                "log_move_cases": c["lam"][e],
                "required_cases": c["required"][e],
                "executed_cases": c["executed"][e],
            }
            for e in elements
        ]
    )


def label_view(profile, e):
    if e not in profile.index:
        return {"label": "outside the activity set", "mu": None, "high": ""}
    r = profile.loc[e]
    return {"label": r.label, "mu": float(r.mu), "high": "" if pd.isna(r.H) else str(r.H)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="folder of the main code/0 run with case_details_00j.csv.gz")
    ap.add_argument("--heldout", type=Path, required=True, help="output folder of heldout_reference_bpi2015.py")
    ap.add_argument("--stored", type=Path, default=ROOT / "results" / "bpi2015" / "code_0",
                    help="stored count tables of the paper (default: results/bpi2015/code_0)")
    ap.add_argument("--out", type=Path, help="default: <heldout>/original_model_on_evaluation_half")
    a = ap.parse_args(argv)
    run, held = a.run.resolve(), a.heldout.resolve()
    out = (a.out or held / "original_model_on_evaluation_half").resolve()

    halves = pd.read_csv(held / "split.csv", dtype=str)  # case ids as text, never as numbers
    analysis = json.loads((held / "rules.json").read_text(encoding="utf-8"))["analysis"]
    evaluation = {o: set(g.case_id[g.half == "evaluation"]) for o, g in halves.groupby("organization")}
    tables_all, tables_eval = {}, {}
    for j, org in enumerate(ORGS, start=1):
        path = run / f"case_details_{j:03d}.csv.gz"
        if not path.is_file():
            raise SystemExit(f"Not found: {path}. Give the folder of the main code/0 run.")
        stored = pd.read_csv(a.stored / f"local_{j:03d}.csv")
        records, fields = read_details(path)
        full = count_table(records, list(stored.element))
        # compare every count whose case-level field is in the details (older runs may lack some)
        source = {"executed_cases": "executed", "log_move_cases": "unmatched", "unmatched_count": "unmatched",
                  "omission_count": "omission", "violation_count": "violation", "required_cases": "required"}
        cols = [c for c in CHECKED if c in stored.columns and (c == "n_cases" or source[c] in fields)]
        same = list(full.element) == list(stored.element) and all(
            (full[c].astype(int).to_numpy() == stored[c].astype(int).to_numpy()).all() for c in cols
        )
        if not same:
            raise SystemExit(f"{org}: the case details of {run} do not give the stored count table "
                             f"{a.stored / f'local_{j:03d}.csv'}; this is not the code/0 run of the paper")
        ids = {r["case_id"] for r in records}
        if not evaluation[org] <= ids or len(ids) != int((halves.organization == org).sum()):
            raise SystemExit(f"{org}: the cases of the split and of the case details differ")
        tables_all[org] = full
        tables_eval[org] = count_table([r for r in records if r["case_id"] in evaluation[org]], list(stored.element))
        print(f"{org}: case details match the stored table; {len(evaluation[org])} evaluation cases", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    for j, org in enumerate(ORGS, start=1):
        tables_eval[org].to_csv(out / f"local_{j:03d}.csv", index=False)
    A = protocol.federated_profile(tables_all, analysis).set_index("element")
    B = protocol.federated_profile(tables_eval, analysis).set_index("element")
    B.reset_index().to_csv(out / "profile.csv", index=False)
    C = pd.read_csv(held / "profile" / "profile.csv").set_index("element")

    rows = []
    for e in sorted(set(A.index) | set(C.index)):
        va, vb, vc = label_view(A, e), label_view(B, e), label_view(C, e)
        if not ({va["label"], vb["label"], vc["label"]} & protocol.FINDINGS):
            continue
        rows.append(
            {
                "element": e,
                "A_label": va["label"], "A_mu": va["mu"], "A_high": va["high"],
                "B_label": vb["label"], "B_mu": vb["mu"], "B_high": vb["high"],
                "C_label": vc["label"], "C_mu": vc["mu"], "C_high": vc["high"],
                "change_from_half_of_cases": va["label"] != vb["label"],
                "change_from_reference": vb["label"] != vc["label"],
            }
        )
    dec = pd.DataFrame(rows)
    dec.to_csv(out / "decomposition.csv", index=False)
    summary = {
        "A_equals_paper_code0": True,
        "labels": {
            "A_original_all": A.label.value_counts().to_dict(),
            "B_original_evaluation_half": B.label.value_counts().to_dict(),
            "C_heldout_evaluation_half": C.label.value_counts().to_dict(),
        },
        "activities_with_a_finding_in_A_B_or_C": len(dec),
        "label_changes_A_to_B": dec.element[dec.change_from_half_of_cases].tolist(),
        "label_changes_B_to_C": dec.element[dec.change_from_reference].tolist(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\nA = original model, all cases; B = original model, evaluation half; C = held-out model, evaluation half")
    short = {"organization-specific": "org-specific", "systematic": "high pooled", "moderate": "intermediate",
             "stable": "low pooled", "not assessable": "not assessable"}
    for r in dec.itertuples():
        def f(lbl, mu):
            return f"{short.get(lbl, lbl):>14s} {mu:.3f}" if mu is not None else f"{lbl:>20s}"
        print(f"  {r.element:16s} A {f(r.A_label, r.A_mu)} | B {f(r.B_label, r.B_mu)} | C {f(r.C_label, r.C_mu)}")
    print(f"\nSaved in {out}. Send decomposition.csv and summary.json.")


if __name__ == "__main__":
    main()
