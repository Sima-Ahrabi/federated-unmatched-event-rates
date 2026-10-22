"""Local versus pooled alignments (additional check of trace-local selection).

With the primary BPI 2015 configuration, the five local groups are aligned again and
all cases are then aligned independently in one pooled computation that reuses no
alignment of the local groups.  The check compares:
  * the complete selected alignment of every case (local versus pooled);
  * the pooled count table with the sum of the five local count tables;
  * optionally (--original), the new local case details, count tables and profile
    with those of a completed local_step run of the same configuration.

Usage:
  python additional_checks/local_vs_pooled.py configs/bpi2015/code_0.yaml \\
      --original runs/bpi2015_code_0_<...> --out runs/local_vs_pooled
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from pm4py.objects.petri_net.importer import importer as pnml_in
from pm4py.objects.petri_net.exporter import exporter as pnml_out

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedexp import protocol  # noqa: E402
from fedexp.data import read_source  # noqa: E402
from fedexp.diagnosis import signatures, validate_model  # noqa: E402
from fedexp.stack import require_stack, file_sha256  # noqa: E402
from fedexp.workflow import config, resolve, load_reference_model, write_json, save_alignments  # noqa: E402

NUMERIC = ["cost", "deviating_visible_moves", "fitness"]
SETS = ["unmatched", "violation", "omission", "executed", "required"]
PROFILE = ["label", "descriptor", "J", "mu", "sigma", "p_value"]


def read_cases(cfg, base):
    cases = []
    for i, spec in enumerate(cfg["sources"]):
        path = resolve(base, spec["path"])
        if spec.get("sha256") is not None and file_sha256(path) != spec["sha256"]:
            raise SystemExit(f"Event log differs from the expected file (SHA-256 mismatch): {path}")
        cs, _ = read_source(path, spec, cfg["input"], i)
        cases.extend(cs)
    return cases


def normalized(details):
    d = details.set_index("case_uid", verify_integrity=True).sort_index()
    for col in SETS:
        d[col] = d[col].fillna("").astype(str).map(lambda x: "|".join(sorted(t for t in x.split("|") if t)))
    return d


def detail_differences(old, new):
    old, new = normalized(old), normalized(new)
    if set(old.index) != set(new.index):
        raise SystemExit("The original and the new run contain different cases")
    new = new.loc[old.index]
    rows = []
    for col in NUMERIC:
        a, b = old[col].astype(float).to_numpy(), new[col].astype(float).to_numpy()
        for j in np.flatnonzero(~np.isclose(a, b, rtol=0, atol=1e-12, equal_nan=True)):
            rows.append({"case_uid": old.index[j], "column": col, "old": a[j], "new": b[j]})
    for col in SETS + ["organization"]:
        a, b = old[col].astype(str), new[col].astype(str)
        for j in np.flatnonzero((a != b).to_numpy()):
            rows.append({"case_uid": old.index[j], "column": col, "old": a.iloc[j], "new": b.iloc[j]})
    return rows


def profile_differences(old, new):
    old, new = old.set_index("element").sort_index(), new.set_index("element").sort_index()
    out = {}
    for c in PROFILE:
        if c in ("mu", "sigma", "p_value"):
            bad = ~np.isclose(old[c].astype(float), new[c].astype(float), rtol=0, atol=1e-12, equal_nan=True)
        else:
            bad = (old[c].fillna("").astype(str) != new[c].fillna("").astype(str)).to_numpy()
        out[c] = int(np.asarray(bad).sum())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--original", type=Path, help="completed local_step run of the same configuration")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    path = a.config.resolve()
    cfg, base = config(path), path.parent
    settings = cfg["alignment"]
    require_stack(settings)
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    net, im, fm, _ = load_reference_model(cfg["model"], base)
    validate_model(net, im, fm)
    pnml_out.apply(net, im, str(out / "reference_model.pnml"), final_marking=fm)
    net, im, fm = pnml_in.apply(str(out / "reference_model.pnml"))  # names exactly as in the file
    groups = defaultdict(list)
    for c in read_cases(cfg, base):
        groups[c.organization].append(c)
    # 1. local groups, one after the other
    local_tables, local_details, local_results, all_cases = {}, [], [], []
    for j, (org, cases) in enumerate(sorted(groups.items()), start=1):
        table, results, _, details = signatures(cases, net, im, fm, settings, details=True)
        table.to_csv(out / f"local_{j:03d}.csv", index=False)
        details.insert(1, "organization", org)
        details.to_csv(out / f"case_details_{j:03d}.csv.gz", index=False)
        save_alignments(out / f"alignments_{j:03d}.jsonl.gz", cases, results)
        local_tables[org] = table
        local_details.append(details)
        local_results.extend(results)
        all_cases.extend(cases)
        print(f"{org}: {len(cases)} cases aligned", flush=True)
    local_details = pd.concat(local_details, ignore_index=True)
    # 2. pooled alignment of all cases; the variant cache is not used, so no local alignment is reused
    pooled, pooled_results, _, _ = signatures(
        all_cases, net, im, fm, {**settings, "variant_cache": False}, details=True
    )
    pooled.to_csv(out / "pooled_counts.csv", index=False)
    save_alignments(out / "pooled_alignments.jsonl.gz", all_cases, pooled_results)
    different = [
        c.uid
        for c, r1, r2 in zip(all_cases, local_results, pooled_results)
        if r1["alignment"] != r2["alignment"]
    ]
    pd.DataFrame({"case_uid": different}).to_csv(out / "different_alignments.csv", index=False)
    counts = protocol.identity_check(local_tables, pooled)
    report = {
        "configuration": cfg["name"],
        "cases": len(all_cases),
        "deviating_cases": int((local_details.deviating_visible_moves.astype(float) > 0).sum()),
        "alignment_differences": len(different),
        "pooled_count_differences": max(r["max_abs_delta"] for r in counts if r["check"] == "counts"),
        "pooled_rate_max_abs_difference": max(
            r["max_abs_delta"] for r in counts if r["check"] == "mu_lambda"
        ),
    }
    failed = (
        bool(different)
        or report["pooled_count_differences"] > 0
        or report["pooled_rate_max_abs_difference"] > 1e-12
    )
    # 3. comparison with the original local_step run
    if a.original:
        orig = a.original
        old_details = pd.concat(
            [
                pd.read_csv(f, keep_default_na=False, dtype={"case_uid": str})
                for f in sorted(orig.glob("case_details_*.csv.gz"))
            ],
            ignore_index=True,
        )
        diffs = detail_differences(old_details, local_details)
        pd.DataFrame(diffs, columns=["case_uid", "column", "old", "new"]).to_csv(
            out / "changed_case_details.csv", index=False
        )
        old_tables = {
            json.loads(p.with_suffix(".manifest.json").read_text())["organization"]: pd.read_csv(p)
            for p in sorted(orig.glob("local_???.csv"))
        }
        table_diffs = sum(
            int(not old_tables[o].equals(pd.read_csv(out / f"local_{j:03d}.csv")))
            for j, o in enumerate(sorted(local_tables), start=1)
        )
        new_profile = protocol.federated_profile(local_tables, cfg.get("analysis"))
        old_profile = pd.read_csv(orig / "profile" / "profile.csv")
        report["original_run"] = {
            "case_detail_differences": len(diffs),
            "local_table_differences": table_diffs,
            "profile_differences": profile_differences(old_profile, new_profile),
        }
        failed = (
            failed
            or bool(diffs)
            or bool(table_diffs)
            or any(report["original_run"]["profile_differences"].values())
        )
    write_json(out / "report.json", report)
    print(json.dumps(report, indent=2))
    if failed:
        raise SystemExit("FAIL: differences found; see the files in " + str(out))
    print(f"PASS: all {len(all_cases)} local and pooled alignments agree.")


if __name__ == "__main__":
    main()
