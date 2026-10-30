"""Held-out reference for BPI 2015: a sensitivity check of the in-sample reference.

In the main BPI 2015 analysis, the 30 activities and the reference model were chosen
from the same cases that were then compared.  This script separates the two steps:

  1. Split.  For each municipality, the cases are sorted by the SHA-256 of
     "<seed>|<municipality>|<case id>"; the first floor(n/2) cases form the reference
     half, the other cases the evaluation half.
  2. Reference (reference half only).  The activity set is the 30 most frequent
     activities (number of events) of the pooled reference half; equal counts are
     ordered by activity name.  The model is discovered with the Inductive Miner
     infrequent (IMf, noise threshold 0.10) from the reference-half traces, projected
     on these activities and ordered as in the configuration.  PM4Py gives visible
     transitions random identifiers, so each visible transition is renamed
     "t_<activity>"; the discovery is run twice and must give the same model.
  3. Model check.  The model must meet the input requirements of the method (unique
     names, one visible transition per activity, ordinary arcs, explicit markings, a
     reachable final marking), checked with additional_checks/reference_models.py.
  4. Evaluation (evaluation half only).  Each municipality's evaluation cases are
     aligned with the new model, with the alignment settings of the configuration
     (code/0: canonical selection, seed 0), and the profile is computed with the
     analysis parameters of the configuration, exactly as in the main analysis.
  5. Comparison.  The eight findings of the main analysis (code/0) are looked up in
     the held-out profile.  An activity that is not in the new activity set is
     reported as outside the held-out analysis, not as lost.

All rules are written to rules.json before any log is read.  If the output folder
already holds a rules.json with other rules, the script stops.  A municipality whose
local table is already complete under the same rules is not aligned again, so an
interrupted run can be restarted with the same command.

The main result is the complete held-out profile; the comparison with the eight
findings comes second.  The eight findings were selected on all cases, including the
evaluation half, so their retention is a sensitivity analysis, not an independent
confirmation.

Usage (from the repository root; the five logs as in configs/bpi2015/code_0.yaml):
  python additional_checks/heldout_reference_bpi2015.py --config configs/bpi2015/code_0.yaml --out runs/heldout_bpi2015

Faster: align the municipalities in parallel, one window each, with --organization,
then run the command once more without --organization to build the profile:
  python additional_checks/heldout_reference_bpi2015.py --config configs/bpi2015/code_0.yaml --out runs/heldout_bpi2015 --organization BPIC15_2
  ... (BPIC15_3, BPIC15_4, BPIC15_5 in other windows)
  python additional_checks/heldout_reference_bpi2015.py --config configs/bpi2015/code_0.yaml --out runs/heldout_bpi2015
Every window computes the same split and model; only the alignment is divided.

Outputs in --out: rules.json, split.csv, split_summary.csv, activity_set.csv,
reference_model.pnml, model_check.json, local_00j.csv / .meta.json (evaluation half),
case_details_00j.csv.gz (kept locally), profile/ (profile.csv, local_rates.csv, ...),
comparison_with_primary.csv, heldout_findings.csv and summary.json.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "additional_checks"))

SPLIT_SEED = 20151  # fixed before the run; any change gives another split and must be reported
ACTIVITIES = 30
NOISE = 0.10
PRIMARY = ROOT / "results" / "bpi2015" / "code_0"


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic(path, write):
    """Write a file through a temporary file and rename it, so a reader (or a parallel
    process) never sees a half-written file."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    write(tmp)
    if path.exists() and path.read_bytes() == tmp.read_bytes():
        tmp.unlink()  # another window already wrote the same file
        return
    for attempt in range(20):  # on Windows, a file that another window is using cannot be replaced
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.5)
    raise SystemExit(f"Could not write {path}; is it open in another program?")


def write_json(path, value):
    text = json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n"
    atomic(path, lambda p: p.write_text(text, encoding="utf-8"))


def write_csv(df, path, **kw):
    atomic(path, lambda p: df.to_csv(p, index=False, **kw))


def rules_record(cfg, cfg_path, activities):
    """Everything that decides the result, fixed before any log is read."""
    from fedexp import protocol

    return {
        "purpose": "BPI 2015 sensitivity check: activity set and reference model from a reference half, "
        "profile on the evaluation half",
        "configuration": {"file": cfg_path.name, "sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest()},
        "logs": [{"organization": s["organization"], "sha256": s.get("sha256")} for s in cfg["sources"]],
        "input_rules": cfg.get("input", {}),
        "split": {
            "seed": SPLIT_SEED,
            "rule": "per municipality, cases sorted by SHA-256 of '<seed>|<municipality>|<case id>'; "
            "the first floor(n/2) cases form the reference half, the others the evaluation half",
        },
        "activity_set": {
            "size": activities,
            "rule": "most frequent activities (number of events) of the pooled reference half after the input "
            "rules; equal counts ordered by activity name",
        },
        "discovery": {
            "algorithm": "pm4py.discover_petri_net_inductive (Inductive Miner infrequent)",
            "noise_threshold": NOISE,
            "input": "reference-half traces projected on the activity set, in the configured event order; "
            "empty projected traces included",
            "names": "visible transitions renamed t_<activity>; discovery run twice and must give the same model",
        },
        "model_requirements": "additional_checks/reference_models.py: all requirements true and the PM4Py "
        "empty-trace alignment equal to an independent shortest-path search",
        "alignment": cfg.get("alignment", {}),
        "analysis": protocol.parameters(cfg.get("analysis")),
        "evaluation": "profile of the evaluation half (main result); then comparison with the findings "
        "(organization-specific or high pooled rate) of results/bpi2015/code_0",
    }


def split_cases(cases, seed=SPLIT_SEED):
    """{organization: (reference cases, evaluation cases)}."""
    by_org = {}
    for c in cases:
        by_org.setdefault(c.organization, []).append(c)
    out = {}
    for org, cs in sorted(by_org.items()):
        key = {c.uid: sha256_text(f"{seed}|{org}|{c.original_id}") for c in cs}
        ranked = sorted(cs, key=lambda c: (key[c.uid], c.uid))
        half = len(ranked) // 2
        out[org] = (ranked[:half], ranked[half:])
    return out


def choose_activities(cases, k):
    counts = Counter(a for c in cases for a in c.events)
    ranked = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    if len(ranked) < k:
        raise SystemExit(f"The reference half has only {len(ranked)} activities; {k} are needed")
    return [a for a, _ in ranked[:k]], counts


def discover(cases, alphabet):
    """IMf on the projected traces; visible transitions renamed t_<activity>."""
    import pm4py
    from fedexp.data import project_case
    from fedexp.diagnosis import model_fingerprint, to_log

    log = to_log([project_case(c, set(alphabet)) for c in cases])
    net, im, fm = pm4py.discover_petri_net_inductive(log, noise_threshold=NOISE)
    for t in net.transitions:
        if t.label is not None:
            t.name = f"t_{t.label}"
    return net, im, fm, model_fingerprint(net, im, fm)


def read_logs(cfg, base):
    from fedexp.data import read_source
    from fedexp.stack import file_sha256
    from fedexp.workflow import resolve

    cases = []
    for i, spec in enumerate(cfg["sources"]):  # source index as in the main analysis
        path = resolve(base, spec["path"])
        if not path.is_file():
            raise SystemExit(f"Event log not found: {path}")
        if spec.get("sha256") and file_sha256(path) != str(spec["sha256"]).lower():
            raise SystemExit(f"Event log differs from the configuration (SHA-256 mismatch): {path}")
        cs, _ = read_source(path, spec, cfg["input"], i)
        cases.extend(cs)
        print(f"read {spec['organization']}: {len(cs)} cases", flush=True)
    return cases


def primary_profile(folder):
    """Profile of the main analysis, recomputed from its stored count tables."""
    from fedexp import protocol

    tables = {}
    for p in sorted(folder.glob("local_*.csv")):
        j = int(p.stem.split("_")[1])
        tables[f"BPIC15_{j}"] = pd.read_csv(p)
    return protocol.federated_profile(tables).set_index("element"), tables


def members(value):
    return sorted(x for x in str(value).split("|") if x and x != "nan")


def rates(tables, e):
    out = {}
    for org, t in tables.items():
        row = t.set_index("element").loc[e]
        n, a = int(row.executed_cases), int(row.log_move_cases)
        out[org] = {"exposed": n, "unmatched": a, "rate": a / n if n else None}
    return out


def compare(primary, primary_tables, heldout, heldout_tables):
    from fedexp import protocol

    rows = []
    for e in primary.index[primary.label.isin(protocol.FINDINGS)]:
        row = {
            "element": e,
            "primary_label": primary.loc[e, "label"],
            "primary_high": "|".join(members(primary.loc[e, "H"])),
            "primary_mu": primary.loc[e, "mu"],
            "in_heldout_activity_set": e in heldout.index,
        }
        if e in heldout.index:
            h = heldout.loc[e]
            new_high = members(h.H)
            row.update(
                {
                    "heldout_label": h.label,
                    "heldout_descriptor": h.descriptor,
                    "heldout_high": "|".join(new_high),
                    "heldout_low": "|".join(members(h.L)),
                    "heldout_mu": h.mu,
                    "heldout_p_value": h.p_value,
                    "heldout_exposure": h.exposure_total,
                    "label_retained": h.label == primary.loc[e, "label"],
                    "primary_high_retained": (
                        set(members(primary.loc[e, "H"])) <= set(new_high)
                        if primary.loc[e, "label"] == protocol.ORG_SPECIFIC
                        else None
                    ),
                }
            )
            for org, r in rates(heldout_tables, e).items():
                row[f"heldout_rate_{org}"] = r["rate"]
                row[f"heldout_exposed_{org}"] = r["exposed"]
        else:
            row["note"] = "not in the held-out activity set: outside the held-out analysis"
        for org, r in rates(primary_tables, e).items():
            row[f"primary_rate_{org}"] = r["rate"]
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    from pm4py.objects.petri_net.exporter import exporter as pnml_out
    from pm4py.objects.petri_net.importer import importer as pnml_in

    import reference_models as rm
    from fedexp import protocol
    from fedexp.data import project_case
    from fedexp.diagnosis import model_fingerprint, signatures, validate_model
    from fedexp.stack import file_sha256
    from fedexp.workflow import config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "bpi2015" / "code_0.yaml")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--organization", nargs="+", help="align only these municipalities (for parallel runs)")
    ap.add_argument("--activities", type=int, default=ACTIVITIES, help=argparse.SUPPRESS)  # tests only
    ap.add_argument("--primary", type=Path, default=PRIMARY, help=argparse.SUPPRESS)  # tests only
    a = ap.parse_args(argv)
    t_start = time.perf_counter()

    cfg_path = a.config.resolve()
    cfg = config(cfg_path)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # 0. Rules, before any log is read.
    rules = rules_record(cfg, cfg_path, a.activities)
    rules_hash = sha256_text(json.dumps(rules, sort_keys=True, default=str))
    rules_file = out / "rules.json"
    if rules_file.exists():
        old = json.loads(rules_file.read_text(encoding="utf-8"))
        if old.get("rules_sha256") != rules_hash:
            raise SystemExit(f"{rules_file} holds other rules; use a new output folder")
        print("Same rules as in the existing output folder: continuing.", flush=True)
    else:
        write_json(rules_file, {**rules, "rules_sha256": rules_hash})
        print(f"New output folder: {out}", flush=True)
    print(f"rules.json in {out} (SHA-256 {rules_hash[:16]}...)", flush=True)

    # 1. Split.
    cases = read_logs(cfg, cfg_path.parent)
    halves = split_cases(cases)
    pd.DataFrame(
        [
            {"organization": org, "case_id": c.original_id, "half": half}
            for org, (ref, ev) in halves.items()
            for half, cs in (("reference", ref), ("evaluation", ev))
            for c in cs
        ]
    ).pipe(write_csv, out / "split.csv")
    split_summary = pd.DataFrame(
        [
            {"organization": org, "cases": len(ref) + len(ev), "reference_cases": len(ref), "evaluation_cases": len(ev)}
            for org, (ref, ev) in halves.items()
        ]
    )
    write_csv(split_summary, out / "split_summary.csv")
    reference = [c for ref, _ in halves.values() for c in ref]

    # 2. Activity set and model from the reference half only.
    alphabet, counts = choose_activities(reference, a.activities)
    primary_labels = set()
    primary_model = ROOT / "data" / "bpi2015" / "reference_model.pnml"
    if primary_model.exists():
        n0, _, _ = pnml_in.apply(str(primary_model))
        primary_labels = {t.label for t in n0.transitions if t.label is not None}
    per_org = {
        org: Counter(x for c in ref for x in c.events) for org, (ref, _) in halves.items()
    }
    pd.DataFrame(
        [
            {
                "rank": i + 1,
                "element": e,
                "reference_events": counts[e],
                "in_primary_activity_set": e in primary_labels,
                **{f"reference_events_{org}": per_org[org][e] for org in sorted(per_org)},
            }
            for i, e in enumerate(alphabet)
        ]
    ).pipe(write_csv, out / "activity_set.csv")
    print(f"activity set: {len(alphabet)} activities, {len(set(alphabet) & primary_labels)} also in the main analysis", flush=True)
    net, im, fm, fp1 = discover(reference, alphabet)
    _, _, _, fp2 = discover(reference, alphabet)
    if fp1 != fp2:
        raise SystemExit("The discovery did not give the same model twice; the held-out reference is not reproducible")
    model_file = out / "reference_model.pnml"
    if model_file.exists():
        saved = pnml_in.apply(str(model_file))
        if model_fingerprint(*saved) != fp1:
            if list(out.glob("local_*.meta.json")):
                raise SystemExit(f"{model_file} differs from the discovered model; use a new output folder")
            atomic(model_file, lambda p: pnml_out.apply(net, im, str(p), final_marking=fm))
    else:
        atomic(model_file, lambda p: pnml_out.apply(net, im, str(p), final_marking=fm))
    net, im, fm = pnml_in.apply(str(model_file))  # names exactly as in the file
    if model_fingerprint(net, im, fm) != fp1:
        raise SystemExit("The saved model differs from the discovered model")
    labels = validate_model(net, im, fm)
    if sorted(labels) != sorted(alphabet):
        raise SystemExit("The discovered model does not have exactly one visible transition per chosen activity")

    # 3. Model check.
    check = rm.check_model(model_file)
    bad = [k for k, v in check["requirements"].items() if v is False]
    if bad or not check["empty_trace"].get("selected_equals_search") or not check.get("pm4py_import_agrees"):
        write_json(out / "model_check.json", check)
        raise SystemExit(f"The discovered model does not meet the input requirements: {bad or 'empty-trace check'}")
    check.update({"model_fingerprint": model_fingerprint(net, im, fm), "discovery_reproduced": True})
    write_json(out / "model_check.json", check)
    print(
        f"model: {check['visible_transitions']} visible and {check['silent_transitions']} silent transitions; "
        f"empty trace D = {check['empty_trace']['D']}, Q = {check['empty_trace']['Q']}",
        flush=True,
    )

    # 4. Evaluation half, one municipality at a time (restartable).  The meta file is
    # written last: a municipality counts as finished only when its meta file exists.
    orgs = sorted(halves)
    wanted = orgs if not a.organization else a.organization
    unknown = sorted(set(wanted) - set(orgs))
    if unknown:
        raise SystemExit(f"Unknown municipality {unknown}; expected some of {orgs}")
    tables, metas = {}, []
    for j, org in enumerate(orgs, start=1):
        table_file, meta_file = out / f"local_{j:03d}.csv", out / f"local_{j:03d}.meta.json"
        if table_file.exists() and meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            # The model is compared by content (names, labels, arcs, markings): PM4Py writes the
            # same model with a different element order, so the file bytes can differ between
            # runs.  Older meta files have no fingerprint; the rules then fix the model, whose
            # discovery is checked to be reproducible in every run.
            if meta.get("rules_sha256") == rules_hash and meta.get("model_fingerprint", fp1) == fp1:
                tables[org] = pd.read_csv(table_file)
                metas.append(meta)
                print(f"{org}: already aligned, reused", flush=True)
                continue
        if org not in wanted:
            continue
        evaluation = halves[org][1]
        print(f"{org}: aligning {len(evaluation)} evaluation cases ...", flush=True)
        t0 = time.perf_counter()
        table, _, meta, details = signatures(evaluation, net, im, fm, cfg["alignment"], details=True)
        write_csv(table, table_file)
        details.insert(1, "organization", org)
        write_csv(details, out / f"case_details_{j:03d}.csv.gz", compression="gzip")
        meta = {
            "organization": org,
            "local_file": table_file.name,
            "rules_sha256": rules_hash,
            "model_sha256": file_sha256(model_file),
            "model_fingerprint": fp1,
            **meta,
        }
        write_json(meta_file, meta)
        tables[org] = table
        metas.append(meta)
        print(f"{org}: {len(evaluation)} evaluation cases aligned in {time.perf_counter() - t0:.0f} s; "
              f"saved {meta_file}", flush=True)
    missing = [o for o in orgs if o not in tables]
    if missing:
        print(f"\nNot yet aligned: {', '.join(missing)}. Run the command again (without --organization "
              "when all are finished) to build the profile.", flush=True)
        return

    # 5. Profile of the evaluation half (main result) and comparison.
    profile_summary = protocol.write_outputs(tables, cfg.get("analysis"), out / "profile")
    heldout = pd.read_csv(out / "profile" / "profile.csv").set_index("element")
    findings = heldout[heldout.label.isin(protocol.FINDINGS)]
    rows = []
    for e, h in findings.iterrows():
        rows.append(
            {
                "element": e,
                "label": h.label,
                "descriptor": h.descriptor,
                "mu": h.mu,
                "p_value": h.p_value,
                "high": "|".join(members(h.H)),
                "low": "|".join(members(h.L)),
                **{f"rate_{org}": r["rate"] for org, r in rates(tables, e).items()},
                **{f"exposed_{org}": r["exposed"] for org, r in rates(tables, e).items()},
            }
        )
    pd.DataFrame(rows).to_csv(out / "heldout_findings.csv", index=False)
    comparison = pd.DataFrame()
    if a.primary.exists():
        primary, primary_tables = primary_profile(a.primary)
        comparison = compare(primary, primary_tables, heldout, tables)
        comparison.to_csv(out / "comparison_with_primary.csv", index=False)

    inside = comparison[comparison.in_heldout_activity_set] if len(comparison) else comparison
    summary = {
        "rules_sha256": rules_hash,
        "split": split_summary.to_dict("records"),
        "activity_set": {
            "size": len(alphabet),
            "also_in_primary_activity_set": len(set(alphabet) & primary_labels),
            "only_in_heldout": sorted(set(alphabet) - primary_labels),
            "only_in_primary": sorted(primary_labels - set(alphabet)),
            "share_of_evaluation_events": sum(
                len(project_case(c, set(alphabet)).events) for _, ev in halves.values() for c in ev
            )
            / max(1, sum(len(c.events) for _, ev in halves.values() for c in ev)),
        },
        "model": {
            "visible_transitions": check["visible_transitions"],
            "silent_transitions": check["silent_transitions"],
            "empty_trace_D": check["empty_trace"]["D"],
            "empty_trace_Q": check["empty_trace"]["Q"],
            "sha256": file_sha256(model_file),
        },
        "evaluation": [
            {
                "organization": m["organization"],
                "cases": m["cases"],
                "mean_trace_fitness": m.get("mean_trace_fitness"),
                "log_fitness": m.get("log_fitness"),
                "fitness_valid": m.get("fitness_valid"),
                "max_silent_moves": m.get("max_silent_moves"),
                "alignment_seconds": m.get("alignment_seconds"),
            }
            for m in metas
        ],
        "profile": profile_summary,
        "heldout_findings": {e: r.label for e, r in findings.iterrows()},
        "primary_findings": {
            "total": int(len(comparison)),
            "outside_heldout_activity_set": comparison.element[~comparison.in_heldout_activity_set].tolist()
            if len(comparison)
            else [],
            "label_retained": inside.element[inside.label_retained.astype(bool)].tolist() if len(inside) else [],
            "organization_specific_with_all_primary_high_retained": inside.element[
                inside.primary_high_retained.eq(True)
            ].tolist()
            if len(inside)
            else [],
        },
        "seconds": time.perf_counter() - t_start,
    }
    write_json(out / "summary.json", summary)

    print("\nResult (evaluation half, held-out reference)")
    print(f"  labels: {profile_summary['labels']}")
    for e, r in findings.iterrows():
        print(f"  finding: {e}  {r.label}  mu = {r.mu:.3f}  high: {', '.join(members(r.H)) or '-'}")
    if len(comparison):
        print("Findings of the main analysis (code/0)")
        for r in comparison.itertuples():
            if not r.in_heldout_activity_set:
                print(f"  {r.element}: outside the held-out activity set")
            else:
                extra = ""
                if r.primary_label == protocol.ORG_SPECIFIC:
                    extra = f", primary high-rate municipalities kept: {bool(r.primary_high_retained)}"
                print(f"  {r.element}: {r.primary_label} -> {r.heldout_label} (mu {r.heldout_mu:.3f}){extra}")
    print(f"\nDone in {summary['seconds'] / 60:.1f} minutes. Send summary.json, comparison_with_primary.csv, "
          "heldout_findings.csv, activity_set.csv, model_check.json and profile/profile.csv.")


if __name__ == "__main__":
    main()
