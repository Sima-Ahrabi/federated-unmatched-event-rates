"""BPI 2012: certification, controlled experiments (RQ1, RQ3) and random-assignment control (RQ2).

Run from the repository root, in this order:
    python run_bpi2012.py certify                      # certification of the 51 activity-edit pairs
    python run_bpi2012.py targets                      # select the design targets (checked against data/bpi2012/targets.json)
    python run_bpi2012.py controlled --type B2 --seed 101   # one federation type and seed (6 types x 10 seeds)
    python run_bpi2012.py align-evaluation             # align the 9,161 evaluation cases once
    python run_bpi2012.py random-assignment --type B2  # 1,000 random partitions of one type (no new alignment)
    python run_bpi2012.py threshold-grid               # labels of the controlled runs on the threshold grid
    python run_bpi2012.py summarize                    # summary tables

`sample` recreates the list of 1,000 fitting reference cases used for certification
(data/bpi2012/certification_sample_ids.txt) and checks that it is unchanged.
Outputs are written to runs/bpi2012/.  Every output folder has a status.json; a
folder that already exists is never overwritten.
"""

from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import traceback

import numpy as np
import pandas as pd

from fedexp import protocol
from fedexp import __version__ as CODE_VERSION
from fedexp.data import read_source, inject_design, inject_paired
from fedexp.benchmark import (
    TYPES,
    DESIGNS,
    CONTROLLED_SEEDS,
    RANDOM_SEEDS,
    stream,
    virtual_partition,
    select_designs,
    design_spec,
    truth_tables,
    predicted_probability,
    partition_case_tables,
    prepare_case_matrix,
    summarize_partitions,
    lambda_case_attribution,
    grid_conditions,
    relabel_profile,
    summarize_threshold_grid,
)
from fedexp.certification import certify_pairs
from fedexp.stack import require_stack, file_sha256

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/raw/bpi2012/BPI_Challenge_2012.xes.gz"
MODEL = ROOT / "data/bpi2012/reference_model.pnml"
SPLIT = ROOT / "data/bpi2012/split_manifest.csv"
CLEAN = ROOT / "data/bpi2012/clean_base_ids.txt"
SAMPLE = ROOT / "data/bpi2012/certification_sample_ids.txt"
TARGETS = ROOT / "data/bpi2012/targets.json"
REQUIRED = ROOT / "data/required_inputs.json"
OUT = ROOT / "runs/bpi2012"
ALIGNMENT = {
    "policy": "canonical",
    "tie_salt": 0,
    "lp_solver": "cvxopt",
    "timeout_per_trace": None,
    "timeout_per_log": None,
    "variant_cache": True,
    "save_alignments": False,
}
INPUT = {
    "activity": "concept:name",
    "order": "source",
    "keep_lifecycle": "COMPLETE",
    "include_regex": r"(A|O)_.*",
}


def json_dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str, allow_nan=False), encoding="utf-8")


def check_inputs(names):
    """Stop if a fixed input is missing or differs from its SHA-256 in data/required_inputs.json."""
    expected = json.loads(REQUIRED.read_text(encoding="utf-8"))
    hashes = {}
    for name in names:
        path = ROOT / name
        if not path.is_file() or file_sha256(path) != expected[name]:
            raise RuntimeError(f"Missing or changed input file: {name} (see data/README.md)")
        hashes[name] = expected[name]
    return hashes


def provenance(command):
    """Check the inputs and the software environment; return a record for the outputs."""
    inputs = check_inputs(
        [
            "data/raw/bpi2012/BPI_Challenge_2012.xes.gz",
            "data/bpi2012/reference_model.pnml",
            "data/bpi2012/split_manifest.csv",
        ]
    )
    stack = require_stack(ALIGNMENT)
    return {"command": command, "code_version": CODE_VERSION, "inputs_sha256": inputs, "stack": stack}


def load_inputs():
    from fedexp.workflow import load_reference_model

    if not (DATA.is_file() and MODEL.is_file() and SPLIT.is_file()):
        raise FileNotFoundError("BPI 2012 log, reference model or split is missing")
    cases, _ = read_source(DATA, {}, INPUT, 0)
    if len(cases) != 13087:
        raise RuntimeError(f"Unexpected BPI 2012 case count: {len(cases)}; expected 13087")
    split = pd.read_csv(SPLIT, dtype=str)
    if len(split) != len(cases) or split.case_uid.duplicated().any():
        raise RuntimeError("Reference/evaluation split has duplicates or wrong case count")
    if set(split.case_uid) != set(c.uid for c in cases):
        raise RuntimeError("Source cases differ from the fixed split")
    refids = set(split.loc[split.role == "training", "case_uid"])
    evalids = set(split.loc[split.role == "evaluation", "case_uid"])
    if len(refids) != 3926 or len(evalids) != 9161 or refids & evalids:
        raise RuntimeError("The BPI 2012 split must have 3926 reference and 9161 evaluation cases")
    train = [c for c in cases if c.uid in refids]
    evaluation = [c for c in cases if c.uid in evalids]
    net, im, fm, _ = load_reference_model({"path": str(MODEL)}, ROOT)
    labels = sorted(t.label for t in net.transitions if t.label is not None)
    if len(labels) != 17 or len(set(labels)) != 17:
        raise RuntimeError("The BPI 2012 model needs 17 distinct visible activities")
    return train, evaluation, (net, im, fm), labels


def verify_clean(evaluation):
    """The clean base: the 8,022 evaluation cases that fit the reference model."""
    if not CLEAN.exists():
        raise FileNotFoundError(f"Clean base ID list missing: {CLEAN}")
    ids = {x.strip() for x in CLEAN.read_text(encoding="utf-8").splitlines() if x.strip()}
    if len(ids) != 8022:
        raise RuntimeError(f"Expected 8022 clean-base IDs; got {len(ids)}")
    clean = [c for c in evaluation if c.original_id in ids]
    if len(clean) != 8022 or {c.original_id for c in clean} != ids:
        raise RuntimeError("Clean-base IDs differ from the evaluation cases")
    return clean


def prepare_sample():
    """Recreate the deterministic sample of 1,000 fitting reference cases."""
    from fedexp.certification import clean_reference_sample
    from fedexp.diagnosis import FitOracle

    require_stack(ALIGNMENT)
    train, _, (net, im, fm), _ = load_inputs()
    clean = clean_reference_sample(train, FitOracle(net, im, fm, ALIGNMENT), 1000)
    if len(clean) != 1000:
        raise RuntimeError("Cannot obtain 1000 fitting reference cases")
    ids = [c.uid for c in clean]
    if SAMPLE.exists() and SAMPLE.read_text(encoding="utf-8").splitlines() != ids:
        raise RuntimeError(f"The recreated sample differs from {SAMPLE}; the file is not overwritten.")
    SAMPLE.write_text("\n".join(ids) + "\n", encoding="utf-8")
    print(f"Sample: {len(ids)} distinct fitting reference cases; SHA-256 {file_sha256(SAMPLE)}")


def certified_sample(train):
    check_inputs(["data/bpi2012/certification_sample_ids.txt"])
    ids = SAMPLE.read_text(encoding="utf-8").splitlines()
    index = {c.uid: c for c in train}
    if len(ids) != 1000 or len(set(ids)) != 1000 or any(i not in index for i in ids):
        raise RuntimeError("The certification sample has invalid case IDs")
    return [index[i] for i in ids]


def run_certify():
    prov = provenance("certify")
    train, _, model, labels = load_inputs()
    sample = certified_sample(train)
    df = certify_pairs(sample, *model, ALIGNMENT, labels)
    out = OUT / "certification"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "certification.csv", index=False)
    json_dump(out / "provenance.json", prov)
    json_dump(
        out / "status.json",
        {
            "status": "completed",
            "pairs": len(df),
            "certified": int(df.certified.sum()),
            "salts": [0, 1, 2, 3, 4],
        },
    )
    print(f'Saved {len(df)} pairs: {out / "certification.csv"}')


def run_targets():
    path = OUT / "certification/certification.csv"
    if not path.is_file():
        raise RuntimeError("Run certify first")
    table = pd.read_csv(path)
    if len(table) != 51:
        raise ValueError("Certification should contain 17 x 3 pairs")
    targets = select_designs(table)
    if TARGETS.exists():
        saved = json.loads(TARGETS.read_text(encoding="utf-8"))
        if saved["targets"] != targets:
            raise RuntimeError(f"The selected targets differ from {TARGETS}; the file is not overwritten")
        print("The selected targets equal data/bpi2012/targets.json")
    else:
        json_dump(
            TARGETS,
            {
                "targets": targets,
                "certification_sha256": file_sha256(path),
                "rule": "descending eligible share, distinct certified R targets; H = R-sys, D = R-org; fixed E",
            },
        )
    print(json.dumps(targets, indent=2))


def get_targets():
    if not TARGETS.is_file():
        raise RuntimeError("Run certify and targets first")
    return json.loads(TARGETS.read_text(encoding="utf-8"))["targets"]


def expected_roles(name, targets):
    if name == "R":
        return {
            "R-org": protocol.ORG_SPECIFIC,
            "R-sys": protocol.SYSTEMATIC,
            "R-mod": protocol.MODERATE,
            "R-stb": protocol.STABLE,
        }
    if name == "D":
        return {"D-org": protocol.ORG_SPECIFIC}
    if name == "H":
        return {"H": protocol.SYSTEMATIC}
    if name == "E_common":
        return {"E-A": protocol.SYSTEMATIC, "E-O": protocol.STABLE}
    if name == "E_split":
        return {"E-A": protocol.ORG_SPECIFIC, "E-O": protocol.ORG_SPECIFIC}
    raise ValueError(name)


def local_measure(changed, model, folder, E=False):
    """The local step of every virtual organization (simulated in one program)."""
    from fedexp.diagnosis import signatures
    from fedexp.workflow import organization_precision

    net, im, fm = model
    tables, details, meta = {}, [], []
    for org, cs in sorted(changed.items()):
        table, _, info, d = signatures(cs, net, im, fm, ALIGNMENT, details=True)
        tables[org] = table
        info = {**info, "organization": org}
        if E:
            info["etc_precision"] = float(organization_precision(cs, net, im, fm))
        meta.append(info)
        d.insert(1, "organization", org)
        details.append(d)
        table.to_csv(folder / f"local_{org}.csv", index=False)
        d.to_csv(folder / f"case_details_{org}.csv.gz", index=False)
    return tables, pd.concat(details, ignore_index=True), meta


def observed_and_true(groups, changed, manifest, model, labels, folder, E=False):
    measured, details, metadata = local_measure(changed, model, folder, E)
    observed = protocol.federated_profile(measured)
    truth = protocol.federated_profile(truth_tables(groups, manifest, labels))
    observed.to_csv(folder / "profile.csv", index=False)
    truth.to_csv(folder / "realized_reference_profile.csv", index=False)
    protocol.local_rates(measured).to_csv(folder / "local_rates.csv", index=False)
    attr, summary = lambda_case_attribution(manifest, details)
    attr.to_csv(folder / "attribution_cases.csv.gz", index=False)
    json_dump(folder / "attribution_summary.json", summary)
    by_target = {
        target: {
            "modified_cases": len(rows),
            "lambda_attribution_rate": float(rows.lambda_attributed.mean()),
            "isolated_attribution_rate": float(rows.isolated_attribution.mean()),
        }
        for target, rows in attr.groupby("target")
    }
    json_dump(folder / "attribution_per_target.json", by_target)
    json_dump(folder / "organization_metadata.json", metadata)
    return observed.set_index("element"), truth.set_index("element"), measured, by_target, metadata


def run_controlled(ftype, seed):
    if ftype not in TYPES or seed not in CONTROLLED_SEEDS:
        raise ValueError("Unknown federation type or seed")
    prov = provenance("controlled")
    targets = get_targets()
    _, evaluation, model, labels = load_inputs()
    clean = verify_clean(evaluation)
    groups = virtual_partition(clean, ftype, seed)
    folder = OUT / "controlled" / ftype / str(seed)
    if folder.exists():
        raise RuntimeError(f"Output already exists: {folder}")
    folder.mkdir(parents=True)
    json_dump(folder / "status.json", {"status": "incomplete", "type": ftype, "seed": seed})
    try:
        from fedexp.diagnosis import FitOracle

        oracle = FitOracle(*model, ALIGNMENT)
        partition_rows = [{"case_uid": c.uid, "organization": org} for org, cs in groups.items() for c in cs]
        pd.DataFrame(partition_rows).to_csv(folder / "partition.csv", index=False)
        allrows = []
        case_pairs = {}
        for name in DESIGNS:
            sub = folder / name
            sub.mkdir()
            spec = design_spec(name, targets, ftype, seed)
            if name == "E_split":
                changed, manifest, summary = inject_paired(groups, case_pairs["E_common"], spec, oracle)
            else:
                changed, manifest, summary = inject_design(
                    groups, spec, seed, oracle, stream_seed=stream(seed, ftype, name, "injection")
                )
            if name == "E_common":
                case_pairs[name] = manifest
            if manifest.case_uid.duplicated().any() or manifest.modified.sum() > len(clean):
                raise RuntimeError("Injection manifest invalid")
            manifest.to_csv(sub / "injection_manifest.csv", index=False)
            summary.to_csv(sub / "injection_summary.csv", index=False)
            obs, truth, tables, attr, metadata = observed_and_true(
                groups, changed, manifest, model, labels, sub, name.startswith("E_")
            )
            roles = expected_roles(name, targets)
            J = int(obs.J.iloc[0])
            for role, expected in roles.items():
                target = targets[name][role]
                exposures = []
                q = []
                for org in sorted(groups):
                    exposure = int(sum(target in c.events for c in groups[org]))
                    exposures.append(exposure)
                    matched = summary[(summary.organization == org) & (summary.target == target)]
                    # The paired E designs edit 20 % of ALL cases in the organizations of the
                    # target's half (E_common: all organizations); convert to exposed cases.
                    if name.startswith("E_"):
                        selected = (
                            (role == "E-A")
                            if name == "E_common"
                            else (
                                (role == "E-A" and int(org[1:]) <= len(groups) // 2)
                                or (role == "E-O" and int(org[1:]) > len(groups) // 2)
                            )
                        )
                        desired = 0.20 * len(groups[org]) if selected else 0
                        q.append(desired / exposure if exposure else 0)
                    else:
                        q.append(float(matched.requested_rate.iloc[0]) if len(matched) else 0.0)
                # Binomial prediction of the designed label (2000 draws, seed 11).
                predicted = predicted_probability(
                    exposures, q, J, expected, draws=2000, mc_draws=10000, seed=11
                )
                # Attribution of each target separately.
                role_attr = attr.get(
                    target,
                    {"lambda_attribution_rate": None, "isolated_attribution_rate": None, "modified_cases": 0},
                )
                allrows.append(
                    {
                        "federation_type": ftype,
                        "seed": seed,
                        "design": name,
                        "role": role,
                        "target": target,
                        "expected_label": expected,
                        "observed_label": obs.loc[target, "label"],
                        "realized_truth_label": truth.loc[target, "label"],
                        "recovered": bool(obs.loc[target, "label"] == expected),
                        "realized_truth_agreement": bool(
                            obs.loc[target, "label"] == truth.loc[target, "label"]
                        ),
                        "predicted_probability": predicted,
                        "attribution_rate": role_attr["lambda_attribution_rate"],
                        "isolated_attribution_rate": role_attr["isolated_attribution_rate"],
                        "target_modified_cases": role_attr["modified_cases"],
                        "mc_draws_prediction": 10000,
                        "draws_prediction": 2000,
                    }
                )
            off = obs.loc[~obs.index.isin([i["target"] for i in spec["injections"]])]
            off.to_csv(sub / "non_target_elements.csv")
            flagged = off[off.label.isin(protocol.NON_STABLE)]
            json_dump(
                sub / "non_target_metrics.json",
                {
                    "non_target_elements": len(off),
                    "off_target_nonstable": len(flagged),
                    "off_target_org_specific_or_systematic": list(
                        flagged[flagged.label.isin(protocol.FINDINGS)].index
                    ),
                },
            )
            json_dump(sub / "provenance.json", prov)
            print(f"{ftype} seed {seed} {name}: {int(manifest.modified.sum())} edited; complete", flush=True)
        pd.DataFrame(allrows).to_csv(folder / "recovery.csv", index=False)
        json_dump(folder / "provenance.json", prov)
        json_dump(
            folder / "status.json",
            {"status": "completed", "type": ftype, "seed": seed, "designs": list(DESIGNS)},
        )
    except BaseException:
        json_dump(folder / "status.json", {"status": "failed", "traceback": traceback.format_exc()})
        raise


def run_align_evaluation():
    """Align all 9,161 evaluation cases once, with their natural deviations."""
    prov = provenance("align-evaluation")
    from fedexp.diagnosis import signatures

    _, evaluation, model, labels = load_inputs()
    out = OUT / "random_assignment"
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "aligned_case_details.csv.gz"
    if cache.exists():
        raise RuntimeError(f"{cache} already exists")
    table, results, meta, details = signatures(evaluation, *model, ALIGNMENT, details=True)
    if len(details) != 9161 or len(results) != 9161:
        raise RuntimeError("Incomplete alignment of the evaluation cases")
    table.to_csv(out / "pooled_counts.csv", index=False)
    details.to_csv(cache, index=False)
    json_dump(
        out / "aligned_cache_metadata.json",
        {
            "case_count": len(details),
            "case_details_sha256": file_sha256(cache),
            "model_sha256": file_sha256(MODEL),
            "labels": labels,
            "stack": prov["stack"],
            "case_alignment_meta": meta,
            "status": "aligned_complete",
        },
    )
    print(f"Aligned once: {len(details)} cases; {cache}")


def load_case_cache():
    out = OUT / "random_assignment"
    cache = out / "aligned_case_details.csv.gz"
    meta = out / "aligned_cache_metadata.json"
    if not meta.exists() or not cache.exists():
        raise RuntimeError("Run align-evaluation first")
    info = json.loads(meta.read_text(encoding="utf-8"))
    if (
        info.get("status") != "aligned_complete"
        or info["case_details_sha256"] != file_sha256(cache)
        or info["model_sha256"] != file_sha256(MODEL)
    ):
        raise RuntimeError("The stored case details or the model have changed; stop")
    details = pd.read_csv(cache, keep_default_na=False)
    if len(details) != 9161 or details.case_uid.duplicated().any():
        raise RuntimeError("The stored case details are incomplete")
    return details, info["labels"]


def run_random_assignment(ftype):
    """1,000 random partitions of the stored case results (no new alignment)."""
    if ftype not in TYPES:
        raise ValueError(ftype)
    prov = provenance("random-assignment")
    details, labels = load_case_cache()
    parsed = prepare_case_matrix(details, labels)
    out = OUT / "random_assignment" / ftype
    if out.exists():
        raise RuntimeError(f"Output already exists: {out}")
    out.mkdir(parents=True)
    json_dump(out / "status.json", {"status": "incomplete"})
    try:
        partrows = []
        elementrows = []
        gridrows = []
        for seed in RANDOM_SEEDS:
            tables = partition_case_tables(details, labels, ftype, seed, parsed=parsed)
            profile = protocol.federated_profile(tables)
            for condition in grid_conditions():
                reclassified = relabel_profile(
                    profile, condition["low"], condition["high"], condition["alpha"]
                )
                gridrows.append(
                    {
                        "federation_type": ftype,
                        "seed": seed,
                        **condition,
                        "false_alarm": bool((reclassified.label == protocol.ORG_SPECIFIC).any()),
                        "any_unequal": bool((reclassified.descriptor == "unequal").any()),
                    }
                )
            assessed = profile[profile.label != protocol.NOT_ASSESSABLE]
            methods = Counter(assessed.test)
            row = {
                "federation_type": ftype,
                "seed": seed,
                "false_alarm": bool((profile.label == protocol.ORG_SPECIFIC).any()),
                "any_unequal": bool((profile.descriptor == "unequal").any()),
                "assessable_tests": len(assessed),
                "asymptotic_tests": sum(v for k, v in methods.items() if k == "asymptotic"),
                "fisher_tests": sum(v for k, v in methods.items() if k == "fisher"),
                "monte_carlo_tests": sum(v for k, v in methods.items() if k.startswith("monte_carlo")),
            }
            partrows.append(row)
            for r in profile.itertuples():
                elementrows.append(
                    {
                        "federation_type": ftype,
                        "seed": seed,
                        "indicator": "lambda",
                        "element": r.element,
                        "label": r.label,
                        "descriptor": r.descriptor,
                        "p_value": r.p_value,
                        "alpha_adj": r.alpha_adj,
                        "method": r.test,
                        "p_below_0_05": bool(r.p_value < 0.05),
                        "p_below_alpha_adj": bool(r.p_value < r.alpha_adj),
                    }
                )
            if (seed - 10000) % 100 == 0:
                print(f"{ftype}: {seed-10000}/1000", flush=True)
        part = pd.DataFrame(partrows)
        part.to_csv(out / "partitions.csv", index=False)
        pd.DataFrame(elementrows).to_csv(out / "element_tests.csv.gz", index=False)
        summarize_partitions(part, 1000).to_csv(out / "false_alarm_summary.csv", index=False)
        pd.DataFrame(gridrows).to_csv(out / "threshold_grid_flags.csv.gz", index=False)
        grp = pd.DataFrame(gridrows).groupby(["kind", "low", "high", "alpha"], as_index=False)
        grp.agg(
            false_alarm_count=("false_alarm", "sum"),
            unequal_count=("any_unequal", "sum"),
            partitions=("seed", "count"),
        ).to_csv(out / "threshold_grid_summary.csv", index=False)
        # Per-activity significance, among the partitions in which the activity is assessable.
        edf = pd.DataFrame(elementrows)

        def agg(g):
            valid = g[g.method != "not assessable"]
            return pd.Series(
                {
                    "assessable_partitions": len(valid),
                    "p_below_0_05_share": float(valid.p_below_0_05.mean()) if len(valid) else float("nan"),
                    "p_below_adjusted_share": (
                        float(valid.p_below_alpha_adj.mean()) if len(valid) else float("nan")
                    ),
                }
            )

        edf.groupby(["indicator", "element"]).apply(agg, include_groups=False).reset_index().to_csv(
            out / "per_element_calibration.csv", index=False
        )
        json_dump(out / "provenance.json", prov)
        json_dump(out / "status.json", {"status": "completed", "partitions": 1000, "case_realignments": 0})
    except BaseException:
        json_dump(out / "status.json", {"status": "failed", "traceback": traceback.format_exc()})
        raise


def run_threshold_grid():
    """Labels of the controlled runs on the threshold grid, compared with the reference
    obtained by applying the same rule to the realized (integer) injection counts.

    This is a secondary result; the recovery of the designed labels at the primary
    thresholds is unchanged.
    """
    records = []
    for ftype in TYPES:
        for seed in CONTROLLED_SEEDS:
            parent = OUT / "controlled" / ftype / str(seed)
            statusfile = parent / "status.json"
            if not statusfile.is_file() or json.loads(statusfile.read_text()).get("status") != "completed":
                raise RuntimeError(f"Controlled run incomplete for {ftype} seed {seed}")
            recovery = pd.read_csv(parent / "recovery.csv")
            for design in DESIGNS:
                base = parent / design
                observed = pd.read_csv(base / "profile.csv")
                realized = pd.read_csv(base / "realized_reference_profile.csv")
                if observed.element.duplicated().any() or realized.element.duplicated().any():
                    raise RuntimeError(f"Duplicate activities in the profiles: {base}")
                if set(observed.element) != set(realized.element):
                    raise RuntimeError(f"Observed and reference activity sets differ: {base}")
                primary = observed.set_index("element")["label"]
                roles = recovery[recovery.design == design]
                for c in grid_conditions():
                    o = relabel_profile(observed, c["low"], c["high"], c["alpha"]).set_index("element")
                    t = relabel_profile(realized, c["low"], c["high"], c["alpha"]).set_index("element")
                    for role in roles.itertuples(index=False):
                        label = o.loc[role.target, "label"]
                        reference = t.loc[role.target, "label"]
                        records.append(
                            {
                                "federation_type": ftype,
                                "seed": seed,
                                "design": design,
                                "role": role.role,
                                "element": role.target,
                                **c,
                                "observed_label": label,
                                "realized_reference_label": reference,
                                "observed_agrees_with_realized_reference": bool(label == reference),
                                "primary_label_unchanged": bool(label == primary.loc[role.target]),
                            }
                        )
    if not records:
        raise RuntimeError("No target records available")
    detailed = pd.DataFrame.from_records(records)
    aggregate = summarize_threshold_grid(detailed, expected_seeds=CONTROLLED_SEEDS)
    out = OUT / "threshold_grid"
    out.mkdir(parents=True, exist_ok=True)
    detailed.to_csv(out / "observed_vs_realized.csv.gz", index=False)
    aggregate.to_csv(out / "agreement_summary.csv", index=False)
    json_dump(
        out / "status.json",
        {
            "status": "completed",
            "grid_points": int(detailed[["kind", "low", "high", "alpha"]].drop_duplicates().shape[0]),
            "rows": len(detailed),
            "summary_rows": len(aggregate),
        },
    )
    print(f"Threshold grid completed: {len(detailed)} rows, {len(aggregate)} summary rows")


def summarize():
    """Summary tables; only when all controlled and random-assignment runs are completed."""
    all_runs = []
    fitness = []
    off = []
    summaries = []
    for ftype in TYPES:
        for seed in CONTROLLED_SEEDS:
            parent = OUT / "controlled" / ftype / str(seed)
            statusfile = parent / "status.json"
            if not statusfile.is_file() or json.loads(statusfile.read_text()) != {
                "status": "completed",
                "type": ftype,
                "seed": seed,
                "designs": list(DESIGNS),
            }:
                raise RuntimeError(f"Controlled run incomplete for {ftype} seed {seed}")
            all_runs.append(pd.read_csv(parent / "recovery.csv"))
            for design in DESIGNS:
                stat = json.loads((parent / design / "non_target_metrics.json").read_text())
                off.append(
                    {
                        "federation_type": ftype,
                        "seed": seed,
                        "design": design,
                        "non_target_elements": stat["non_target_elements"],
                        "off_target_nonstable": stat["off_target_nonstable"],
                        "off_target_org_specific_or_systematic": len(
                            stat["off_target_org_specific_or_systematic"]
                        ),
                    }
                )
            e1 = json.loads((parent / "E_common" / "organization_metadata.json").read_text())
            e2 = json.loads((parent / "E_split" / "organization_metadata.json").read_text())
            for a, b in zip(e1, e2):
                if a["organization"] != b["organization"]:
                    raise RuntimeError("E paired organizations differ")
                fitness.append(
                    {
                        "federation_type": ftype,
                        "seed": seed,
                        "organization": a["organization"],
                        "delta_mean_trace_fitness": float(b["mean_trace_fitness"])
                        - float(a["mean_trace_fitness"]),
                        "delta_log_fitness": float(b["log_fitness"]) - float(a["log_fitness"]),
                        "delta_etc_precision": float(b["etc_precision"]) - float(a["etc_precision"]),
                    }
                )
        pst = OUT / "random_assignment" / ftype / "status.json"
        if not pst.exists() or json.loads(pst.read_text()).get("status") != "completed":
            raise RuntimeError(f"Random assignment incomplete for {ftype}")
        summaries.append(pd.read_csv(OUT / "random_assignment" / ftype / "false_alarm_summary.csv"))
    df = pd.concat(all_runs, ignore_index=True)
    if len(df) != 6 * 10 * 10:  # 4 R + 1 D + 1 H + 2 E_common + 2 E_split
        raise RuntimeError("Recovery rows do not match the 600 expected target assessments")
    osum = pd.DataFrame(off)
    by_target = []
    cells = []
    for (design, role), g in df.groupby(["design", "role"]):
        count = int(g.recovered.sum())
        n = len(g)
        lo, hi = protocol.clopper_pearson(count, n)
        by_target.append(
            {
                "design": design,
                "role": role,
                "n": n,
                "recovered": count,
                "recovery_rate": count / n,
                "ci95_low": lo,
                "ci95_high": hi,
                "realized_truth_agreement": float(g.realized_truth_agreement.mean()),
            }
        )
        for ftype, c in g.groupby("federation_type"):
            cells.append(
                {
                    "design": design,
                    "role": role,
                    "federation_type": ftype,
                    "n_seeds": len(c),
                    "recovered": int(c.recovered.sum()),
                    "predicted_probability_mean": float(c.predicted_probability.mean()),
                    "predicted_probability_min": float(c.predicted_probability.min()),
                    "predicted_probability_max": float(c.predicted_probability.max()),
                }
            )
    fit = pd.DataFrame(fitness)
    fit["fitness_equal_within_001"] = (fit.delta_mean_trace_fitness.abs() <= 0.001) & (
        fit.delta_log_fitness.abs() <= 0.001
    )
    paired = (
        fit.groupby(["federation_type", "seed"])
        .fitness_equal_within_001.all()
        .reset_index()
        .groupby("federation_type")
        .fitness_equal_within_001.agg(["sum", "count"])
        .reset_index()
    )
    out = OUT / "summary"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "recovery.csv", index=False)
    pd.DataFrame(by_target).to_csv(out / "recovery_by_target.csv", index=False)
    pd.DataFrame(cells).to_csv(out / "recovery_by_type.csv", index=False)
    osum.to_csv(out / "non_target_labels.csv", index=False)
    fit.to_csv(out / "paired_fitness.csv", index=False)
    paired.to_csv(out / "paired_fitness_by_type.csv", index=False)
    pd.concat(summaries, ignore_index=True).to_csv(out / "random_assignment_summary.csv", index=False)
    json_dump(
        out / "status.json",
        {
            "status": "completed",
            "controlled_design_runs": 300,
            "target_assessments": len(df),
            "random_partitions": 6000,
        },
    )
    print(f"Summary tables: {out}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "action",
        choices=[
            "sample",
            "certify",
            "targets",
            "controlled",
            "align-evaluation",
            "random-assignment",
            "threshold-grid",
            "summarize",
        ],
    )
    parser.add_argument("--type", choices=TYPES)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.action in ("controlled", "random-assignment") and not args.type:
        parser.error("--type required")
    if args.action == "controlled" and args.seed is None:
        parser.error("--seed required")
    if args.action == "sample":
        prepare_sample()
    elif args.action == "certify":
        run_certify()
    elif args.action == "targets":
        run_targets()
    elif args.action == "controlled":
        run_controlled(args.type, args.seed)
    elif args.action == "align-evaluation":
        run_align_evaluation()
    elif args.action == "random-assignment":
        run_random_assignment(args.type)
    elif args.action == "threshold-grid":
        run_threshold_grid()
    elif args.action == "summarize":
        summarize()


if __name__ == "__main__":
    main()
