"""The federated workflow in three separate steps (one process per organization).

  1. prepare   (coordinator)  : fix the shared reference model and the rules; create the run
                                folder.  It reads only the model and the configuration, never
                                an event log.
  2. local     (organization) : read only this organization's own log; order, project and
                                align all its cases; write its count table, manifest and meta
                                file (shared with the aggregator) and its case details (kept
                                locally).  It stops before aligning if the software
                                environment is not the required one.
  3. finalize  (aggregator)   : check that every organization sent a table with a valid
                                manifest that matches the shared configuration, then build the
                                federated profile (aggregator.py).  No event data are read.

Usage:
  python local_step.py prepare  configs/bpi2015/code_0.yaml           # prints the run folder
  python local_step.py local    <run folder> --organization BPIC15_2  # once per organization
  python local_step.py finalize <run folder>

Files in the run folder:
  shared with the aggregator : local_<j>.csv, local_<j>.manifest.json, local_<j>.meta.json
  kept by organization j     : case_details_<j>.csv.gz, local_<j>.provenance.json
  aggregator output          : local_metadata.json, organization_summary.csv,
                               federation_summary.json, profile/
"""

import argparse
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from pm4py.objects.petri_net.importer import importer as pnml_in
from pm4py.objects.petri_net.exporter import exporter as pnml_out

import aggregator
from fedexp.data import read_source
from fedexp.diagnosis import signatures, validate_model, model_fingerprint
from fedexp.stack import require_stack, software_stack, file_sha256
from fedexp.workflow import (
    config,
    resolve,
    write_json,
    local_manifest,
    load_reference_model,
    environment_record,
    organization_precision,
    organization_summary_fields,
    expected_manifest_fields,
    federation_fitness,
)


def check_federation_config(cfg):
    """Every source must belong to a named organization."""
    if any(not spec.get("organization") for spec in cfg["sources"]):
        raise SystemExit("local_step.py: every source needs a fixed organization name")


def check_input(path, expected, what):
    """Stop if an input file is missing or differs from the SHA-256 in the configuration."""
    if not path.is_file():
        raise SystemExit(f"{what} not found: {path}")
    if expected is not None and file_sha256(path) != str(expected).lower():
        raise SystemExit(f"{what} differs from the expected file (SHA-256 mismatch): {path}")


def prepare(cfg_path):
    cfg_path = Path(cfg_path).resolve()
    cfg = config(cfg_path)
    check_federation_config(cfg)
    base = cfg_path.parent
    model_path = resolve(base, cfg["model"]["path"])
    check_input(model_path, cfg["model"].get("sha256"), "Model")  # only the model, never a log
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = resolve(base, cfg.get("output_dir", "../../runs")) / f"{cfg['name']}_{stamp}_{uuid.uuid4().hex[:6]}"
    out.mkdir(parents=True)
    write_json(
        out / "status.json", {"status": "running", "mode": "local_step (one process per organization)"}
    )
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    # Relative to the run folder, so the folder can be moved together with the repository.
    write_json(
        out / "prepare_info.json",
        {
            "config": os.path.relpath(str(cfg_path), str(out)),
            "config_base": os.path.relpath(str(base), str(out)),
        },
    )
    write_json(out / "environment_coordinator.json", environment_record(cfg["alignment"]))
    net, im, fm, metadata = load_reference_model(cfg["model"], base)
    validate_model(net, im, fm)
    pnml_out.apply(net, im, str(out / "reference_model.pnml"), final_marking=fm)
    net, im, fm = pnml_in.apply(str(out / "reference_model.pnml"))  # names exactly as in the file
    labels = validate_model(net, im, fm)
    metadata.update(
        {
            "places": len(net.places),
            "transitions": len(net.transitions),
            "invisible_transitions": sum(t.label is None for t in net.transitions),
            "arcs": len(net.arcs),
            "visible_labels": labels,
            "saved_model_sha256": file_sha256(out / "reference_model.pnml"),
            "model_fingerprint": model_fingerprint(net, im, fm),
            "logs_read_by_prepare": 0,
        }
    )
    write_json(out / "model_metadata.json", metadata)
    orgs = sorted({spec["organization"] for spec in cfg["sources"]})
    write_json(out / "organizations.json", orgs)
    print(out)
    return out


def local(run, organization):
    run = Path(run).resolve()
    info = json.loads((run / "prepare_info.json").read_text())
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    base = (run / info["config_base"]).resolve()
    orgs = json.loads((run / "organizations.json").read_text())
    if organization not in orgs:
        raise SystemExit(f"Unknown organization {organization}; expected one of {orgs}")
    require_stack(cfg["alignment"])  # stop before reading or aligning
    j = orgs.index(organization) + 1
    # Read only this organization's source(s).  The source index is the position in the
    # configuration, so case identifiers are the same in every run.
    cases, inputs = [], []
    for i, spec in enumerate(cfg["sources"]):
        if spec.get("organization") != organization:
            continue
        path = resolve(base, spec["path"])
        check_input(path, spec.get("sha256"), f"Event log of {organization}")
        cs, _ = read_source(path, spec, cfg["input"], i)
        cases.extend(cs)
        inputs.append({"path": str(path), "sha256": file_sha256(path)})
    if not cases:
        raise SystemExit(f"{organization}: no cases")
    net, im, fm = pnml_in.apply(str(run / "reference_model.pnml"))
    t0 = time.perf_counter()
    table, results, meta, details = signatures(cases, net, im, fm, cfg["alignment"], details=True)
    table_file = run / f"local_{j:03d}.csv"
    table.to_csv(table_file, index=False)
    details.insert(1, "organization", organization)
    details.to_csv(run / f"case_details_{j:03d}.csv.gz", index=False)  # stays local
    if cfg.get("precision_local", False):
        start = time.perf_counter()
        meta["etc_precision"] = organization_precision(cases, net, im, fm)
        meta["precision_seconds"] = time.perf_counter() - start
    write_json(
        run / f"local_{j:03d}.manifest.json",
        local_manifest(organization, cases, net, im, fm, cfg, table_file=table_file),
    )
    write_json(
        run / f"local_{j:03d}.meta.json",
        {
            "organization": organization,
            "local_file": f"local_{j:03d}.csv",
            "software_stack": software_stack(cfg["alignment"]),
            **meta,
        },
    )
    # Local provenance (not sent): the input files and the full environment of this process.
    write_json(
        run / f"local_{j:03d}.provenance.json",
        {"inputs": inputs, "environment": environment_record(cfg["alignment"])},
    )
    print(f"{organization}: {len(cases)} cases, {time.perf_counter() - t0:.0f} s", flush=True)


def finalize(run):
    run = Path(run).resolve()
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    orgs = json.loads((run / "organizations.json").read_text())
    metas = []
    for j, org in enumerate(orgs, start=1):
        p = run / f"local_{j:03d}.meta.json"
        if not p.exists():
            raise SystemExit(f"Local table of {org} is missing ({p.name})")
        metas.append(json.loads(p.read_text()))
    write_json(run / "local_metadata.json", metas)
    pd.DataFrame(
        [
            {
                "organization": m["organization"],
                "cases": m["cases"],
                "events": m["events"],
                "out_of_model_share": m["out_of_model_events"] / max(1, m["events"]),
                "mean_trace_fitness": m["mean_trace_fitness"],
                "log_fitness": m["log_fitness"],
                "etc_precision": m.get("etc_precision"),
                **organization_summary_fields(m),
            }
            for m in metas
        ]
    ).to_csv(run / "organization_summary.csv", index=False)
    # The manifests are checked against the shared configuration, not only against each other.
    net, im, fm = pnml_in.apply(str(run / "reference_model.pnml"))
    expected = expected_manifest_fields(cfg, net, im, fm)
    summary = aggregator.run(run, cfg.get("analysis"), out=run / "profile", expected=expected)
    write_json(
        run / "federation_summary.json",
        {"organizations": orgs, **federation_fitness(metas), "labels": summary["profile"]["labels"]},
    )
    failed_share = max(m.get("failed_cases", 0) / m["cases"] for m in metas)
    write_json(
        run / "status.json",
        {
            "status": "completed",
            "mode": "local_step (one process per organization)",
            "manifest_check": summary["local_tables"]["manifest_check"],
            "complete": failed_share == 0,
        },
    )
    print(json.dumps({"labels": summary["profile"]["labels"]}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("config")
    p = sub.add_parser("local")
    p.add_argument("run")
    p.add_argument("--organization", required=True)
    p = sub.add_parser("finalize")
    p.add_argument("run")
    a = ap.parse_args(argv)
    if a.step == "prepare":
        prepare(a.config)
    elif a.step == "local":
        local(a.run, a.organization)
    else:
        finalize(a.run)


if __name__ == "__main__":
    main(sys.argv[1:])
