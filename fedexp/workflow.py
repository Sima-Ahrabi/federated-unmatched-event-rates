"""Shared helpers of the command-line steps: configuration, reference model, manifests
and per-organization summaries."""

from __future__ import annotations
from pathlib import Path
import gzip
import hashlib
import importlib.metadata
import json
import platform
import re
import sys
import pm4py
import yaml
from pm4py.objects.petri_net.importer import importer as pnml_in
from .data import order_rule, project_case
from .diagnosis import (
    to_log,
    validate_model,
    alignment_policy,
    model_fingerprint,
    INDICATOR_DEFINITIONS,
    COSTS,
)
from .canonical import POLICY_VERSION
from .stack import software_stack, selection_canary, lp_solver_name, file_sha256
from . import protocol
from . import __version__ as CODE_VERSION

MANIFEST_SCHEMA = "fedexp-local-summary/3"


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=str, allow_nan=False), encoding="utf-8"
    )


def resolve(base, path):
    p = Path(path).expanduser()
    return p.resolve() if p.is_absolute() else (base / p).resolve()


def config(path):
    """Read and validate a run configuration (YAML)."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    allowed = {"name", "sources", "input", "model", "alignment", "analysis", "precision_local", "output_dir"}
    if not isinstance(cfg, dict) or set(cfg) - allowed:
        raise ValueError(f"Unknown top-level configuration keys: {set(cfg or {}) - allowed}")
    for key in ["name", "sources", "model"]:
        if key not in cfg:
            raise ValueError(f"Missing configuration key: {key}")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", cfg["name"]):
        raise ValueError("name must contain only letters, digits, underscores, or hyphens")
    if not cfg["sources"]:
        raise ValueError("At least one source is required")
    cfg.setdefault("input", {})
    cfg.setdefault("alignment", {})
    alignment_policy(cfg["alignment"])
    lp_solver_name(cfg["alignment"])
    order_rule(cfg["input"])  # unknown order names / missing order seeds fail early
    protocol.parameters(cfg.get("analysis"))
    for key in ["timeout_per_trace", "timeout_per_log"]:
        value = cfg["alignment"].get(key)  # null / absent = no time limit
        if value is not None and float(value) <= 0:
            raise ValueError("Alignment time limits must be positive or null")
    return cfg


def load_reference_model(settings, base):
    """Read the fixed reference model (PNML).  No event data are read."""
    model_path = resolve(base, settings["path"])
    net, im, fm = pnml_in.apply(str(model_path))
    return net, im, fm, {"source_path": str(model_path), "source_sha256": file_sha256(model_path)}


def alphabet_record(net):
    labels = sorted(t.label for t in net.transitions if t.label is not None)
    return {
        "rule": "the visible labels of the shared model; no local filtering",
        "labels": len(labels),
        "sha256": hashlib.sha256(json.dumps(labels, ensure_ascii=False).encode("utf-8")).hexdigest(),
    }


def expected_manifest_fields(cfg, net, im, fm):
    """The manifest fields that follow from the shared configuration C and the model.

    Every organization must report exactly these values; the aggregator checks each
    manifest against them (not only against the other manifests)."""
    settings = cfg.get("alignment", {})
    stack = software_stack(settings)
    return {
        "model_fingerprint": model_fingerprint(net, im, fm),
        "alphabet": alphabet_record(net),
        "input_rules": cfg.get("input", {}),
        "order_rule": order_rule(cfg.get("input", {})),
        "costs": COSTS,
        "algorithm": {"name": stack["algorithm"], "pm4py": stack["pm4py"]},
        "lp_solver": stack["lp_solver"],
        "alignment_policy": {
            "policy": settings.get("policy", "canonical"),
            "tie_salt": alignment_policy(settings),
            "project_out_of_model": bool(settings.get("project_out_of_model", True)),
            "canonical_policy_version": POLICY_VERSION,
        },
        "indicator_definitions": INDICATOR_DEFINITIONS,
        "m_min": protocol.parameters(cfg.get("analysis"))["m_min"],
        "fedexp_version": CODE_VERSION,
        "selection_canary_sha256": selection_canary(net, im, fm, settings),
    }


def local_manifest(org, cases, net, im, fm, cfg, table_file=None):
    """What an organization sends with its local table: the configuration it used, its
    software environment and, if given, the SHA-256 of the table (binds the two)."""
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "organization": org,
        "cases": len(cases),
        **expected_manifest_fields(cfg, net, im, fm),
        "python": software_stack(cfg.get("alignment", {}))["python"],
    }
    if table_file is not None:
        manifest["table_sha256"] = file_sha256(table_file)
    return manifest


def environment_record(settings):
    """The environment of this process: Python, platform, packages and code digests."""
    code_root = Path(__file__).resolve().parent
    scripts = [code_root.parent / name for name in ("local_step.py", "aggregator.py", "run_bpi2012.py")]
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "dependencies": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        "software_stack": software_stack(settings),
        "code_version": CODE_VERSION,
        "code_sha256": {
            **{p.name: file_sha256(p) for p in sorted(code_root.glob("*.py"))},
            **{p.name: file_sha256(p) for p in scripts if p.exists()},
        },
        "costs": COSTS,
        "alignment_policy": (
            f"canonical (name-based hashing, tie_salt={alignment_policy(settings)}, "
            f"{POLICY_VERSION}); deterministic for this software environment and seed"
        ),
    }


def model_projection(cases, net):
    """Precision is measured on the projection onto the model alphabet."""
    labels = {t.label for t in net.transitions if t.label is not None}
    return [project_case(c, labels) for c in cases]


def organization_precision(cases, net, im, fm):
    """Alignment-based ETC precision of one organization on its projected traces.

    It depends on the behaviour of the whole log, so it is reported per organization
    and never combined into a federation value."""
    return float(pm4py.precision_alignments(to_log(model_projection(cases, net)), net, im, fm))


def organization_summary_fields(meta):
    """Per-organization summary values derived from the shared local meta file."""
    out = {
        "projected_events": meta.get("projected_events"),
        "perfectly_fitting_share": (
            meta["perfectly_fitting_cases"] / meta["cases"]
            if meta.get("perfectly_fitting_cases") is not None
            else None
        ),
        "empty_projected_cases": meta.get("empty_projected_cases"),
        "failed_cases": meta.get("failed_cases"),
        "alignment_seconds": meta.get("alignment_seconds"),
    }
    ties = meta.get("tie_statistics")
    for scope in ("projected", "raw"):
        t = (ties or {}).get(scope)
        out[f"tied_pair_share_{scope}"] = t["tied_pairs"] / t["pairs"] if t and t.get("pairs") else None
        out[f"date_only_share_{scope}"] = (
            t["date_only_events"] / t["events"] if t and t.get("events") else None
        )
        out[f"cases_with_tie_share_{scope}"] = (
            t["cases_with_tie"] / t["cases"] if t and t.get("cases") else None
        )
    return out


def federation_fitness(metas):
    """Federation fitness from the shared sums (not the case-weighted mean of local log fitness).

    A valid zero denominator (all traces empty and D(<>) = 0) gives fitness 1, as in the
    paper.  If any local summary marks its fitness as invalid (Q >= K) or lacks the sums,
    the federation fitness is withheld (None) and the reason is reported.
    """
    cases = sum(m["cases"] for m in metas)
    out = {"cases": cases, "log_fitness": None, "mean_trace_fitness": None}
    invalid = [str(m.get("organization", j)) for j, m in enumerate(metas, start=1) if m.get("fitness_valid") is False]
    if invalid:
        out["fitness_unavailable_reason"] = "fitness not valid (Q >= K) in the summaries of: " + ", ".join(invalid)
        return out
    if all(m.get("sum_deviations") is not None and m.get("sum_bwc") is not None for m in metas):
        den = sum(m["sum_bwc"] for m in metas)
        out["log_fitness"] = 1 - sum(m["sum_deviations"] for m in metas) / den if den > 0 else 1.0
    else:
        out["fitness_unavailable_reason"] = "a local summary has no fitness sums"
    if cases > 0 and all(m.get("sum_trace_fitness") is not None for m in metas):
        out["mean_trace_fitness"] = sum(m["sum_trace_fitness"] for m in metas) / cases
    return out


def save_alignments(path, cases, results):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for c, r in zip(cases, results):
            f.write(json.dumps({"case_uid": c.uid, "events": c.events, "result": r}, default=str) + "\n")
