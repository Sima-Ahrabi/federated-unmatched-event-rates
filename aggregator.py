"""Aggregator step: check the local summaries and build the federated profile.

Every organization sends one count table (local_<j>.csv, one row per activity) and its
manifest (local_<j>.manifest.json).  The aggregator reads only these files.

1. Checks.  Every table needs its manifest.  A table whose SHA-256 differs from the hash
   in its manifest is rejected.  The fields in MUST_MATCH must be identical for all
   organizations and, when the shared configuration is given, equal to the values that
   follow from it (model fingerprint, alphabet, event mapping and order rule, costs,
   alignment algorithm and LP solver, selection policy and seed, indicator definitions,
   n_min, code version, selection canary).  Tables without a manifest, duplicate
   organization names, duplicated activities in a table, organizations that report
   different sets of activities and invalid counts (for example a_i(e) > n_i(e)) are
   rejected.  The aggregator does not check that the rows cover every activity of the
   shared activity set, and it does not compare the Python version recorded in the
   manifests.  `local_step.py finalize` also checks that every expected organization
   sent a table.  The thresholds and alpha are not in the manifests; the aggregator
   applies them itself.
2. Profile: <out>/profile.csv, local_rates.csv, threshold_grid.csv,
   threshold_grid_summary.csv, denominator_variant.csv and aggregation_meta.json.

Usage:
  python aggregator.py <folder with local_*.csv and manifests> [--config cfg.yaml] [--out DIR]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from fedexp import __version__ as VERSION
from fedexp import protocol
from fedexp.workflow import MANIFEST_SCHEMA

# Fields of the local manifest that must be identical for all organizations.
MUST_MATCH = (
    "schema",
    "model_fingerprint",
    "alphabet",
    "input_rules",
    "order_rule",
    "costs",
    "algorithm",
    "lp_solver",
    "alignment_policy",
    "indicator_definitions",
    "m_min",
    "fedexp_version",
    "selection_canary_sha256",
)
INTEGER_COLUMNS = (
    "n_cases",
    "executed_cases",
    "log_move_cases",
    "violation_count",
    "unmatched_count",
    "required_cases",
    "omission_count",
    "involved_cases",
)


class ManifestError(ValueError):
    pass


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_table(org, table):
    """Reject invalid count tables (the relations follow from the indicator definitions)."""
    missing = set(INTEGER_COLUMNS) - set(table.columns) | ({"element"} - set(table.columns))
    if missing:
        raise ManifestError(f"{org}: missing columns {sorted(missing)}")
    if table.element.duplicated().any():
        raise ManifestError(f"{org}: duplicated activities")
    counts = table[list(INTEGER_COLUMNS)]
    if counts.isna().any().any() or (counts < 0).any().any() or (counts % 1 != 0).any().any():
        raise ManifestError(f"{org}: counts must be nonnegative integers")
    t = table
    if t.n_cases.nunique() != 1 or int(t.n_cases.iloc[0]) <= 0:
        raise ManifestError(f"{org}: invalid case count")
    relations = {
        "a(e) <= n(e)": t.log_move_cases <= t.executed_cases,
        "n(e) <= cases": t.executed_cases <= t.n_cases,
        "a_pi(e) <= a(e)": t.violation_count <= t.log_move_cases,
        "u(e) >= a(e)": t.unmatched_count >= t.log_move_cases,
        "a_omega(e) <= n_omega(e)": t.omission_count <= t.required_cases,
        "n_omega(e) <= cases": t.required_cases <= t.n_cases,
    }
    broken = [name for name, ok in relations.items() if not ok.all()]
    if broken:
        raise ManifestError(f"{org}: invalid counts ({', '.join(broken)})")


def read_local(folder, expected=None):
    """Read the local tables, check them and their manifests.

    expected: optional dict with the manifest values that follow from the shared
    configuration (fedexp.workflow.expected_manifest_fields)."""
    folder = Path(folder)
    meta_path = folder / "local_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        mapping = {m["local_file"]: m["organization"] for m in meta}
    else:
        # Without local_metadata.json, each table is named by the organization in its manifest.
        mapping = {}
        for p in sorted(folder.glob("local_*.csv")):
            mpath = p.with_name(p.name.replace(".csv", ".manifest.json"))
            if not mpath.exists():
                raise ManifestError(f"{folder}: local tables without manifest: [{p.name!r}]")
            mapping[p.name] = str(json.loads(mpath.read_text()).get("organization", p.stem))
    if len(set(mapping.values())) != len(mapping):
        raise ManifestError(f"{folder}: duplicate organization names")
    tables, manifests, hashes = {}, {}, {}
    for file, org in mapping.items():
        tables[org] = pd.read_csv(folder / file)
        hashes[file] = _sha(folder / file)
        mpath = folder / file.replace(".csv", ".manifest.json")
        if mpath.exists():
            manifests[org] = json.loads(mpath.read_text())
            hashes[mpath.name] = _sha(mpath)
    if not tables:
        raise SystemExit(f"No local_*.csv in {folder}")
    missing = sorted(set(tables) - set(manifests))
    if missing:
        raise ManifestError(f"{folder}: local tables without manifest: {missing}")
    first = next(iter(manifests.values()))
    for org, m in manifests.items():
        if m.get("organization") != org or int(m.get("cases", -1)) != int(tables[org].n_cases.iloc[0]):
            raise ManifestError(
                f"{folder}: manifest of {org} does not match its table (organization or case count)"
            )
        file = next(f for f, o in mapping.items() if o == org)
        if m.get("table_sha256") != hashes[file]:
            raise ManifestError(f"{folder}: {file} was changed after its manifest was written")
        if m.get("schema") != MANIFEST_SCHEMA:
            raise ManifestError(f"{folder}: {org} uses manifest schema {m.get('schema')!r}")
        for key in MUST_MATCH:
            if m.get(key) != first.get(key):
                raise ManifestError(
                    f"{folder}: {org} differs in '{key}'; tables computed under different rules "
                    "or software environments must not be aggregated"
                )
            if expected is not None and key in expected and m.get(key) != expected[key]:
                raise ManifestError(f"{folder}: {org} differs from the shared configuration in '{key}'")
    elements = None
    for org, t in tables.items():
        check_table(org, t)
        if elements is None:
            elements = set(t.element)
        elif set(t.element) != elements:
            raise ManifestError(f"{folder}: {org} reports another set of activities")
    return tables, {
        "manifest_check": "passed" if expected is not None else "passed (manifests only)",
        **{k: first.get(k) for k in MUST_MATCH},
        "input_sha256": hashes,
    }


def run(folder, params=None, out=None, expected=None):
    folder = Path(folder)
    tables, check = read_local(folder, expected)
    pout = Path(out) if out else folder / "profile"
    summary = {
        "aggregation_code_version": VERSION,
        "local_tables": check,
        "organizations": sorted(tables),
        "cases": {k: int(t.n_cases.iloc[0]) for k, t in tables.items()},
    }
    summary["profile"] = protocol.write_outputs(tables, params, pout)
    (pout / "aggregation_meta.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def main(argv=None):
    import warnings

    warnings.filterwarnings("ignore")  # only for this command line, not for importers
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--config", help="shared configuration; manifests are checked against it")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    params, expected = None, None
    if a.config:
        from fedexp.workflow import config, load_reference_model, expected_manifest_fields

        path = Path(a.config).resolve()
        cfg = config(path)
        net, im, fm, _ = load_reference_model(cfg["model"], path.parent)
        params, expected = cfg.get("analysis"), expected_manifest_fields(cfg, net, im, fm)
    summary = run(a.folder, params, a.out, expected)
    print(
        f"{a.folder}: manifest check {summary['local_tables']['manifest_check']}; "
        f"labels {summary['profile']['labels']}"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
