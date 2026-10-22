"""Labelling rule on case-level results, for the BPI 2015 random-assignment check.

This code computes no alignment.  It regroups the stored case-level exposures and
unmatched-event indicators of a completed BPI 2015 run (local_step.py) and applies
the labelling rule of fedexp.protocol (same parameters, tests and tolerance).
"""

from __future__ import annotations
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, fisher_exact

LOW, HIGH, VAR, ALPHA, MIN_EXPOSURE = 0.05, 0.10, 0.05, 0.05, 30
MC_DRAWS, MC_BATCH, ORIGINAL_MC_SEED = 100_000, 10_000, 7


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_cases(folder, elements=None):
    folder = Path(folder)
    files = sorted(folder.glob("case_details_*.csv.gz"))
    if len(files) != 5:
        raise ValueError(
            f"Expected exactly five municipality case_details files in {folder}, found {len(files)}"
        )
    needed = {"case_uid", "organization", "unmatched", "executed"}
    frames = []
    for path in files:
        df = pd.read_csv(path, keep_default_na=False, dtype={"case_uid": str, "organization": str})
        if not needed <= set(df):
            raise ValueError(f"{path}: missing {sorted(needed - set(df))}")
        frames.append(df)
    cd = pd.concat(frames, ignore_index=True)
    if len(cd) != 5649:
        raise ValueError(f"Expected 5,649 BPI 2015 cases; found {len(cd)}")
    if cd.case_uid.duplicated().any():
        raise ValueError("Duplicate case_uid values found")
    orgs = sorted(cd.organization.unique())
    if orgs != [f"BPIC15_{i}" for i in range(1, 6)]:
        raise ValueError(f"Unexpected municipalities: {orgs}")
    if elements is None:
        observed = {x for val in cd.executed for x in val.split("|") if x}
        unmatched = {x.rsplit(":", 1)[0] for val in cd.unmatched for x in val.split("|") if x}
        elements = sorted(observed | unmatched)
    elements = list(elements)
    if len(elements) != 30 or len(set(elements)) != 30:
        raise ValueError(f"Expected 30 unique model elements; found {len(elements)}")
    idx = {x: j for j, x in enumerate(elements)}
    X = np.zeros((len(cd), len(elements)), dtype=np.bool_)
    Lam = np.zeros_like(X)
    for i, (executed, unmatched) in enumerate(zip(cd.executed, cd.unmatched)):
        for e in str(executed).split("|"):
            if e:
                if e not in idx:
                    raise ValueError(f"Unknown executed element: {e}")
                X[i, idx[e]] = True
        for item in str(unmatched).split("|"):
            if item:
                if ":" not in item:
                    raise ValueError(f"Bad unmatched count: {item!r}")
                e, n = item.rsplit(":", 1)
                if e not in idx or not n.isdigit() or int(n) < 1:
                    raise ValueError(f"Invalid unmatched item: {item!r}")
                Lam[i, idx[e]] = True
    if (Lam & ~X).any():
        raise ValueError("A case has a log move on a non-exposed element")
    return elements, X, Lam, cd.organization.to_numpy(), cd.case_uid.to_numpy(), files


def counts(group, k, X, Lam):
    if len(group) != len(X) or len(Lam) != len(X):
        raise ValueError("Group and indicator array length mismatch")
    if not np.issubdtype(group.dtype, np.integer) or (group < 0).any() or (group >= k).any():
        raise ValueError("Invalid group indices")
    G = np.zeros((len(group), k), dtype=np.int64)
    G[np.arange(len(group)), group] = 1
    return G.T @ X.astype(np.int64), G.T @ Lam.astype(np.int64)


def homogeneity(a, m, seed, threshold=None):
    """Return p, decision, method, completed.

    The Monte Carlo test may stop early only when the result can no longer be
    significant; its p-value is then not reported.  The statistic and tolerance are
    those of fedexp.protocol.homogeneity_test.
    """
    a = np.asarray(a, dtype=np.int64)
    m = np.asarray(m, dtype=np.int64)
    if len(m) < 2 or (m <= 0).any() or (a < 0).any() or (a > m).any():
        raise ValueError("Invalid contingency table")
    M = int(m.sum())
    total = int(a.sum())
    mu = total / M
    if total in (0, M):
        return 1.0, False, "degenerate", True
    stat = float((((a - m * mu) ** 2) / (m * mu * (1 - mu))).sum())
    expected = np.r_[m * mu, m * (1 - mu)]
    if expected.min() >= 5:
        p = float(chi2.sf(stat, len(m) - 1))
        return p, bool(threshold is not None and p < threshold), "asymptotic", True
    if len(m) == 2:
        p = float(fisher_exact(np.column_stack([a, m - a]), alternative="two-sided").pvalue)
        return p, bool(threshold is not None and p < threshold), "fisher", True
    rng = np.random.default_rng(seed)
    exceed = 0
    done = 0
    tol = 1e-9 * max(1.0, stat)  # same as fedexp.protocol
    while done < MC_DRAWS:
        batch = min(MC_BATCH, MC_DRAWS - done)
        simulated = rng.multivariate_hypergeometric(m, total, size=batch)
        statistic = (((simulated - m * mu) ** 2) / (m * mu * (1 - mu))).sum(axis=1)
        exceed += int((statistic >= stat - tol).sum())
        done += batch
        # Lower bound of the final p-value: stop only when nonsignificance is certain.
        if threshold is not None and (exceed + 1) / (MC_DRAWS + 1) >= threshold:
            return np.nan, False, "monte_carlo_early_nonsignificant", False
    p = (exceed + 1) / (MC_DRAWS + 1)
    return p, bool(threshold is not None and p < threshold), "monte_carlo", True


def profile(m, a, seed=ORIGINAL_MC_SEED, *, shortcut=True, force_p=None):
    if m.shape != a.shape or m.ndim != 2 or (m < 0).any() or (a < 0).any() or (a > m).any():
        raise ValueError("Invalid count arrays")
    k, E = m.shape
    appl = m >= MIN_EXPOSURE
    assess = appl.sum(axis=0) >= 2
    J = int(assess.sum())
    threshold = ALPHA / J if J else float("nan")
    if force_p is None:
        force_p = np.zeros(E, dtype=bool)
    out = []
    for e in range(E):
        row = dict(
            index=e,
            label="not assessable",
            unequal=False,
            mu=np.nan,
            v=np.nan,
            HL=False,
            J=J,
            p=np.nan,
            test="not assessable",
            p_complete=False,
        )
        if assess[e]:
            chosen = appl[:, e]
            me = m[chosen, e]
            ae = a[chosen, e]
            local_rates = ae / me
            mu = float(ae.sum() / me.sum())
            v = float(np.sqrt((me * (local_rates - mu) ** 2).sum() / me.sum()))
            H = bool((local_rates >= HIGH).any())
            L = bool((local_rates < LOW).any())
            need = (H and L) or v >= VAR
            p = np.nan
            significant = False
            test = "skipped"
            complete = False
            if need or not shortcut or force_p[e]:
                # The caller passes the Monte Carlo seed (seed 7 when the stored profile
                # is reproduced; a seed derived from partition, type and order otherwise).
                p, significant, test, complete = homogeneity(
                    ae, me, seed, threshold=threshold if shortcut and not force_p[e] else None
                )
                if not shortcut or force_p[e]:
                    significant = bool(p < threshold)
            label = (
                "organization-specific"
                if significant and H and L
                else "systematic" if mu >= HIGH else "moderate" if mu >= LOW else "stable"
            )
            row.update(
                label=label,
                unequal=bool(label != "organization-specific" and significant and v >= VAR),
                mu=mu,
                v=v,
                HL=H and L,
                p=p,
                test=test,
                p_complete=complete,
            )
        out.append(row)
    return pd.DataFrame(out)


def validate_baseline(folder):
    """Read a completed local_step run and check that the case-level results reproduce
    its local count tables, labels, unequal marks, mu, sigma and asymptotic p-values."""
    folder = Path(folder)
    local_files = sorted(folder.glob("local_???.csv"))
    if len(local_files) != 5:
        raise ValueError(f"Expected 5 local tables in {folder}, got {len(local_files)}")
    local = []
    org_to_table = {}
    manifests = {}
    for p in local_files:
        t = pd.read_csv(p)
        for c in ["element", "executed_cases", "log_move_cases", "n_cases"]:
            if c not in t:
                raise ValueError(f"Missing {c} in {p}")
        if t.element.duplicated().any():
            raise ValueError(f"Duplicated elements: {p}")
        if len(t) != 30:
            raise ValueError(f"Expected 30 elements: {p}")
        # Match local_001 etc. to organizations using the case details with the same number
        cd = pd.read_csv(
            folder / p.name.replace("local_", "case_details_").replace(".csv", ".csv.gz"),
            usecols=["organization"],
        )
        names = cd.organization.unique()
        if len(names) != 1:
            raise ValueError(f"Multiple organizations in {p}")
        if names[0] in org_to_table:
            raise ValueError(f"Duplicate local organization {names[0]}")
        org = str(names[0])
        manifest_path = p.with_suffix(".manifest.json")
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf8"))
        if manifest.get("organization") != org:
            raise ValueError(f"Manifest organization differs from case details in {p}")
        if manifest.get("table_sha256") != sha256_file(p):
            raise ValueError(f"Manifest table hash mismatch in {p}")
        if int(manifest.get("cases", -1)) != len(cd):
            raise ValueError(f"Manifest case count mismatch in {p}")
        manifests[org] = manifest
        org_to_table[org] = t.set_index("element")
        local.append(p)
    must_match = [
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
        "python",
    ]
    for field in must_match:
        values = [json.dumps(manifests[o].get(field), sort_keys=True) for o in sorted(manifests)]
        if len(set(values)) != 1:
            raise ValueError(f"Local manifests disagree about {field}")
        if any(manifests[o].get(field) is None for o in manifests):
            raise ValueError(f"Missing required manifest field: {field}")
    element_sets = [set(t.index) for t in org_to_table.values()]
    if not all(x == element_sets[0] for x in element_sets):
        raise ValueError("Local tables disagree on model alphabet")
    elements = sorted(element_sets[0])
    elements, X, Lam, org, ids, detail_files = read_cases(folder, elements)
    orgs = sorted(org_to_table)
    groups = np.searchsorted(orgs, org)
    m, a = counts(groups, len(orgs), X, Lam)
    for i, o in enumerate(orgs):
        t = org_to_table[o].loc[elements]
        for col, actual in [("executed_cases", m[i]), ("log_move_cases", a[i])]:
            if not np.array_equal(t[col].to_numpy(dtype=int), actual):
                bad = [
                    (elements[j], int(actual[j]), int(t.iloc[j][col]))
                    for j in range(len(elements))
                    if int(actual[j]) != int(t.iloc[j][col])
                ]
                raise ValueError(f"Count mismatch {o} {col}: {bad[:10]}")
        if int(t.n_cases.iloc[0]) != int((org == o).sum()):
            raise ValueError(f"Case count mismatch for {o}")
    profile_path = folder / "profile" / "profile.csv"
    if not profile_path.is_file():
        raise FileNotFoundError(profile_path)
    stored = pd.read_csv(profile_path).set_index("element").loc[elements]
    fresh = profile(m, a, shortcut=False)
    expected_labels = fresh.label.to_numpy()
    if not np.array_equal(expected_labels, stored.label.to_numpy()):
        errors = [
            (elements[i], expected_labels[i], stored.label.iloc[i])
            for i in range(len(elements))
            if expected_labels[i] != stored.label.iloc[i]
        ]
        raise ValueError(f"Profile label mismatch {errors}")
    stored_unequal = (stored.descriptor.fillna("") == "unequal").to_numpy()
    if not np.array_equal(fresh.unequal.to_numpy(), stored_unequal):
        raise ValueError("Unequal marks differ from stored profile")
    for col1, col2 in [("mu", "mu"), ("v", "sigma")]:
        if not np.allclose(
            fresh[col1].to_numpy(dtype=float),
            stored[col2].to_numpy(dtype=float),
            rtol=0,
            atol=1e-12,
            equal_nan=True,
        ):
            raise ValueError(f"Profile value mismatch: {col1} vs {col2}")
    asym = (fresh.test == "asymptotic").to_numpy()
    if asym.any() and not np.allclose(
        fresh.p.to_numpy()[asym], stored.p_value.to_numpy()[asym], rtol=0, atol=1e-12
    ):
        raise ValueError("Asymptotic p-values differ from stored profile")
    if len(fresh) != 30 or len(stored) != 30 or fresh.J.iloc[0] != int(stored.J.iloc[0]):
        raise ValueError("Profile structure / Bonferroni J mismatch")
    manifest_files = sorted(folder.glob("local_???.manifest.json"))
    hashes = {
        str(p.relative_to(folder)): sha256_file(p)
        for p in [*detail_files, *local, *manifest_files, profile_path]
    }
    return dict(
        elements=elements,
        X=X,
        Lam=Lam,
        organizations=org,
        case_ids=ids,
        hashes=hashes,
        report=dict(
            cases=len(ids),
            elements=len(elements),
            organizations=orgs,
            labels_matched=30,
            inequality_marks_matched=30,
            max_abs_difference_mu=float(
                np.nanmax(abs(fresh.mu.to_numpy(dtype=float) - stored.mu.to_numpy(dtype=float)))
            ),
            source_folder=str(folder.resolve()),
            shared_model_fingerprint=next(iter(manifests.values()))["model_fingerprint"],
            selection_canary_sha256=next(iter(manifests.values()))["selection_canary_sha256"],
        ),
    )
