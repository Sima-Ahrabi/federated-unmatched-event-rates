"""Helpers for the controlled BPI 2012 experiments and the random-assignment control.

The command-line runner is ``run_bpi2012.py``.  Every label comes from fedexp.protocol.
Federation types: B2, B4, B8 (equal sizes) and U2, U4, U8 (60 % of the cases in O01).
Designs: R, D, H, E_common and E_split (paper, Table "Controlled designs and recovery").
"""

from __future__ import annotations
from collections import Counter
from dataclasses import replace
import hashlib
import json
import math

import numpy as np
import pandas as pd

from . import protocol
from .data import partition

TYPES = ("B2", "B4", "B8", "U2", "U4", "U8")
DESIGNS = ("R", "D", "H", "E_common", "E_split")
# Integer codes of the names in SeedSequence.spawn_key (fixed; they determine the random streams).
TYPE_CODE = {t: i + 1 for i, t in enumerate(TYPES)}
DESIGN_CODE = {d: i + 1 for i, d in enumerate(DESIGNS)}
PURPOSE_CODE = {"partition": 1, "injection": 2, "H_order": 3}
CONTROLLED_SEEDS = tuple(range(101, 111))  # partition seeds of the controlled runs
RANDOM_SEEDS = tuple(range(10001, 11001))  # partition seeds of the random-assignment control


def stream(seed, ftype, design, purpose):
    """Independent random stream for (seed, federation type, design, purpose)."""
    if ftype not in TYPE_CODE or (design not in DESIGN_CODE and design != "partition"):
        raise ValueError("Unknown federation type/design")
    if purpose not in PURPOSE_CODE:
        raise ValueError("Unknown stream purpose")
    return np.random.SeedSequence(
        int(seed), spawn_key=(TYPE_CODE[ftype], DESIGN_CODE.get(design, 0), PURPOSE_CODE[purpose])
    )


def virtual_partition(cases, ftype, seed):
    """Random partition of the cases into the virtual organizations of a federation type."""
    if ftype not in TYPE_CODE:
        raise ValueError(f"Unknown federation type: {ftype}")
    k = int(ftype[1:])
    scheme = "balanced" if ftype.startswith("B") else "imbalanced"
    return partition(cases, k, scheme, stream(seed, ftype, "partition", "partition"))


def H_rates(ftype, seed):
    """Design H: rates spread evenly from 0.20 to 0.40, assigned to organizations in random order."""
    k = int(ftype[1:])
    names = [f"O{i:02d}" for i in range(1, k + 1)]
    rates = np.linspace(0.2, 0.4, k)
    perm = np.random.default_rng(stream(seed, ftype, "H", "H_order")).permutation(k)
    return {o: float(rates[int(i)]) for o, i in zip(names, perm)}


def certified_move_candidates(table, minimum_share):
    """Certified move-to-end targets with enough eligible cases for the designed rate.

    A pair is certified if it changes >= 100 cases, >= 95 % of them stop fitting, and the
    isolated attribution is >= 99 % under every selection seed 0-4.  The eligible share
    must also leave a margin for the designed rate q (>= 1.5 q + 0.05).
    """
    required = {
        "target",
        "operator",
        "certified",
        "edited",
        "visible_share",
        *(f"attribution_salt_{s}" for s in range(5)),
    }
    if not required <= set(table.columns):
        raise ValueError(f"Certification has missing columns: {required-set(table.columns)}")
    t = table[(table.operator == "move_first_to_end") & (table.certified == True)]
    t = t[(t.edited >= 100) & (t.visible_share >= 0.95)]
    t = t[t[[f"attribution_salt_{s}" for s in range(5)]].ge(0.99).all(axis=1)]
    t = t[t.eligible_share >= 1.5 * float(minimum_share) + 0.05]
    return list(t.sort_values(["eligible_share", "target"], ascending=[False, True]).target)


def select_designs(certification):
    """Select the targets of the designs from the certification table.

    R targets are the first distinct candidates, ranked by eligible share; D repeats R-org;
    H repeats R-sys; the E targets are fixed (A_SUBMITTED and O_SELECTED) and must be certified.
    """
    rates = (0.30, 0.15, 0.075, 0.01)
    role_names = ("R-org", "R-sys", "R-mod", "R-stb")
    picks = []
    for q in rates:
        candidate = next((x for x in certified_move_candidates(certification, q) if x not in picks), None)
        if candidate is None:
            raise ValueError("No four distinct certified R targets under the certification rules.")
        picks.append(candidate)
    e_a, e_o = "A_SUBMITTED", "O_SELECTED"
    valid = set(certified_move_candidates(certification, 0.20))
    if e_a not in valid or e_o not in valid:
        raise ValueError("A fixed E target did not pass certification or eligibility.")
    return {
        "R": dict(zip(role_names, picks)),
        "D": {"D-org": picks[0]},
        "H": {"H": picks[1]},
        "E_common": {"E-A": e_a, "E-O": e_o},
        "E_split": {"E-A": e_a, "E-O": e_o},
    }


def design_spec(name, targets, ftype, seed):
    """Injections of one design: target, edit, designed rate, scope and expected label."""

    def entry(target, rate, scope, regime, **kwargs):
        return dict(
            target=target, operator="move_first_to_end", rate=rate, scope=scope, regime=regime, **kwargs
        )

    R = targets["R"]
    if name == "R":
        injections = [
            entry(R["R-org"], 0.30, {"last": 1}, protocol.ORG_SPECIFIC),
            entry(R["R-sys"], 0.15, "all", protocol.SYSTEMATIC),
            entry(R["R-mod"], 0.075, "all", protocol.MODERATE),
            entry(R["R-stb"], 0.01, "all", protocol.STABLE),
        ]
    elif name == "D":
        injections = [entry(targets["D"]["D-org"], 0.15, {"last": 1}, protocol.ORG_SPECIFIC)]
    elif name == "H":
        injections = [
            entry(
                targets["H"]["H"], 0.20, "all", protocol.SYSTEMATIC, rate_by_organization=H_rates(ftype, seed)
            )
        ]
    elif name == "E_common":
        injections = [
            entry(
                targets["E_common"]["E-A"],
                0.20,
                "all",
                protocol.SYSTEMATIC,
                require_also=targets["E_common"]["E-O"],
            )
        ]
    elif name == "E_split":
        injections = [
            entry(targets["E_split"]["E-A"], 0.20, "first_half", protocol.ORG_SPECIFIC),
            entry(targets["E_split"]["E-O"], 0.20, "second_half", protocol.ORG_SPECIFIC),
        ]
    else:
        raise ValueError(f"Unknown design {name}")
    return {
        "name": name,
        "rate_base": "all_cases" if name.startswith("E_") else "exposed",
        "sampling": "bernoulli",
        "injections": injections,
    }


def blank_tables(groups, labels):
    """Empty count tables with the true exposures (for the realized-injection reference)."""
    tables = {}
    for org, cases in sorted(groups.items()):
        expo = Counter(a for c in cases for a in set(c.events))
        tables[org] = pd.DataFrame(
            [
                {
                    "element": e,
                    "n_cases": len(cases),
                    "executed_cases": expo[e],
                    "log_move_cases": 0,
                    "required_cases": expo[e],
                    "omission_count": 0,
                    "violation_count": 0,
                    "unmatched_count": 0,
                    "involved_cases": expo[e],
                }
                for e in labels
            ]
        )
    return tables


def truth_tables(groups, manifest, labels):
    """Count tables that contain exactly the injected edits (realized-injection reference)."""
    tables = blank_tables(groups, labels)
    seen = set()
    known = {c.uid for cases in groups.values() for c in cases}
    for r in manifest.itertuples(index=False):
        if r.case_uid not in known or r.case_uid in seen:
            raise ValueError("Missing or duplicate case ID in injection manifest")
        seen.add(r.case_uid)
        if r.modified:
            if r.designed_indicator != "violation":
                raise ValueError("The controlled designs use the move-to-end edit")
            row = tables[r.organization].set_index("element")
            if r.target not in row.index:
                raise ValueError("Injected target not in shared model")
            j = tables[r.organization].index[tables[r.organization].element == r.target][0]
            tables[r.organization].at[j, "log_move_cases"] += 1
            tables[r.organization].at[j, "unmatched_count"] += 1
    if seen != known:
        raise ValueError("Injection manifest does not cover every case")
    for org, df in tables.items():
        if (df.log_move_cases > df.executed_cases).any():
            raise ValueError("Ground truth count exceeds exposure")
    return tables


def lambda_case_attribution(manifest, details):
    """Attribution of every edited case: does the edited activity have >= 1 log move,
    and is it the only activity with a visible log or model move (isolated attribution)?
    """
    if manifest.case_uid.duplicated().any() or details.case_uid.duplicated().any():
        raise ValueError("Repeated case ID in attribution data")
    # Case details normally include the organization; merge on both keys when
    # available, so that a case assigned to another organization is rejected.
    keys = ["case_uid", "organization"] if "organization" in details.columns else ["case_uid"]
    merged = manifest.merge(details, on=keys, how="outer", validate="one_to_one", indicator=True)
    if not (merged._merge == "both").all():
        raise ValueError("Attribution cases are not identical to injected cases")
    result = []
    for r in merged.itertuples(index=False):
        if not r.modified:
            continue
        un = {token.rsplit(":", 1)[0] for token in str(r.unmatched or "").split("|") if ":" in token}
        om = {token for token in str(r.omission or "").split("|") if token}
        others = (un | om) - {r.target}
        hit = r.target in un
        result.append(
            {
                "case_uid": r.case_uid,
                "organization": r.organization,
                "target": r.target,
                "lambda_attributed": hit,
                "isolated_attribution": hit and not others,
                "other_elements_flagged": "|".join(sorted(others)),
            }
        )
    df = pd.DataFrame(result)
    if not len(df):
        return df, {"modified_cases": 0, "lambda_attribution_rate": None, "isolated_attribution_rate": None}
    return df, {
        "modified_cases": len(df),
        "lambda_attribution_rate": float(df.lambda_attributed.mean()),
        "isolated_attribution_rate": float(df.isolated_attribution.mean()),
    }


def label_from_counts(
    counts, exposures, J, params=None, mc_draws=protocol.MC_DRAWS, mc_seed=protocol.MC_SEED
):
    """Label of one activity, as in protocol.federated_profile with a given Bonferroni J."""
    s = protocol.parameters(params)
    a = np.asarray(counts, dtype=int)
    m = np.asarray(exposures, dtype=int)
    applicable = m >= s["m_min"]
    a = a[applicable]
    m = m[applicable]
    if len(m) < 2:
        return protocol.NOT_ASSESSABLE
    mu = float(a.sum() / m.sum())
    if mu == 0:
        return protocol.STABLE
    rates = a / m
    H = bool((rates >= s["high"]).any())
    L = bool((rates < s["low"]).any())
    # If H or L is empty, even a tiny p-value cannot change the label; this saves
    # many Monte Carlo tests during the binomial prediction.
    if not (H and L):
        return (
            protocol.SYSTEMATIC
            if mu >= s["high"]
            else protocol.MODERATE if mu >= s["low"] else protocol.STABLE
        )
    p = protocol.homogeneity_test(a, m, draws=mc_draws, seed=mc_seed)["p"]
    if p < s["alpha"] / J:
        return protocol.ORG_SPECIFIC
    return (
        protocol.SYSTEMATIC if mu >= s["high"] else protocol.MODERATE if mu >= s["low"] else protocol.STABLE
    )


def predicted_probability(
    exposures, probabilities, J, expected, *, params=None, draws=2000, mc_draws=10000, seed=11
):
    """Probability that the designed label is obtained under binomial sampling.

    Draws 2000 count vectors with the realized exposures and the designed rates and
    applies the labelling rule.  `probabilities` are rates PER EXPOSED CASE; for E the
    20 %-of-all-cases rate is converted to q_i = 0.20 n_i / m_i before calling this.
    """
    m = np.array(exposures, dtype=int)
    q = np.array(probabilities, dtype=float)
    if np.any((q < 0) | (q > 1)):
        raise ValueError("Prediction probability must be between 0 and 1")
    rng = np.random.default_rng(seed)
    hits = 0
    cache = {}
    for counts in rng.binomial(m, q, size=(draws, len(m))):
        key = tuple(int(x) for x in counts)
        if key not in cache:
            cache[key] = label_from_counts(counts, m, J, params, mc_draws, seed)
        if cache[key] == expected:
            hits += 1
    return hits / draws


def prepare_case_matrix(details, elements):
    """Parse stored case-level results into binary/count matrices (no new alignment)."""
    if details.case_uid.duplicated().any():
        raise ValueError("Duplicate case identifier in the case details")
    names = tuple(sorted(elements))
    ix = {e: i for i, e in enumerate(names)}
    n = len(details)
    L = len(names)
    mat = {
        name: np.zeros((n, L), dtype=np.int16)
        for name in (
            "executed_cases",
            "log_move_cases",
            "violation_count",
            "unmatched_count",
            "required_cases",
            "omission_count",
            "involved_cases",
        )
    }
    for j, r in enumerate(details.itertuples(index=False)):
        for field, dest in [
            ("executed", "executed_cases"),
            ("required", "required_cases"),
            ("violation", "violation_count"),
            ("omission", "omission_count"),
        ]:
            for e in str(getattr(r, field) or "").split("|"):
                if e in ix:
                    mat[dest][j, ix[e]] = 1
        for item in str(r.unmatched or "").split("|"):
            if not item or ":" not in item:
                continue
            e, nmoves = item.rsplit(":", 1)
            if e in ix:
                mat["log_move_cases"][j, ix[e]] = 1
                mat["unmatched_count"][j, ix[e]] = int(nmoves)
    mat["involved_cases"][:] = np.maximum.reduce(
        [mat["executed_cases"], mat["required_cases"], mat["log_move_cases"]]
    )
    if np.any(mat["log_move_cases"] > mat["executed_cases"]):
        raise ValueError("Lambda incidence exceeds the projected exposure")
    return names, mat


def partition_case_tables(details, elements, ftype, seed, *, parsed=None):
    """Count tables of one random partition, regrouped from stored case-level results."""
    names, mat = parsed if parsed is not None else prepare_case_matrix(details, elements)
    from .data import Case

    pseudo = [Case(uid, uid, "pooled", ()) for uid in details.case_uid]
    groups = virtual_partition(pseudo, ftype, seed)
    ids = {uid: i for i, uid in enumerate(details.case_uid)}
    tables = {}
    for org, cs in groups.items():
        take = np.array([ids[c.uid] for c in cs], dtype=int)
        d = {"element": list(names), "n_cases": len(cs)}
        for field, matrix in mat.items():
            d[field] = matrix[take, :].sum(axis=0).astype(int)
        tables[org] = pd.DataFrame(d)
    return tables


def summarize_partitions(rows, total_seeds):
    """Partitions with a false organization-specific label per federation type,
    with exact Clopper-Pearson intervals."""
    df = pd.DataFrame(rows)
    out = []
    for ftype, g in df.groupby("federation_type"):
        if len(g) != total_seeds:
            raise ValueError(f"Incomplete partition count for {ftype}: {len(g)}")
        alarms = int(g.false_alarm.sum())
        unequal = int(g.any_unequal.sum())
        low, high = protocol.clopper_pearson(alarms, len(g))
        u_lo, u_hi = protocol.clopper_pearson(unequal, len(g))
        out.append(
            {
                "federation_type": ftype,
                "partitions": len(g),
                "familywise_false_alarm_count": alarms,
                "familywise_false_alarm_rate": alarms / len(g),
                "ci95_low": low,
                "ci95_high": high,
                "partitions_with_unequal": unequal,
                "unequal_share": unequal / len(g),
                "unequal_ci95_low": u_lo,
                "unequal_ci95_high": u_hi,
            }
        )
    return pd.DataFrame(out)


def grid_conditions():
    """25 threshold-grid points and 3 separate significance-level conditions."""
    for low in protocol.GRID_LOW:
        for high in protocol.GRID_HIGH:
            yield {"kind": "threshold_grid", "low": low, "high": high, "alpha": 0.05}
    for alpha in protocol.GRID_ALPHA:
        yield {"kind": "alpha_sensitivity", "low": 0.05, "high": 0.10, "alpha": alpha}


def relabel_profile(profile, low, high, alpha, var=0.05):
    """Re-label saved profile statistics for other thresholds (no alignment, no new test).

    J and the p-values do not depend on low, high or alpha; min_rate and max_rate show
    whether H(e) and L(e) are non-empty.
    """
    out = profile.copy()
    labels = []
    descriptions = []
    for r in out.itertuples(index=False):
        if int(r.k_applicable) < 2:
            label = protocol.NOT_ASSESSABLE
            desc = ""
        elif float(r.mu) == 0:
            label = protocol.STABLE
            desc = ""
        else:
            sig = float(r.p_value) < alpha / int(r.J)
            if sig and float(r.max_rate) >= high and float(r.min_rate) < low:
                label = protocol.ORG_SPECIFIC
                desc = ""
            else:
                label = (
                    protocol.SYSTEMATIC
                    if float(r.mu) >= high
                    else protocol.MODERATE if float(r.mu) >= low else protocol.STABLE
                )
                desc = "unequal" if sig and float(r.sigma) >= var else ""
        labels.append(label)
        descriptions.append(desc)
    out["label"] = labels
    out["descriptor"] = descriptions
    return out


def summarize_threshold_grid(records, *, expected_seeds=CONTROLLED_SEEDS):
    """Agreement of the observed labels with the realized-injection reference per target
    and grid point.  Every group must contain each seed exactly once; an incomplete
    group raises an error instead of giving a low agreement rate."""
    x = pd.DataFrame(records).copy()
    keys = ["federation_type", "design", "role", "element", "kind", "low", "high", "alpha"]
    required = keys + ["seed", "observed_agrees_with_realized_reference", "primary_label_unchanged"]
    missing = set(required) - set(x.columns)
    if missing:
        raise ValueError(f"Grid records have missing columns: {sorted(missing)}")
    if x.empty:
        raise ValueError("No grid records")
    expected = set(int(s) for s in expected_seeds)
    if not expected:
        raise ValueError("Expected seed list is empty")
    rows = []
    for group, g in x.groupby(keys, dropna=False, sort=True):
        actual = [int(s) for s in g.seed]
        if len(actual) != len(expected) or set(actual) != expected:
            raise ValueError(f"Incomplete or duplicate seeds for {group}: {actual}")
        count = int(g.observed_agrees_with_realized_reference.sum())
        unchanged = int(g.primary_label_unchanged.sum())
        row = dict(zip(keys, group))
        row.update(
            {
                "seeds": len(g),
                "realized_reference_agreement_count": count,
                "realized_reference_agreement_share": count / len(g),
                "primary_observed_label_unchanged_count": unchanged,
                "primary_observed_label_unchanged_share": unchanged / len(g),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)
