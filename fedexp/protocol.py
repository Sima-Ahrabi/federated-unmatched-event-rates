"""Federated profile: rates, homogeneity test, labels and the robustness rule.

Input: only the local count tables (one per organization, one row per activity).
Column names of a local table and the symbols of the paper:
    executed_cases  = n_i(e)    cases whose projected trace contains e (exposure)
    log_move_cases  = a_i(e)    cases with >= 1 unmatched event of e (lambda)
    violation_count = a_i^pi(e) cases with >= 1 log move of e where e is not enabled
    unmatched_count = u_i(e)    number of log moves of e
    required_cases  = n_i^omega(e) cases whose selected model run contains e
    omission_count  = a_i^omega(e) cases with >= 1 visible model move on e
    n_cases         = number of cases of the organization
In the code and in the output files an activity is called an *element*.

Statistics per activity over the applicable organizations O(e) = {i: n_i(e) >= n_min}
(paper, "Federated aggregation and labels"): pooled rate mu, spread v (column sigma)
and Pearson statistic X^2 = n v^2 / (mu (1 - mu)) with k_e - 1 degrees of freedom.
The asymptotic p-value is used if all expected cell counts are >= 5; otherwise
Fisher's exact test (k_e = 2) or a conditional Monte Carlo test (k_e > 2,
B = 100,000 draws, seed 7).

Labelling rule of the paper, with J = number of assessable activities:
    k_e < 2                                   -> not assessable
    p < alpha / J and H(e), L(e) not empty     -> organization-specific
    otherwise by the pooled rate               -> systematic (mu >= high),
                                                  moderate (low <= mu < high), stable (mu < low)
    'unequal' mark (second case only): p < alpha / J and sigma >= var.
    H(e) = {i: rate_i >= high}, L(e) = {i: rate_i < low}.
"""

from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2 as _chi2, fisher_exact, beta

DEFAULTS = {"low": 0.05, "high": 0.10, "var": 0.05, "alpha": 0.05, "m_min": 30}
MC_DRAWS, MC_SEED = 100_000, 7
COUNT_COLUMN, EXPOSURE_COLUMN = "log_move_cases", "executed_cases"
ORG_SPECIFIC, SYSTEMATIC, MODERATE, STABLE, NOT_ASSESSABLE = (
    "organization-specific",
    "systematic",
    "moderate",
    "stable",
    "not assessable",
)
FINDINGS = {ORG_SPECIFIC, SYSTEMATIC}
NON_STABLE = {ORG_SPECIFIC, SYSTEMATIC, MODERATE}
GRID_LOW = (0.03, 0.04, 0.05, 0.06, 0.07)  # threshold grid
GRID_HIGH = (0.08, 0.09, 0.10, 0.12, 0.14)
GRID_ALPHA = (0.01, 0.05, 0.10)


def parameters(params=None):
    """Analysis parameters (low, high, var, alpha, m_min) with validation (config key `analysis`)."""
    s = {**DEFAULTS, **(params or {})}
    unknown = set(s) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown analysis parameters: {sorted(unknown)}")
    low, high, var, alpha = (float(s[k]) for k in ("low", "high", "var", "alpha"))
    # low > 0: with low = 0 no local rate could be low and no activity could be stable.
    if not (0 < low < high <= 1 and var >= 0 and 0 < alpha < 1):
        raise ValueError("Require 0 < low < high <= 1, var >= 0 and 0 < alpha < 1")
    if type(s["m_min"]) is not int or s["m_min"] < 1:
        raise ValueError("m_min must be a positive integer")
    return {"low": low, "high": high, "var": var, "alpha": alpha, "m_min": s["m_min"]}


def has_count_columns(tables):
    need = {
        "log_move_cases",
        "executed_cases",
        "required_cases",
        "omission_count",
        "violation_count",
        "unmatched_count",
        "n_cases",
    }
    return all(need <= set(t.columns) for t in tables.values())


# --------------------------------------------------------------------------- tests
def homogeneity_test(counts, exposures, draws=MC_DRAWS, seed=MC_SEED):
    """Test of equal rates in the k x 2 table [a_i, m_i - a_i] (applicable organizations only)."""
    a = np.asarray(counts, dtype=np.int64)
    m = np.asarray(exposures, dtype=np.int64)
    if np.any(a < 0) or np.any(a > m) or np.any(m <= 0):
        raise ValueError("Counts must satisfy 0 <= a_i <= m_i and m_i > 0")
    k, M, X = len(m), int(m.sum()), int(a.sum())
    mu = X / M
    if k < 2 or X == 0 or X == M:
        return {"chi2": 0.0, "df": k - 1, "p": 1.0, "test": "degenerate"}
    d = a / m
    stat = float(np.sum(m * (d - mu) ** 2) / (mu * (1 - mu)))  # = M sigma^2 / (mu (1 - mu))
    expected = np.concatenate([m * mu, m * (1 - mu)])
    if expected.min() >= 5:
        return {"chi2": stat, "df": k - 1, "p": float(_chi2.sf(stat, k - 1)), "test": "asymptotic"}
    if k == 2:
        p = fisher_exact(
            [[int(a[0]), int(m[0] - a[0])], [int(a[1]), int(m[1] - a[1])]], alternative="two-sided"
        ).pvalue
        return {"chi2": stat, "df": 1, "p": float(p), "test": "fisher"}
    sims = np.random.default_rng(seed).multivariate_hypergeometric(m, X, size=draws).astype(float)
    sim_stat = ((sims - m * mu) ** 2 / (m * mu * (1 - mu))).sum(axis=1)
    exceed = int((sim_stat >= stat - 1e-9 * max(1.0, stat)).sum())
    return {"chi2": stat, "df": k - 1, "p": (exceed + 1) / (draws + 1), "test": f"monte_carlo({draws})"}


def wilson(a, m, z=1.959963984540054):
    """Wilson 95 % interval of a / m (descriptive)."""
    if m <= 0:
        return float("nan"), float("nan")
    p = a / m
    den = 1 + z * z / m
    centre = (p + z * z / (2 * m)) / den
    half = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def clopper_pearson(x, n, level=0.95):
    """Exact (Clopper-Pearson) interval of a share x / n."""
    if n <= 0:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    low = 0.0 if x == 0 else float(beta.ppf(a, x, n - x + 1))
    high = 1.0 if x == n else float(beta.ppf(1 - a, x + 1, n - x))
    return low, high


# --------------------------------------------------------------------------- statistics
def element_statistics(tables, rate_base="exposed", m_min=30, draws=MC_DRAWS, seed=MC_SEED):
    """Threshold-free statistics of every activity (computed once; labels come later).

    rate_base = exposed (primary: rates over the cases that contain the activity) or
    all_cases (rates over all cases of an organization).
    """
    if rate_base not in {"exposed", "all_cases"}:
        raise ValueError("rate_base must be exposed or all_cases")
    if not tables:
        raise ValueError("No local tables")
    if not has_count_columns(tables):
        raise ValueError("The local tables lack the required count columns (log_move_cases, ...)")
    count_col, exposure_col = COUNT_COLUMN, EXPOSURE_COLUMN
    orgs = sorted(tables)
    indexed = {o: tables[o].set_index("element") for o in orgs}
    elements = sorted(indexed[orgs[0]].index)
    for o in orgs:
        t = indexed[o]
        if t.index.duplicated().any() or sorted(t.index) != elements:
            raise ValueError(f"Incomplete or duplicate element rows for {o}; missing is not zero")
    rows = []
    for e in elements:
        a = np.array([int(indexed[o].loc[e, count_col]) for o in orgs])
        if rate_base == "exposed":
            m = np.array([int(indexed[o].loc[e, exposure_col]) for o in orgs])
        else:
            m = np.array([int(indexed[o].loc[e, "n_cases"]) for o in orgs])
        if np.any(a > m) or np.any(a < 0):
            raise ValueError(f"{e}: a count exceeds its exposure")
        applicable = m >= m_min
        k_e = int(applicable.sum())
        ap, mp = a[applicable], m[applicable]
        rates = {o: (float(x) / float(y) if y > 0 else float("nan")) for o, x, y in zip(orgs, a, m)}
        row = {
            "element": e,
            "indicator": "lambda",
            "rate_base": rate_base,
            "k_organizations": len(orgs),
            "k_applicable": k_e,
            "applicable": "|".join(o for o, ok in zip(orgs, applicable) if ok),
            "not_applicable": "|".join(o for o, ok in zip(orgs, applicable) if not ok),
            "exposure_total": int(mp.sum()),
            "count_total": int(ap.sum()),
            "_rates": rates,
            "_applicable": [o for o, ok in zip(orgs, applicable) if ok],
        }
        if k_e >= 1:
            M, X = int(mp.sum()), int(ap.sum())
            mu = X / M
            d = ap / mp
            sigma = math.sqrt(float(np.sum(mp * (d - mu) ** 2) / M))
            row.update(
                {
                    "mu": mu,
                    "sigma": sigma,
                    "mu_unweighted": float(d.mean()),
                    "sigma_unweighted": float(d.std(ddof=0)),
                    "median": float(np.median(d)),
                    "min_rate": float(d.min()),
                    "max_rate": float(d.max()),
                }
            )
        else:
            row.update(
                {
                    k: float("nan")
                    for k in (
                        "mu",
                        "sigma",
                        "mu_unweighted",
                        "sigma_unweighted",
                        "median",
                        "min_rate",
                        "max_rate",
                    )
                }
            )
        if k_e >= 2:
            test = homogeneity_test(ap, mp, draws, seed)
            mu = row["mu"]
            if 0 < mu < 1:
                v = row["sigma"] / math.sqrt(mu * (1 - mu))
                s0 = math.sqrt(mu * (1 - mu) * (k_e - 1) / row["exposure_total"])
            else:
                v, s0 = 0.0, 0.0
            row.update(
                {
                    "chi2": test["chi2"],
                    "df": test["df"],
                    "p_value": test["p"],
                    "test": test["test"],
                    "cramers_v": v,
                    "sigma0": s0,
                    "sigma_over_sigma0": row["sigma"] / s0 if s0 > 0 else float("nan"),
                }
            )
        else:
            row.update(
                {
                    "chi2": float("nan"),
                    "df": max(0, k_e - 1),
                    "p_value": float("nan"),
                    "test": "not assessable",
                    "cramers_v": float("nan"),
                    "sigma0": float("nan"),
                    "sigma_over_sigma0": float("nan"),
                }
            )
        # descriptive secondary rates: share of unmatched cases with a not-enabled log move,
        # and log moves per exposed case
        lam = np.array([int(indexed[o].loc[e, "log_move_cases"]) for o in orgs])[applicable]
        pi = np.array([int(indexed[o].loc[e, "violation_count"]) for o in orgs])[applicable]
        s = np.array([int(indexed[o].loc[e, "unmatched_count"]) for o in orgs])[applicable]
        mx = np.array([int(indexed[o].loc[e, "executed_cases"]) for o in orgs])[applicable]
        row["pi_split_pooled"] = float(pi.sum() / lam.sum()) if lam.sum() else float("nan")
        row["rho_per_exposed_pooled"] = float(s.sum() / mx.sum()) if mx.sum() else float("nan")
        rows.append(row)
    return rows


def label_rows(stats, low, high, var, alpha):
    """Apply the labelling rule to activity statistics; returns a DataFrame."""
    J = sum(1 for r in stats if r["k_applicable"] >= 2)
    alpha_adj = alpha / J if J else float("nan")
    out = []
    for r in stats:
        row = {k: v for k, v in r.items() if not k.startswith("_")}
        rates = {o: r["_rates"][o] for o in r["_applicable"]}
        H = sorted(o for o, d in rates.items() if d >= high)
        L = sorted(o for o, d in rates.items() if d < low)
        lvl, spread = r["mu"], r["sigma"]
        descriptor = ""
        if r["k_applicable"] < 2:
            label = NOT_ASSESSABLE
        elif r["mu"] == 0:
            label = STABLE
        elif r["p_value"] < alpha_adj and H and L:
            label = ORG_SPECIFIC
        else:
            label = SYSTEMATIC if lvl >= high else MODERATE if lvl >= low else STABLE
            if r["p_value"] < alpha_adj and spread >= var:
                descriptor = "unequal"
        row.update(
            {
                "level_method": "pooled",
                "level": lvl,
                "spread": spread,
                "J": J,
                "alpha": alpha,
                "alpha_adj": alpha_adj,
                "tau_low": low,
                "tau_high": high,
                "tau_var": var,
                "H": "|".join(H),
                "L": "|".join(L),
                "label": label,
                "descriptor": descriptor,
            }
        )
        row.update(threshold_distance(row, low, high))
        out.append(row)
    return pd.DataFrame(out)


def threshold_distance(row, low, high):
    """Distance of a label to the nearest threshold.  Positive = inside the label."""
    label = row["label"]
    if label == ORG_SPECIFIC:
        a, b = row["max_rate"] - high, low - row["min_rate"]
        return {"distance_high": a, "distance_low": b, "distance_nearest": min(a, b)}
    if label == SYSTEMATIC:
        return {
            "distance_high": row["level"] - high,
            "distance_low": float("nan"),
            "distance_nearest": row["level"] - high,
        }
    if label == MODERATE:
        a, b = high - row["level"], row["level"] - low
        return {"distance_high": a, "distance_low": b, "distance_nearest": min(a, b)}
    if label == STABLE and not (isinstance(row["level"], float) and math.isnan(row["level"])):
        return {
            "distance_high": float("nan"),
            "distance_low": low - row["level"],
            "distance_nearest": low - row["level"],
        }
    return {"distance_high": float("nan"), "distance_low": float("nan"), "distance_nearest": float("nan")}


def federated_profile(tables, params=None, rate_base="exposed"):
    """The federated profile of one condition: statistics and label of every activity."""
    s = parameters(params)
    stats = element_statistics(tables, rate_base, s["m_min"])
    return label_rows(stats, s["low"], s["high"], s["var"], s["alpha"])


def local_rates(tables, m_min=30):
    """Organization x activity: exposures, counts and local rates with Wilson intervals."""
    rows = []
    for org in sorted(tables):
        for r in tables[org].sort_values("element").itertuples():
            m, a = int(r.executed_cases), int(r.log_move_cases)
            lo, hi = wilson(a, m)
            rows.append(
                {
                    "organization": org,
                    "element": r.element,
                    "n_cases": int(r.n_cases),
                    "exposure_lambda": m,
                    "lambda_cases": a,
                    "lambda_rate": a / m if m else float("nan"),
                    "lambda_wilson_low": lo,
                    "lambda_wilson_high": hi,
                    "lambda_applicable": m >= m_min,
                    "lambda_rate_all_cases": a / int(r.n_cases),
                    "exposure_omega": int(r.required_cases),
                    "omega_cases": int(r.omission_count),
                    "omega_rate": (
                        int(r.omission_count) / int(r.required_cases)
                        if int(r.required_cases)
                        else float("nan")
                    ),
                    "omega_applicable": int(r.required_cases) >= m_min,
                    "pi_cases": int(r.violation_count),
                    "pi_split": int(r.violation_count) / a if a else float("nan"),
                    "rho_log_moves": int(r.unmatched_count),
                    "rho_per_exposed": int(r.unmatched_count) / m if m else float("nan"),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- sensitivity
def denominator_variant(tables, params=None):
    """Primary labels next to the labels obtained with rates over all cases."""
    s = parameters(params)
    args = (s["low"], s["high"], s["var"], s["alpha"])
    primary = label_rows(element_statistics(tables, "exposed", s["m_min"]), *args)
    all_cases = label_rows(element_statistics(tables, "all_cases", s["m_min"]), *args)
    out = primary[["element", "label", "descriptor", "H"]].rename(
        columns={"label": "primary", "descriptor": "primary_descriptor", "H": "primary_H"}
    )
    out["all_cases"] = all_cases["label"].to_numpy()
    out["all_cases_agrees"] = out["all_cases"] == out["primary"]
    return out


def threshold_grid(tables, params=None, lows=GRID_LOW, highs=GRID_HIGH, alphas=GRID_ALPHA):
    """Labels on the 5 x 5 (tau_low, tau_high) grid at the primary alpha, and the labels
    for alpha in {0.01, 0.05, 0.10} at the primary thresholds.  The test statistics do
    not depend on the thresholds, so they are computed once."""
    s = parameters(params)
    stats = element_statistics(tables, "exposed", s["m_min"])
    long = []
    for lo in lows:
        for hi in highs:
            df = label_rows(stats, lo, hi, s["var"], s["alpha"])
            long += [
                {
                    "grid": "thresholds",
                    "tau_low": lo,
                    "tau_high": hi,
                    "alpha": s["alpha"],
                    "element": r.element,
                    "label": r.label,
                }
                for r in df.itertuples()
            ]
    for al in alphas:
        df = label_rows(stats, s["low"], s["high"], s["var"], al)
        long += [
            {
                "grid": "alpha",
                "tau_low": s["low"],
                "tau_high": s["high"],
                "alpha": al,
                "element": r.element,
                "label": r.label,
            }
            for r in df.itertuples()
        ]
    long = pd.DataFrame(long)
    primary = label_rows(stats, s["low"], s["high"], s["var"], s["alpha"]).set_index("element")
    summary = []
    for e, g in long[long.grid == "thresholds"].groupby("element"):
        p = primary.loc[e]
        summary.append(
            {
                "element": e,
                "primary": p.label,
                "share_of_grid_with_primary_label": float((g.label == p.label).mean()),
                "labels_on_grid": "|".join(sorted(set(g.label))),
                "distance_nearest": p.distance_nearest,
                "distance_high": p.distance_high,
                "distance_low": p.distance_low,
            }
        )
    return long, pd.DataFrame(summary)


# --------------------------------------------------------------------------- outputs and checks
COUNT_COLUMNS = (
    "log_move_cases",
    "executed_cases",
    "violation_count",
    "unmatched_count",
    "required_cases",
    "omission_count",
    "n_cases",
)


def identity_check(tables, pooled):
    """The counts of the local tables add up to the counts of the pooled table, and mu of
    every activity (all organizations applicable) equals the pooled rate."""
    p = pooled.set_index("element")
    rows = []
    for col in COUNT_COLUMNS:
        total = sum(t.set_index("element")[col] for t in tables.values())
        diff = (total - p.loc[total.index, col]).abs()
        rows.append(
            {
                "check": "counts",
                "indicator": col,
                "max_abs_delta": float(diff.max()),
                "mean_abs_delta": float(diff.mean()),
            }
        )
    stats = pd.DataFrame(
        [
            {k: v for k, v in r.items() if not k.startswith("_")}
            for r in element_statistics(tables, "exposed", m_min=1)
        ]
    ).set_index("element")
    ok = stats.k_applicable == stats.k_organizations
    pooled_rate = (p.loc[stats.index, "log_move_cases"] / p.loc[stats.index, "executed_cases"]).where(ok)
    diff = (stats.mu.where(ok) - pooled_rate).abs().dropna()
    rows.append(
        {
            "check": "mu_lambda",
            "indicator": "lambda",
            "max_abs_delta": float(diff.max()) if len(diff) else 0.0,
            "mean_abs_delta": float(diff.mean()) if len(diff) else 0.0,
        }
    )
    return rows


def write_outputs(tables, params, folder):
    """All profile outputs of one condition from its local tables (no event data):
    profile.csv (the federated profile), local_rates.csv, threshold_grid.csv,
    threshold_grid_summary.csv and denominator_variant.csv.  Returns a short summary."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    s = parameters(params)
    lam = federated_profile(tables, s)
    lam.to_csv(folder / "profile.csv", index=False)
    local_rates(tables, s["m_min"]).to_csv(folder / "local_rates.csv", index=False)
    denominator_variant(tables, s).to_csv(folder / "denominator_variant.csv", index=False)
    grid, summary = threshold_grid(tables, s)
    grid.to_csv(folder / "threshold_grid.csv", index=False)
    summary.to_csv(folder / "threshold_grid_summary.csv", index=False)
    return {
        "parameters": s,
        "J": int(lam.J.iloc[0]) if len(lam) else 0,
        "labels": lam.label.value_counts().to_dict(),
        "unequal": int((lam.descriptor == "unequal").sum()),
        "tests": lam.test.value_counts().to_dict(),
    }


# --------------------------------------------------------------------------- robustness rule
def robustness(profiles, primary, complete=None, expected_conditions=None):
    """Robustness of the primary findings across conditions (BPI 2015 application).

    profiles : {condition name -> DataFrame with columns element, label, H}
    primary  : name of the primary condition (BPI 2015: 'code/0')
    complete : {condition -> bool}; False if an organization of that condition has failed cases
    A finding (organization-specific or systematic in the primary condition) is robust if
    it keeps its label in every condition and, for an organization-specific label, every
    organization of the primary H(e) remains in H(e).  Other categories: present, pattern
    not robust; condition-dependent; no finding.
    """
    if primary not in profiles:
        raise ValueError("The primary condition is missing")
    if expected_conditions is not None and len(profiles) != expected_conditions:
        raise ValueError(f"{len(profiles)} conditions given, {expected_conditions} expected")
    complete = complete or {c: True for c in profiles}
    if set(complete) != set(profiles):
        raise ValueError("complete must name every condition")
    names = [primary] + sorted(c for c in profiles if c != primary)
    idx = {c: profiles[c].set_index("element") for c in names}
    elements = sorted(idx[primary].index)
    for c in names:
        if sorted(idx[c].index) != elements:
            raise ValueError(f"Condition {c} has another element set")
    rows = []
    for e in elements:
        labels = {c: idx[c].loc[e, "label"] for c in names}
        H = {
            c: {o for o in str(idx[c].loc[e, "H"] if pd.notna(idx[c].loc[e, "H"]) else "").split("|") if o}
            for c in names
        }
        p = labels[primary]
        same = all(labels[c] == p for c in names)
        h_ok = p != ORG_SPECIFIC or all(H[primary] <= H[c] for c in names)
        if p in FINDINGS and same and h_ok:
            category = "robust finding" if all(complete.values()) else "not robust: incomplete conditions"
        elif all(l in NON_STABLE for l in labels.values()) and not (same and h_ok):
            category = "present, pattern not robust"
        elif any(l in FINDINGS for l in labels.values()):
            category = "condition-dependent"
        else:
            category = "no finding"
        counts = pd.Series(list(labels.values())).value_counts()
        rows.append(
            {
                "element": e,
                "category": category,
                "primary_label": p,
                "primary_H": "|".join(sorted(H[primary])),
                "same_label_everywhere": same,
                "H_contained_everywhere": h_ok,
                "labels": " ; ".join(f"{c}={labels[c]}" for c in names),
                **{
                    f"n_{k.replace(' ', '_').replace('-', '_')}": int(counts.get(k, 0))
                    for k in (ORG_SPECIFIC, SYSTEMATIC, MODERATE, STABLE, NOT_ASSESSABLE)
                },
            }
        )
    return pd.DataFrame(rows)
