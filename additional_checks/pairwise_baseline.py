"""Pairwise Welch baseline on the same activity measurements (no event data are read).

The labelling rule of the paper compares all organizations at once (one homogeneity
test per activity) and combines the test with high and low rate thresholds.  This
check applies a different, pairwise procedure to the SAME per-case measurement:

  * measurement: for every activity e and every exposed case (a case whose projected
    trace contains e), 1 if the selected alignment leaves an occurrence of e unmatched,
    otherwise 0.  Its mean is the local rate a_i(e) / n_i(e) of the paper;
  * comparison: Welch's t-test for every pair of organizations, with Cohen's d as the
    effect size, as in the statistical step of Brockhoff et al. (2024);
  * multiple testing: Bonferroni over all activity-pair tests of one run (BPI 2015
    code/0: 30 activities x 10 pairs = 300 tests).

Only organizations with at least m_min = 30 exposed cases take part, as in the profile.
Because the measurement is binary, its mean and variance follow from the shared
counts, so the baseline needs no case data and no new alignment.  It is an adaptation
of the statistical step only: it does not decompose the net into subprocesses and does
not use the subprocess measurements of Brockhoff et al.

Inputs: the stored count tables of BPI 2015 code/0 and of the 300 controlled BPI 2012
runs.  Outputs (folder given with --out):
  bpi2015_code0_pairs.csv        every pairwise test (rates, difference, d, t, df, p)
  bpi2015_code0_by_activity.csv  per activity: label of the paper and pairwise results
  bpi2012_controlled_by_target.csv  per design target: runs with a significant pair
  bpi2012_controlled_by_run.csv     per run and activity
  summary.json                   the numbers used in the paper

Usage (from the repository root):
  python additional_checks/pairwise_baseline.py --out results/additional_checks/pairwise_baseline
"""

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedexp import protocol  # noqa: E402

ALPHA = 0.05
M_MIN = 30
LOW, HIGH = 0.05, 0.10  # tau_low and tau_high of the paper (for the high-low pair type only)
BPI2015_ORGS = [f"BPIC15_{j}" for j in range(1, 6)]


def welch_binary(a1, n1, a2, n2):
    """Welch's t-test and Cohen's d for two groups of 0/1 values with a1 of n1 and a2 of n2 ones.

    Returns (rate difference r1 - r2, Cohen's d, t, df, two-sided p).  The sample variance
    of a 0/1 group is n/(n-1) * r(1-r).  If both variances are zero, the groups are
    constant: p = 1 for equal rates (no difference), p = 0 otherwise (0 versus 1).
    """
    r1, r2 = a1 / n1, a2 / n2
    v1 = r1 * (1 - r1) * n1 / (n1 - 1)
    v2 = r2 * (1 - r2) * n2 / (n2 - 1)
    se2 = v1 / n1 + v2 / n2
    diff = r1 - r2
    pooled_sd = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    if pooled_sd > 0:
        d = diff / pooled_sd
    else:
        d = 0.0 if diff == 0 else math.copysign(math.inf, diff)
    if se2 == 0:
        return diff, d, (0.0 if diff == 0 else math.copysign(math.inf, diff)), math.nan, (1.0 if diff == 0 else 0.0)
    t = diff / math.sqrt(se2)
    df = se2**2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    p = float(2 * stats.t.sf(abs(t), df))
    return diff, d, t, df, p


def level(rate):
    return "high" if rate >= HIGH else "low" if rate < LOW else "middle"


def pairwise_tests(tables, m_min=M_MIN, alpha=ALPHA):
    """All pairwise Welch tests of one run.

    tables: {organization: local count table with element, executed_cases, log_move_cases}.
    Bonferroni correction over all tests of the run (all activities, all pairs).
    """
    rows = []
    elements = sorted(set.intersection(*(set(t.element) for t in tables.values())))
    idx = {o: t.set_index("element") for o, t in tables.items()}
    for e in elements:
        orgs = [o for o in sorted(tables) if int(idx[o].loc[e, "executed_cases"]) >= m_min]
        for o1, o2 in itertools.combinations(orgs, 2):
            n1, a1 = int(idx[o1].loc[e, "executed_cases"]), int(idx[o1].loc[e, "log_move_cases"])
            n2, a2 = int(idx[o2].loc[e, "executed_cases"]), int(idx[o2].loc[e, "log_move_cases"])
            diff, d, t, df, p = welch_binary(a1, n1, a2, n2)
            rows.append(
                {
                    "element": e,
                    "organization_1": o1,
                    "organization_2": o2,
                    "exposed_1": n1,
                    "unmatched_1": a1,
                    "rate_1": a1 / n1,
                    "exposed_2": n2,
                    "unmatched_2": a2,
                    "rate_2": a2 / n2,
                    "rate_difference": diff,
                    "cohens_d": d,
                    "t": t,
                    "df": df,
                    "p_value": p,
                    "pair_type": "-".join(sorted([level(a1 / n1), level(a2 / n2)])),
                }
            )
    out = pd.DataFrame(rows)
    tests = len(out)
    out["tests_in_run"] = tests
    out["alpha_bonferroni"] = alpha / tests if tests else math.nan
    out["significant_bonferroni"] = out.p_value < out.alpha_bonferroni
    out["significant_uncorrected"] = out.p_value < alpha
    return out


def by_activity(pairs, profile):
    """Per activity: the label of the paper and the pairwise results."""
    prof = profile.set_index("element")
    g = pairs.groupby("element")
    out = pd.DataFrame(
        {
            "pairs": g.size(),
            "significant_pairs_bonferroni": g.significant_bonferroni.sum(),
            "significant_pairs_uncorrected": g.significant_uncorrected.sum(),
            "high_low_pairs": g.pair_type.apply(lambda s: int((s == "high-low").sum())),
            "significant_high_low_pairs_bonferroni": g.apply(
                lambda x: int((x.significant_bonferroni & (x.pair_type == "high-low")).sum()), include_groups=False
            ),
            "max_abs_rate_difference_significant": g.apply(
                lambda x: x.rate_difference.abs()[x.significant_bonferroni].max(), include_groups=False
            ),
            "max_abs_cohens_d": g.cohens_d.apply(lambda s: s.abs().max()),
        }
    )
    out["label"] = prof.loc[out.index, "label"]
    out["mu"] = prof.loc[out.index, "mu"]
    out["min_rate"] = prof.loc[out.index, "min_rate"]
    out["max_rate"] = prof.loc[out.index, "max_rate"]
    out["p_value_homogeneity"] = prof.loc[out.index, "p_value"]
    out["any_significant_pair_bonferroni"] = out.significant_pairs_bonferroni > 0
    return out.reset_index()


def bpi2015(results):
    folder = results / "bpi2015" / "code_0"
    tables = {o: pd.read_csv(folder / f"local_{j:03d}.csv") for j, o in enumerate(BPI2015_ORGS, start=1)}
    pairs = pairwise_tests(tables)
    profile = protocol.federated_profile(tables)
    return pairs, by_activity(pairs, profile)


def bpi2012(results):
    counts = pd.read_csv(results / "bpi2012" / "controlled" / "local_counts.csv.gz")
    profiles = pd.read_csv(results / "bpi2012" / "controlled" / "profiles.csv.gz")
    recovery = pd.read_csv(results / "bpi2012" / "summary" / "recovery.csv")
    rows = []
    keys = ["federation_type", "seed", "design"]
    by_run = {key: p.set_index("element") for key, p in profiles.groupby(keys)}
    for key, g in counts.groupby(keys):
        tables = {o: t for o, t in g.groupby("organization")}
        pairs = pairwise_tests(tables)
        prof = by_run[key]
        for e, x in pairs.groupby("element"):
            rows.append(
                {
                    **dict(zip(keys, key)),
                    "element": e,
                    "label": prof.loc[e, "label"],
                    "tests_in_run": int(x.tests_in_run.iloc[0]),
                    "pairs": len(x),
                    "significant_pairs_bonferroni": int(x.significant_bonferroni.sum()),
                    "significant_pairs_uncorrected": int(x.significant_uncorrected.sum()),
                    "significant_high_low_pairs_bonferroni": int(
                        (x.significant_bonferroni & (x.pair_type == "high-low")).sum()
                    ),
                    "min_local_rate": float(min(x.rate_1.min(), x.rate_2.min())),
                }
            )
    run = pd.DataFrame(rows)
    targets = recovery[keys + ["role", "target", "expected_label", "recovered"]].rename(columns={"target": "element"})
    run = run.merge(targets, on=keys + ["element"], how="left")
    run["is_target"] = run.role.notna()
    tgt = run[run.is_target]
    by_target = (
        tgt.groupby(["design", "role", "element", "expected_label"])
        .agg(
            runs=("seed", "size"),
            recovered_by_rule=("recovered", "sum"),
            runs_any_significant_pair_bonferroni=("significant_pairs_bonferroni", lambda s: int((s > 0).sum())),
            significant_pairs_bonferroni=("significant_pairs_bonferroni", "sum"),
            pairs=("pairs", "sum"),
            runs_significant_high_low_pair_bonferroni=(
                "significant_high_low_pairs_bonferroni",
                lambda s: int((s > 0).sum()),
            ),
            runs_any_significant_pair_uncorrected=("significant_pairs_uncorrected", lambda s: int((s > 0).sum())),
            smallest_local_rate=("min_local_rate", "min"),
        )
        .reset_index()
    )
    by_target["recovered_by_rule"] = by_target.recovered_by_rule.astype(int)
    return run, by_target


def summary(pairs15, act15, run12, tgt12):
    def target(design, role):
        r = tgt12[(tgt12.design == design) & (tgt12.role == role)]
        if len(r) != 1:
            raise SystemExit(f"Missing target {design} {role}")
        return r.iloc[0]

    flagged = act15[act15.any_significant_pair_bonferroni]
    org = act15[act15.label == protocol.ORG_SPECIFIC]
    low_flagged = flagged[flagged.label == protocol.STABLE]
    unedited = run12[~run12.is_target]
    H = target("H", "H")
    equal = {r: target("R", r) for r in ("R-sys", "R-mod", "R-stb")}
    org_targets = [("R", "R-org"), ("D", "D-org"), ("E_split", "E-A"), ("E_split", "E-O")]
    return {
        "bpi2015_code0": {
            "tests": int(len(pairs15)),
            "alpha_bonferroni": float(pairs15.alpha_bonferroni.iloc[0]),
            "activities": int(len(act15)),
            "activities_with_significant_pair_bonferroni": int(len(flagged)),
            "activities_with_significant_pair_uncorrected": int((act15.significant_pairs_uncorrected > 0).sum()),
            "flagged_by_label": flagged.label.value_counts().to_dict(),
            "labels": act15.label.value_counts().to_dict(),
            "organization_specific_all_flagged": bool(org.any_significant_pair_bonferroni.all()),
            "organization_specific_with_significant_high_low_pair": int(
                (org.significant_high_low_pairs_bonferroni > 0).sum()
            ),
            "organization_specific_high_low_pairs": [
                int(org.significant_high_low_pairs_bonferroni.sum()),
                int(org.high_low_pairs.sum()),
            ],
            "high_pooled_not_flagged": act15[
                (act15.label == protocol.SYSTEMATIC) & ~act15.any_significant_pair_bonferroni
            ].element.tolist(),
            "low_pooled_flagged": {
                r.element: {"mu": r.mu, "min_rate": r.min_rate, "max_rate": r.max_rate,
                            "significant_pairs": int(r.significant_pairs_bonferroni)}
                for r in low_flagged.itertuples()
            },
        },
        "bpi2012_controlled": {
            "design_H": {
                "runs": int(H.runs),
                "runs_with_significant_pair_bonferroni": int(H.runs_any_significant_pair_bonferroni),
                "significant_pairs": [int(H.significant_pairs_bonferroni), int(H.pairs)],
                "recovered_high_pooled_by_rule": int(H.recovered_by_rule),
                "smallest_local_rate": float(H.smallest_local_rate),
            },
            "R_equal_rate_targets_runs_with_significant_pair_bonferroni": {
                r: int(x.runs_any_significant_pair_bonferroni) for r, x in equal.items()
            },
            "R_equal_rate_targets_runs_with_significant_pair_uncorrected": {
                r: int(x.runs_any_significant_pair_uncorrected) for r, x in equal.items()
            },
            "organization_specific_targets": {
                f"{d} {r}": {
                    "runs": int(target(d, r).runs),
                    "with_significant_pair_bonferroni": int(target(d, r).runs_any_significant_pair_bonferroni),
                    "with_significant_high_low_pair_bonferroni": int(
                        target(d, r).runs_significant_high_low_pair_bonferroni
                    ),
                    "recovered_by_rule": int(target(d, r).recovered_by_rule),
                }
                for d, r in org_targets
            },
            "unedited_activity_runs": int(len(unedited)),
            "unedited_with_significant_pair_bonferroni": int((unedited.significant_pairs_bonferroni > 0).sum()),
            "unedited_with_significant_pair_uncorrected": int((unedited.significant_pairs_uncorrected > 0).sum()),
        },
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    pairs15, act15 = bpi2015(a.results)
    run12, tgt12 = bpi2012(a.results)
    a.out.mkdir(parents=True, exist_ok=True)
    pairs15.to_csv(a.out / "bpi2015_code0_pairs.csv", index=False)
    act15.to_csv(a.out / "bpi2015_code0_by_activity.csv", index=False)
    run12.to_csv(a.out / "bpi2012_controlled_by_run.csv", index=False)
    tgt12.to_csv(a.out / "bpi2012_controlled_by_target.csv", index=False)
    s = summary(pairs15, act15, run12, tgt12)
    (a.out / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
