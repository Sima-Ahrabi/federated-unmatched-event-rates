"""Random-assignment control on BPI 2015 (additional check).

The stored case-level results of all 5,649 cases in code order (code/0) and source
order (source/0) are regrouped into 1,000 random partitions per federation type
(B2, B4, B5, B8, U2, U4, U8; partition seeds 20001-21000).  No alignment is computed.
Before regrouping, the case-level results must reproduce the original local count
tables and all labels and unequal marks.

Example (run folders of local_step.py):
  python additional_checks/random_assignment_bpi2015.py --code-run runs/bpi2015_code_0_<...> \
      --source-run runs/bpi2015_source_0_<...> --out runs/random_assignment_bpi2015
"""

from __future__ import annotations
import argparse
import json
import sys
import scipy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, chi2

from assignment_rule import (
    LOW,
    HIGH,
    VAR,
    ALPHA,
    MIN_EXPOSURE,
    MC_DRAWS,
    validate_baseline,
    counts,
    profile,
    sha256_file,
)

TYPES = {
    "B2": (2, False),
    "B4": (4, False),
    "B5": (5, False),
    "B8": (8, False),
    "U2": (2, True),
    "U4": (4, True),
    "U8": (8, True),
}
CONDITIONS = ["code_0", "source_0"]
START, STOP = 20001, 21001


def balanced_sizes(n, k, unequal):
    if not unequal:
        return [n // k + (i < n % k) for i in range(k)]
    first = round(0.60 * n)
    remain = n - first
    return [first] + [remain // (k - 1) + (i < remain % (k - 1)) for i in range(k - 1)]


def find_run(root, condition):
    hits = sorted(Path(root).glob(f"bpi2015_{condition}_*"))
    if len(hits) != 1:
        raise RuntimeError(
            f"Expected one {condition} run in {root}; found {len(hits)}. "
            "Use --code-run and --source-run to select explicitly."
        )
    return hits[0]


def interval(x, n):
    return (
        0.0 if x == 0 else float(beta.ppf(0.025, x, n - x + 1)),
        1.0 if x == n else float(beta.ppf(0.975, x + 1, n - x)),
    )


def write_condition(data, condition, out, types, nparts):
    X, Lam, elems = data["X"], data["Lam"], data["elements"]
    n = len(X)
    population_rate = Lam.sum(axis=0) / X.sum(axis=0)
    calibrated = np.flatnonzero(population_rate >= 0.01)
    summaries = []
    for typ in types:
        k, unequal = TYPES[typ]
        sz = balanced_sizes(n, k, unequal)
        rows = []
        calibration = []
        for seed in range(START, START + nparts):
            order = np.random.default_rng(seed).permutation(n)
            g = np.empty(n, dtype=np.int64)
            g[order] = np.repeat(np.arange(k), sz)
            m, a = counts(g, k, X, Lam)
            # Monte Carlo seed: a stable integer from (partition seed, type, order).
            mc_seed = int(
                np.random.SeedSequence(
                    [seed, list(TYPES).index(typ), CONDITIONS.index(condition)]
                ).generate_state(1)[0]
            )
            P = profile(m, a, seed=mc_seed, shortcut=True)
            ospec = P.label == "organization-specific"
            rows.append(
                dict(
                    seed=seed,
                    J=int(P.J.iloc[0]),
                    n_mu_pos=int((P.mu > 0).sum()),
                    n_between=int(((P.mu >= LOW) & (P.mu < HIGH)).sum()),
                    any_orgspec=int(ospec.any()),
                    n_orgspec=int(ospec.sum()),
                    orgspec_elems="|".join(elems[j] for j in P.loc[ospec, "index"]),
                    any_unequal=int(P.unequal.any()),
                    n_unequal=int(P.unequal.sum()),
                    any_HL=int(P.HL.any()),
                    n_HL=int(P.HL.sum()),
                    n_tested=int((P.test != "skipped").sum()),
                    n_MC=int(P.test.str.startswith("monte_carlo").sum()),
                )
            )
            # Calibration uses the complete asymptotic p-value even if the primary
            # classification shortcut did not require this test.
            allowed = m >= MIN_EXPOSURE
            for e in calibrated:
                included = allowed[:, e]
                if included.sum() < 2:
                    continue
                ae = a[included, e]
                me = m[included, e]
                mu = ae.sum() / me.sum()
                if not 0 < mu < 1:
                    continue
                exp = np.r_[me * mu, me * (1 - mu)]
                if exp.min() >= 5:
                    stat = float((((ae - me * mu) ** 2) / (me * mu * (1 - mu))).sum())
                    calibration.append(
                        dict(seed=seed, element=elems[e], p_value=float(chi2.sf(stat, len(me) - 1)))
                    )
        part = pd.DataFrame(rows)
        cal = pd.DataFrame(calibration)
        part.to_csv(out / f"partitions_{condition}_{typ}.csv", index=False)
        cal.to_csv(out / f"calibration_{condition}_{typ}.csv", index=False)
        false = int(part.any_orgspec.sum())
        low, upper = interval(false, len(part))
        summaries.append(
            dict(
                condition=condition,
                type=typ,
                n=len(part),
                false_alarm_partitions=false,
                cp95_lower=low,
                cp95_upper=upper,
                thresholds_only_partitions=int(part.any_HL.sum()),
                unequal_partitions=int(part.any_unequal.sum()),
                J_min=int(part.J.min()),
                J_max=int(part.J.max()),
                informative_min=int(part.n_mu_pos.min()),
                informative_max=int(part.n_mu_pos.max()),
                between_min=int(part.n_between.min()),
                between_max=int(part.n_between.max()),
                mc_tests=int(part.n_MC.sum()),
                asym_calibration_tests=len(cal),
            )
        )
        print(
            f"{condition} {typ}: false-alarm={false}/{len(part)}, upper={upper:.6f}; "
            f"threshold-only={int(part.any_HL.sum())}",
            flush=True,
        )
    return summaries


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--runs-root", type=Path, help="Folder with the bpi2015_code_0_* and bpi2015_source_0_* runs"
    )
    ap.add_argument("--code-run", type=Path, help="Completed code/0 run folder")
    ap.add_argument("--source-run", type=Path, help="Completed source/0 run folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", choices=CONDITIONS)
    ap.add_argument("--types", nargs="+", choices=list(TYPES), default=list(TYPES))
    ap.add_argument(
        "--partitions",
        type=int,
        default=1000,
        help="Use 1000 for the reported experiment. Smaller values are only tests.",
    )
    args = ap.parse_args()
    if not args.runs_root and not (args.code_run and args.source_run):
        ap.error("Specify --runs-root or both --code-run and --source-run")
    if not 1 <= args.partitions <= 1000:
        ap.error("--partitions must be 1..1000")
    if args.out.exists() and any(args.out.iterdir()):
        ap.error(f"Output directory is not empty: {args.out}. Choose a new directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    conditions = [args.only] if args.only else CONDITIONS
    summary = []
    validations = {}
    prepared = {}
    for cond in conditions:
        folder = args.code_run if cond == "code_0" else args.source_run
        if folder is None:
            folder = find_run(args.runs_root, cond)
        print(f"Validate {cond}: {folder}", flush=True)
        data = validate_baseline(folder)  # stops on any mismatch
        validations[cond] = {**data["report"], "sha256_inputs": data["hashes"]}
        prepared[cond] = data
    # The same 5,649 cases and memberships are required in both event orders.
    if len(prepared) == 2:
        c = prepared["code_0"]
        s = prepared["source_0"]
        c_membership = dict(zip(c["case_ids"], c["organizations"]))
        s_membership = dict(zip(s["case_ids"], s["organizations"]))
        if c_membership != s_membership:
            raise ValueError("Code and source conditions have different cases or municipalities")
        for field in ["shared_model_fingerprint"]:
            if validations["code_0"][field] != validations["source_0"][field]:
                raise ValueError(f"Code/source manifest mismatch in {field}")
    for cond in conditions:
        (args.out / f"validation_{cond}.json").write_text(json.dumps(validations[cond], indent=2))
    for cond in conditions:
        summary += write_condition(prepared[cond], cond, args.out, args.types, args.partitions)
    pd.DataFrame(summary).to_csv(args.out / "summary.csv", index=False)
    provenance = dict(
        python=sys.version,
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        partition_seeds=[START, START + args.partitions - 1],
        partition_generator="numpy.default_rng(seed).permutation",
        mc_seed="SeedSequence([partition_seed,type_index,condition_index]).generate_state(1)[0]",
        labels="labelling rule of fedexp.protocol on case-level lambda and exposure",
        parameters=dict(low=LOW, high=HIGH, var=VAR, alpha=ALPHA, m_min=MIN_EXPOSURE, MC_draws=MC_DRAWS),
        validation=validations,
        script_sha256={
            p.name: sha256_file(p) for p in [Path(__file__), Path(__file__).with_name("assignment_rule.py")]
        },
    )
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print("Completed. All files written to", args.out)


if __name__ == "__main__":
    main()
