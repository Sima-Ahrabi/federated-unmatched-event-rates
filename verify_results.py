"""Check the main numbers of the paper against the stored results (no alignment is computed).

The profiles are recomputed from the stored count tables with fedexp.protocol; the
other numbers are read from the result tables.  Requires numpy, pandas and scipy.

Usage (from the repository root):
    python verify_results.py
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from fedexp import protocol  # noqa: E402

R = ROOT / "results"
ORGS = [f"BPIC15_{i}" for i in range(1, 6)]
FAILED = []


def check(name, ok, detail=""):
    print(("OK    " if ok else "FAIL  ") + name + (f"  [{detail}]" if detail != "" else ""))
    if not ok:
        FAILED.append(name)


def rate(t, e):
    return t.loc[e, "log_move_cases"] / t.loc[e, "executed_cases"]


def bpi2012():
    print("\nBPI 2012: certification and controlled experiments (RQ1, RQ3)")
    cert = pd.read_csv(R / "bpi2012/certification.csv")
    move = cert[cert.operator == "move_first_to_end"]
    check(
        "51 activity-edit pairs, 29 certified; 4 of 17 move-to-end pairs",
        (len(cert), int(cert.certified.sum()), len(move), int(move.certified.sum())) == (51, 29, 17, 4),
    )
    rec = pd.read_csv(R / "bpi2012/summary/recovery.csv")
    edited = ~((rec.design == "E_common") & (rec.role == "E-O"))
    check(
        "designed label in 539 of 540 edited-target assessments (599 of 600 with the control)",
        (int(edited.sum()), int(rec.loc[edited, "recovered"].sum()), len(rec), int(rec.recovered.sum()))
        == (540, 539, 600, 599),
    )
    miss = rec[~rec.recovered]
    check(
        "the single miss is R, moderate target, U8, seed 107",
        len(miss) == 1
        and tuple(miss.iloc[0][["design", "role", "federation_type", "seed"]]) == ("R", "R-mod", "U8", 107),
    )
    check(
        "every target recovered in >= 9 of 10 seeds in every federation type",
        rec.groupby(["design", "role", "federation_type"]).recovered.sum().min() >= 9,
    )
    check(
        "labels equal the rule applied to the realized injection counts",
        bool(rec.realized_truth_agreement.all()),
    )
    check(
        "binomial prediction >= 0.995 in every assessment",
        rec.predicted_probability.min() >= 0.995,
        f"expected misses {float((1 - rec.predicted_probability).sum()):.3f}",
    )
    check(
        "smallest isolated attribution share 98.6 %",
        round(float(rec.loc[edited, "isolated_attribution_rate"].min()) * 100, 1) == 98.6,
    )
    counts = pd.read_csv(R / "bpi2012/controlled/local_counts.csv.gz")
    stored = pd.read_csv(R / "bpi2012/controlled/profiles.csv.gz", keep_default_na=False)
    same = non_target = non_target_bad = 0
    for (typ, seed, design), group in counts.groupby(["federation_type", "seed", "design"]):
        fresh = protocol.federated_profile({o: g for o, g in group.groupby("organization")}).set_index(
            "element"
        )
        old = stored[(stored.federation_type == typ) & (stored.seed == seed) & (stored.design == design)]
        old = old.set_index("element").loc[fresh.index]
        same += int(
            np.array_equal(fresh.label, old.label) and np.allclose(fresh.mu, old.mu, rtol=0, atol=1e-12)
        )
        targets = set(rec[(rec.federation_type == typ) & (rec.seed == seed) & (rec.design == design)].target)
        if design == "E_common":
            targets = {"A_SUBMITTED"}
        rest = fresh.loc[~fresh.index.isin(targets)]
        non_target += len(rest)
        non_target_bad += int((rest.label != "stable").sum())
    check("300 controlled profiles recomputed from the count tables", same == 300, same)
    check("all 4,560 unedited activity-run assessments stable", (non_target, non_target_bad) == (4560, 0))
    om = pd.read_csv(R / "bpi2012/controlled/organization_metrics.csv.gz")
    check("organization sizes from 458 to 4,813 cases", (om.cases.min(), om.cases.max()) == (458, 4813))
    pf = pd.read_csv(R / "bpi2012/summary/paired_fitness.csv")
    check(
        "280 paired comparisons with equal mean trace and log fitness",
        len(pf) == 280
        and bool((pf.delta_mean_trace_fitness == 0).all() and (pf.delta_log_fitness == 0).all()),
    )
    second = [
        r.delta_etc_precision
        for r in pf.itertuples()
        if int(r.organization[1:]) > int(r.federation_type[1:]) // 2
    ]
    first = [
        r.delta_etc_precision
        for r in pf.itertuples()
        if int(r.organization[1:]) <= int(r.federation_type[1:]) // 2
    ]
    check(
        "precision unchanged in the first half, falls by 0.018-0.031 in the second half",
        np.allclose(first, 0) and (round(-max(second), 3), round(-min(second), 3)) == (0.018, 0.031),
    )
    grid = pd.read_csv(R / "bpi2012/threshold_grid/observed_vs_realized.csv.gz")
    check(
        "threshold grid: labels equal the rule on the realized counts at every point",
        bool(grid.observed_agrees_with_realized_reference.all()),
    )

    print("\nBPI 2012: random-assignment control (RQ2)")
    parts = pd.read_csv(R / "bpi2012/random_assignment/partitions.csv.gz")
    check(
        "6,000 partitions, no organization-specific label",
        len(parts) == 6000 and int(parts.false_alarm.sum()) == 0,
    )
    check(
        "at most 4 partitions per type with an unequal mark",
        parts.groupby("federation_type").any_unequal.sum().max() <= 4,
    )
    pooled = pd.read_csv(R / "bpi2012/random_assignment/pooled_counts.csv")
    check(
        "only A_CANCELLED and O_SENT_BACK have unmatched events",
        set(pooled[pooled.log_move_cases > 0].element) == {"A_CANCELLED", "O_SENT_BACK"},
    )
    cal = pd.read_csv(R / "bpi2012/random_assignment/per_element_calibration.csv")
    share = cal[cal.element.isin(["A_CANCELLED", "O_SENT_BACK"])].p_below_0_05_share
    check(
        "share of partitions with p < 0.05 is 0.038-0.062",
        (round(share.min(), 3), round(share.max(), 3)) == (0.038, 0.062),
    )
    flags = pd.read_csv(R / "bpi2012/random_assignment/threshold_grid_flags.csv.gz")
    check(
        "every threshold/significance variant: at most one false label per type",
        flags.groupby(["federation_type", "kind", "low", "high", "alpha"]).false_alarm.sum().max() <= 1,
    )


def bpi2015():
    print("\nBPI 2015: five municipalities (RQ4, RQ5)")
    conditions = pd.read_csv(R / "bpi2015/conditions.csv")
    profiles, tables, summaries = {}, {}, {}
    for c in conditions.itertuples():
        folder = R / "bpi2015" / c.folder
        tables[c.condition] = {
            o: pd.read_csv(folder / f"local_{j:03d}.csv") for j, o in enumerate(ORGS, start=1)
        }
        fresh = protocol.federated_profile(tables[c.condition])
        old = (
            pd.read_csv(folder / "profile/profile.csv", keep_default_na=False)
            .set_index("element")
            .loc[fresh.element]
        )
        check(
            f"{c.condition}: profile recomputed from the five count tables",
            np.array_equal(fresh.label, old.label)
            and np.array_equal(fresh.descriptor, old.descriptor)
            and np.allclose(fresh.mu, old.mu, rtol=0, atol=1e-12),
        )
        profiles[c.condition] = fresh
        summaries[c.condition] = pd.read_csv(folder / "organization_summary.csv").set_index("organization")
    s0, p0 = summaries["code/0"], profiles["code/0"].set_index("element")
    t0 = {o: t.set_index("element") for o, t in tables["code/0"].items()}
    check(
        "cases per municipality 1,199, 832, 1,409, 1,053, 1,156",
        s0.loc[ORGS, "cases"].tolist() == [1199, 832, 1409, 1053, 1156],
    )
    check(
        "30 activities cover 48 % of 262,628 events",
        int(s0.events.sum()) == 262628 and round(s0.projected_events.sum() / s0.events.sum() * 100) == 48,
    )
    findings = p0[p0.label.isin(protocol.FINDINGS)]
    check(
        "8 findings in code/0: 3 systematic, 5 organization-specific",
        (len(findings), int((findings.label == "systematic").sum())) == (8, 3),
    )
    paper = {
        "01_HOOFD_500": [0.111, 0.096, 0.134, 0.132, 0.143],
        "01_HOOFD_510_1": [0.122, 0.243, 0.138, 0.109, 0.143],
        "01_HOOFD_510_2": [0.089, 0.177, 0.115, 0.116, 0.229],
        "01_HOOFD_030_2": [0.009, 0.115, 0.027, 0.106, 0.048],
        "02_DRZ_010": [0.010, 0.071, 0.118, 0.026, 0.053],
        "04_BPT_005": [0.021, 0.083, 0.123, 0.033, 0.121],
        "01_HOOFD_491": [0.120, 0.009, 0.018, 0.009, 0.005],
        "01_HOOFD_180": [0.058, 0.013, 0.081, 0.319, 0.028],
    }
    same = {
        "01_HOOFD_500": 13,
        "01_HOOFD_510_1": 13,
        "01_HOOFD_510_2": 13,
        "01_HOOFD_030_2": 12,
        "02_DRZ_010": 11,
        "04_BPT_005": 10,
        "01_HOOFD_491": 10,
        "01_HOOFD_180": 6,
    }
    for e, rates in paper.items():
        got = [round(float(rate(t0[o], e)), 3) for o in ORGS]
        n = sum(profiles[c].set_index("element").loc[e, "label"] == p0.loc[e, "label"] for c in profiles)
        check(
            f'table of findings: {e} {p0.loc[e, "label"]}, same label in {same[e]} of 13',
            got == rates and n == same[e],
            got,
        )
    robust = protocol.robustness({c: p for c, p in profiles.items()}, "code/0", expected_conditions=13)
    check(
        "robust findings: the three systematic labels",
        set(robust[robust.category == "robust finding"].element)
        == {"01_HOOFD_500", "01_HOOFD_510_1", "01_HOOFD_510_2"},
    )
    stored = pd.read_csv(R / "bpi2015/robustness/robustness_categories.csv", keep_default_na=False)
    check(
        "robustness categories equal the stored table", robust.category.tolist() == stored.category.tolist()
    )
    check(
        "ETC precision 0.153-0.180 in code/0",
        (round(s0.etc_precision.min(), 3), round(s0.etc_precision.max(), 3)) == (0.153, 0.180),
    )
    tied = s0.tied_pair_share_projected
    check(
        "43-57 % of consecutive projected event pairs have equal timestamps",
        (round(tied.min() * 100), round(tied.max() * 100)) == (43, 57),
    )
    for cond, n in [("source/0", 10), ("day-code/0", 6), ("day-random-501/0", 24), ("day-random-502/0", 24)]:
        changed = int((profiles[cond].set_index("element").label != p0.label).sum())
        check(f"{cond}: {n} of 30 labels differ from code/0", changed == n, changed)
    fit = {
        "code/0": [0.980, 0.965, 0.975, 0.965, 0.970],
        "day-code/0": [0.974, 0.954, 0.958, 0.959, 0.971],
        "source/0": [0.891, 0.840, 0.888, 0.825, 0.823],
        "day-random-501/0": [0.711, 0.679, 0.701, 0.699, 0.687],
        "day-random-502/0": [0.714, 0.679, 0.704, 0.701, 0.689],
    }
    for cond, v in fit.items():
        got = [round(float(x), 3) for x in summaries[cond].loc[ORGS, "mean_trace_fitness"]]
        check(f"mean trace fitness {cond}", got == v, got)
    for order in ("code", "source"):
        labels = [profiles[f"{order}/{s}"].label.tolist() for s in range(5)]
        fits = [summaries[f"{order}/{s}"].mean_trace_fitness.tolist() for s in range(5)]
        mus = np.array([profiles[f"{order}/{s}"].mu.to_numpy() for s in range(5)])
        check(
            f"{order} order: labels and fitness equal for selection seeds 0-4",
            all(x == labels[0] for x in labels) and all(x == fits[0] for x in fits),
            f"largest change of a pooled rate {float((mus.max(0) - mus.min(0)).max()):.5f}",
        )


def additional():
    print("\nAdditional checks")
    s = pd.read_csv(R / "additional_checks/random_assignment_bpi2015/summary.csv").set_index(
        ["condition", "type"]
    )
    paper = {
        "B2": (0, 0, 0, 0),
        "B4": (0, 0, 0, 0),
        "B5": (0, 0, 0, 0),
        "B8": (3, 1, 21, 14),
        "U2": (0, 0, 0, 0),
        "U4": (1, 0, 2, 2),
        "U8": (8, 5, 223, 249),
    }
    got = {
        t: (
            int(s.loc[("code_0", t), "false_alarm_partitions"]),
            int(s.loc[("source_0", t), "false_alarm_partitions"]),
            int(s.loc[("code_0", t), "thresholds_only_partitions"]),
            int(s.loc[("source_0", t), "thresholds_only_partitions"]),
        )
        for t in paper
    }
    check("BPI 2015 random assignment: table of false organization-specific labels", got == paper)
    check(
        "18 of 14,000 partitions; no Monte Carlo test needed",
        int(s.false_alarm_partitions.sum()) == 18 and int(s.mc_tests.sum()) == 0,
    )
    parts = pd.read_csv(R / "additional_checks/random_assignment_bpi2015/partitions.csv.gz")
    check(
        "partition seeds 20001-21000 for every order and type",
        all(
            sorted(g.seed) == list(range(20001, 21001))
            for _, g in parts.groupby(["condition", "federation_type"])
        ),
    )
    rep = json.loads((R / "additional_checks/local_vs_pooled/report.json").read_text())
    check(
        "local versus pooled: 5,649 cases (2,623 deviating), no different alignment",
        (rep["cases"], rep["deviating_cases"], rep["alignment_differences"]) == (5649, 2623, 0),
    )
    local = pd.concat([pd.read_csv(R / "bpi2015/code_0" / f"local_{j:03d}.csv") for j in range(1, 6)])
    pooled = pd.read_csv(R / "additional_checks/local_vs_pooled/pooled_counts.csv").set_index("element")
    cols = [
        "n_cases",
        "omission_count",
        "violation_count",
        "unmatched_count",
        "log_move_cases",
        "required_cases",
        "executed_cases",
    ]
    check(
        "pooled counts equal the sums of the five local count tables",
        np.array_equal(local.groupby("element")[cols].sum().loc[pooled.index], pooled[cols]),
    )
    con = json.loads((R / "additional_checks/bpi2012_consistency.json").read_text())
    check(
        "BPI 2012 stored results: 8,022 clean-base cases and 14,616 repeated edited traces agree",
        (
            con["clean_cases_checked"],
            con["repeated_deviating_edited_traces"],
            con["cost_or_indicator_mismatches"],
        )
        == (8022, 14616, 0),
    )
    sm = json.loads((R / "additional_checks/silent_moves.json").read_text())
    check(
        "at most 119 silent moves (BPI 2015), 20 (BPI 2012), 18 (controlled runs)",
        (
            sm["bpi2015_max_silent_moves"],
            sm["bpi2012_max_silent_moves_including_evaluation_alignment"],
            sm["bpi2012_controlled_max_silent_moves"],
        )
        == (119, 20, 18),
    )


if __name__ == "__main__":
    bpi2012()
    bpi2015()
    additional()
    print(f'\n{"All checks passed." if not FAILED else str(len(FAILED)) + " check(s) failed."}')
    sys.exit(1 if FAILED else 0)
