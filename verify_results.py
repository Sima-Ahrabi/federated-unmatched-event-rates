"""Check the numbers of the paper against the stored results (no alignment is computed).

The profiles are recomputed from the stored count tables with fedexp.protocol; the
other numbers are read from the result tables.  Requires numpy, pandas and scipy.

The result tables use the label names of the code: systematic, moderate and stable
are the paper's high, intermediate and low pooled rate.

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
TS = [f"{o}/{s}" for o in ("code", "source") for s in range(5)]  # timestamp-preserving
DATE = ["day-code/0", "day-random-501/0", "day-random-502/0"]  # date-only stress tests
PAPER_LABEL = {"systematic": "high", "moderate": "intermediate", "stable": "low"}
FAILED = []


def check(name, ok, detail=""):
    print(("OK    " if ok else "FAIL  ") + name + (f"  [{detail}]" if detail != "" else ""))
    if not ok:
        FAILED.append(name)


def rate(t, e):
    return t.loc[e, "log_move_cases"] / t.loc[e, "executed_cases"]


def members(value):
    return sorted(x for x in str(value).split("|") if x and x != "nan")


def bpi2012():
    print("\nBPI 2012: certification")
    cert = pd.read_csv(R / "bpi2012/certification.csv")
    move = cert[cert.operator == "move_first_to_end"]
    check(
        "51 activity-edit pairs, 29 certified; 4 of 17 move-to-end pairs",
        (len(cert), int(cert.certified.sum()), len(move), int(move.certified.sum())) == (51, 29, 17, 4),
    )
    check(
        "certified move-to-end targets: A_SUBMITTED, A_ACCEPTED, O_SELECTED, O_SENT_BACK",
        set(move[move.certified].target) == {"A_SUBMITTED", "A_ACCEPTED", "O_SELECTED", "O_SENT_BACK"},
    )
    by_operator = cert.groupby("operator").certified.sum().to_dict()
    check(
        "certified pairs per edit: move-to-end 4, duplicate 15, delete 10",
        by_operator == {"move_first_to_end": 4, "duplicate_first": 15, "delete_first": 10},
        by_operator,
    )
    rejected = move[~move.certified].screening_category.value_counts().to_dict()
    check(
        "13 rejected move-to-end pairs: 7 all fitting, 4 not isolated, 2 below 95 % non-fitting",
        rejected == {"absorbed": 7, "not_isolated_under_every_salt": 4, "low_visibility": 2},
        rejected,
    )
    ni = move[move.screening_category == "not_isolated_under_every_salt"]
    share = ni.attributed_cases_salt_0 / ni.nonfitting
    check(
        "not isolated move-to-end pairs: target alone in 40-96 % of non-fitting cases (seed 0)",
        (round(share.min() * 100), round(share.max() * 100)) == (40, 96),
        dict(zip(ni.target, share.round(3))),
    )
    dup = cert[(cert.operator == "duplicate_first") & cert.certified]
    check(
        "certified duplicates: deviations only on the target in all non-fitting cases, seeds 0-4",
        all(
            (dup[f"attributed_cases_salt_{s}"] == dup.nonfitting).all()
            and (dup[f"mixed_salt_{s}"] == 0).all()
            and (dup[f"displaced_salt_{s}"] == 0).all()
            for s in range(5)
        ),
    )

    print("\nBPI 2012: controlled experiments, recovery (RQ2)")
    rec = pd.read_csv(R / "bpi2012/summary/recovery.csv")
    edited = ~((rec.design == "E_common") & (rec.role == "E-O"))
    check(
        "designed label in 539 of 540 edited-target assessments (599 of 600 with the control)",
        (int(edited.sum()), int(rec.loc[edited, "recovered"].sum()), len(rec), int(rec.recovered.sum()))
        == (540, 539, 600, 599),
    )
    miss = rec[~rec.recovered]
    check(
        "the single miss is R, intermediate-rate target, U8, seed 107",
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
        "no binomial prediction or recovery interval in the stored recovery tables",
        not any("predict" in c or "ci95" in c for f in ("recovery.csv", "recovery_by_target.csv", "recovery_by_type.csv")
                for c in pd.read_csv(R / "bpi2012/summary" / f, nrows=0).columns),
    )
    check(
        "smallest isolated attribution share 98.6 %",
        round(float(rec.loc[edited, "isolated_attribution_rate"].min()) * 100, 1) == 98.6,
    )
    counts = pd.read_csv(R / "bpi2012/controlled/local_counts.csv.gz")
    stored = pd.read_csv(R / "bpi2012/controlled/profiles.csv.gz", keep_default_na=False)
    fresh_all = {}
    same = non_target = non_target_bad = 0
    for (typ, seed, design), group in counts.groupby(["federation_type", "seed", "design"]):
        fresh = protocol.federated_profile({o: g for o, g in group.groupby("organization")}).set_index(
            "element"
        )
        fresh_all[(typ, seed, design)] = fresh
        old = stored[(stored.federation_type == typ) & (stored.seed == seed) & (stored.design == design)]
        old = old.set_index("element").loc[fresh.index]
        same += int(
            np.array_equal(fresh.label, old.label)
            and np.array_equal(fresh.H, old.H)
            and np.allclose(fresh.mu, old.mu, rtol=0, atol=1e-12)
        )
        targets = set(rec[(rec.federation_type == typ) & (rec.seed == seed) & (rec.design == design)].target)
        if design == "E_common":
            targets = {"A_SUBMITTED"}
        rest = fresh.loc[~fresh.index.isin(targets)]
        non_target += len(rest)
        non_target_bad += int((rest.label != "stable").sum())
    check("300 controlled profiles recomputed from the count tables", same == 300, same)
    check("all 4,560 unedited activity-run assessments low pooled rate", (non_target, non_target_bad) == (4560, 0))

    inj = pd.read_csv(R / "bpi2012/controlled/injection_summary.csv.gz")
    sel = inj[inj.selected & (inj.requested_rate > 0)].copy()
    base = sel.exposure.where(sel.rate_base == "exposed", sel.cases)
    sel["probability"] = sel.requested_rate * base / sel.eligible_cases
    check(
        "edit probability r_i = q b_i / u_i at most 0.58 (E_common)",
        round(float(sel.probability.max()), 2) <= 0.58 and sel.loc[sel.probability.idxmax(), "design"] == "E_common",
        {d: round(float(v), 3) for d, v in sel.groupby("design").probability.max().items()},
    )
    paired = {
        d: inj[inj.design == d].groupby(["federation_type", "seed", "organization"]).modified_cases.sum()
        for d in ("E_common", "E_split")
    }
    check("E_split edits as many cases per organization as E_common", paired["E_common"].equals(paired["E_split"]))
    exact = total = 0
    for r in rec[rec.expected_label == "organization-specific"].itertuples():
        k = int(r.federation_type[1:])
        orgs = [f"O{i:02d}" for i in range(1, k + 1)]
        intended = {
            "R-org": orgs[-1:],
            "D-org": orgs[-1:],
            "E-A": orgs[: k // 2],
            "E-O": orgs[k // 2 :],
        }[r.role]
        run = inj[(inj.federation_type == r.federation_type) & (inj.seed == r.seed) & (inj.design == r.design)]
        edited_orgs = sorted(run[(run.target == r.target) & (run.modified_cases > 0)].organization)
        high = members(fresh_all[(r.federation_type, r.seed, r.design)].loc[r.target, "H"])
        total += 1
        exact += int(high == edited_orgs == intended)
    check(
        "High(e) equals the intended (edited) organizations for every organization-specific target",
        (exact, total) == (240, 240),
        f"{exact} of {total}",
    )
    m = counts[
        (counts.federation_type == "U8") & (counts.seed == 107) & (counts.design == "R") & (counts.element == "O_SELECTED")
    ].set_index("organization")
    small = (m.log_move_cases / m.executed_cases).drop("O01")
    mp = fresh_all[("U8", 107, "R")].loc["O_SELECTED"]
    check(
        "the miss: rates 0.021-0.126 in the seven small organizations, one >= 0.10, three < 0.05, p = 0.00102 < 0.05/17",
        (round(small.min(), 3), round(small.max(), 3), int((small >= 0.10).sum()), int((small < 0.05).sum()))
        == (0.021, 0.126, 1, 3)
        and round(float(mp.p_value), 5) == 0.00102
        and int(mp.J) == 17,
    )
    h = stored[(stored.design == "H") & (stored.element == "A_ACCEPTED")]
    check(
        "design H: all 60 runs high pooled rate; 59 reject equal rates, 57 unequal marks",
        (len(h), int((h.label == "systematic").sum()), int((h.p_value < h.alpha_adj).sum()), int((h.descriptor == "unequal").sum()))
        == (60, 60, 59, 57),
    )
    om = pd.read_csv(R / "bpi2012/controlled/organization_metrics.csv.gz")
    check("organization sizes from 458 to 4,813 cases", (om.cases.min(), om.cases.max()) == (458, 4813))

    print("\nBPI 2012: equal fitness (RQ3)")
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

    print("\nBPI 2012: thresholds and significance level (RQ4)")
    grid = pd.read_csv(R / "bpi2012/threshold_grid/observed_vs_realized.csv.gz")
    check(
        "threshold grid: labels equal the rule on the realized counts at every point",
        bool(grid.observed_agrees_with_realized_reference.all()),
    )
    grid = grid.join(rec.groupby(["design", "role"]).expected_label.first(), on=["design", "role"])
    grid["recovered"] = grid.observed_label == grid.expected_label
    cells = grid.groupby(["kind", "design", "role", "low", "high", "alpha"]).recovered.agg(["sum", "count"]).reset_index()
    # designed rates per target (share of exposed cases; 0 where a target is not edited; for
    # E_split O_SELECTED the share of exposed cases is at least 0.20)
    designed = {
        "R-org": (0.30, 0.0), "R-sys": (0.15,), "R-mod": (0.075,), "R-stb": (0.01,), "D-org": (0.15, 0.0),
        "H": (0.20, 0.40), "E-A": (0.20, 0.0), "E-O": (0.20, 0.0),
    }
    thr = cells[cells.kind == "threshold_grid"].copy()
    thr["near"] = [
        min(min(abs(c.low - x), abs(c.high - x)) for x in designed[c.role]) <= 0.01 + 1e-9 for c in thr.itertuples()
    ]
    thr["share"] = thr["sum"] / thr["count"]
    low = thr.loc[thr.share.idxmin()]
    check(
        "grid: recovery >= 0.98 unless a threshold is within 0.01 of a designed rate; lowest 40/60 (R intermediate, 0.07/0.08)",
        thr[~thr.near].share.min() >= 0.98
        and (int(low["sum"]), low.role, low.low, low.high) == (40, "R-mod", 0.07, 0.08),
    )
    alpha = cells[(cells.kind == "alpha_sensitivity") & ~((cells.design == "E_common") & (cells.role == "E-O"))]
    by_alpha = alpha.groupby("alpha")["sum"].sum().to_dict()
    check("alpha = 0.01: 540 of 540 edited targets; alpha = 0.10: 539 as in the primary", by_alpha == {0.01: 540, 0.05: 539, 0.1: 539}, by_alpha)

    print("\nBPI 2012: random-assignment control (RQ2)")
    parts = pd.read_csv(R / "bpi2012/random_assignment/partitions.csv.gz")
    check(
        "6,000 partitions, no organization-specific label; upper 95 % bound 0.0037",
        len(parts) == 6000
        and int(parts.false_alarm.sum()) == 0
        and round(protocol.clopper_pearson(0, 1000)[1], 4) == 0.0037,
    )
    check(
        "at most 4 partitions per type with an unequal mark",
        parts.groupby("federation_type").any_unequal.sum().max() <= 4,
    )
    pooled = pd.read_csv(R / "bpi2012/random_assignment/pooled_counts.csv")
    check(
        "only A_CANCELLED and O_SENT_BACK have unmatched events, both with pooled rates above 0.10",
        set(pooled[pooled.log_move_cases > 0].element) == {"A_CANCELLED", "O_SENT_BACK"}
        and bool((pooled[pooled.log_move_cases > 0].log_move_cases / pooled[pooled.log_move_cases > 0].executed_cases >= 0.10).all()),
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
    print("\nBPI 2015: five municipalities (RQ4)")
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
        profiles[c.condition] = fresh.set_index("element")
        summaries[c.condition] = pd.read_csv(folder / "organization_summary.csv").set_index("organization")
    check("13 conditions", sorted(profiles) == sorted(TS + DATE))
    s0, p0 = summaries["code/0"], profiles["code/0"]
    t0 = {o: t.set_index("element") for o, t in tables["code/0"].items()}
    check(
        "cases per municipality 1,199, 832, 1,409, 1,053, 1,156",
        s0.loc[ORGS, "cases"].tolist() == [1199, 832, 1409, 1053, 1156],
    )
    cover = (s0.projected_events / s0.events).loc[ORGS]
    check(
        "30 activities, present in every municipality, cover 48 % of 262,628 events (43-53 % per municipality)",
        len(p0) == 30
        and all((t.executed_cases > 0).all() for t in t0.values())
        and int(s0.events.sum()) == 262628
        and round(s0.projected_events.sum() / s0.events.sum() * 100) == 48
        and (round(cover.min() * 100), round(cover.max() * 100)) == (43, 53),
    )
    check("three cases with an empty projected trace", int(s0.empty_projected_cases.sum()) == 3)
    findings = p0[p0.label.isin(protocol.FINDINGS)]
    check(
        "8 findings in code/0: 3 high pooled rate, 5 organization-specific",
        (len(findings), int((findings.label == "systematic").sum())) == (8, 3),
    )
    # Table of findings: rates, bold (>= 0.10) and italic (< 0.05) municipalities, label,
    # n, mu, p, and the conditions with the primary label (TS: 10 timestamp-preserving,
    # Date: 3 date-only).  p = None means p < 1e-12.
    paper = {
        "01_HOOFD_500": ([0.111, 0.096, 0.134, 0.132, 0.143], [1, 3, 4, 5], [], "high", 2853, 0.125, 0.137, 10, 3),
        "01_HOOFD_510_1": ([0.122, 0.243, 0.138, 0.109, 0.143], [1, 2, 3, 4, 5], [], "high", 4406, 0.146, None, 10, 3),
        "01_HOOFD_510_2": ([0.089, 0.177, 0.115, 0.116, 0.229], [2, 3, 4, 5], [], "high*", 4444, 0.144, None, 10, 3),
        "01_HOOFD_030_2": ([0.009, 0.115, 0.027, 0.106, 0.048], [2, 4], [1, 3, 5], "org", 4348, 0.046, None, 10, 2),
        "02_DRZ_010": ([0.010, 0.071, 0.118, 0.026, 0.053], [3], [1, 4], "org", 3739, 0.057, None, 10, 1),
        "04_BPT_005": ([0.021, 0.083, 0.123, 0.033, 0.121], [3, 5], [1, 4], "org", 3812, 0.078, None, 10, 0),
        "01_HOOFD_491": ([0.120, 0.009, 0.018, 0.009, 0.005], [1], [2, 3, 4, 5], "org", 2951, 0.031, None, 10, 0),
        "01_HOOFD_180": ([0.058, 0.013, 0.081, 0.319, 0.028], [4], [2, 5], "org", 5127, 0.100, None, 5, 1),
    }
    label_of = {"high": ("systematic", ""), "high*": ("systematic", "unequal"), "org": ("organization-specific", "")}
    for e, (rates, bold, italic, lab, n, mu, p, ts, date) in paper.items():
        x = p0.loc[e]
        got = [round(float(rate(t0[o], e)), 3) for o in ORGS]
        n_ts = sum(profiles[c].loc[e, "label"] == x.label for c in TS)
        n_date = sum(profiles[c].loc[e, "label"] == x.label for c in DATE)
        ok_p = round(float(x.p_value), 3) == p if p is not None else float(x.p_value) < 1e-12
        check(
            f"table of findings: {e} {lab}, n {n}, mu {mu}; label alone kept in {ts} of 10 "
            f"timestamp-preserving and {date} of 3 date-only conditions",
            got == rates
            and members(x.H) == [f"BPIC15_{i}" for i in bold]
            and members(x.L) == [f"BPIC15_{i}" for i in italic]
            and (x.label, x.descriptor) == label_of[lab]
            and int(x.exposure_total) == n
            and round(float(x.mu), 3) == mu
            and ok_p
            and str(x.test) == "asymptotic"
            and (n_ts, n_date) == (ts, date),
            got,
        )
    # Robustness table of the paper: TS and Date count the conditions that keep the primary
    # label and, for an organization-specific finding, every primary high-rate municipality.
    robustness_table = {
        "01_HOOFD_030_2": (10, 0), "02_DRZ_010": (10, 1), "01_HOOFD_491": (10, 0),
        "04_BPT_005": (5, 0), "01_HOOFD_180": (5, 1),
        "01_HOOFD_510_2": (10, 3), "01_HOOFD_500": (10, 3), "01_HOOFD_510_1": (10, 3),
    }

    def kept(c, e):
        x0, x = p0.loc[e], profiles[c].loc[e]
        if x.label != x0.label:
            return False
        return x0.label != protocol.ORG_SPECIFIC or set(members(x0.H)) <= set(members(x.H))

    got_rt = {e: (sum(kept(c, e) for c in TS), sum(kept(c, e) for c in DATE)) for e in robustness_table}
    check(
        "robustness table: TS and Date (label and every primary high-rate municipality kept) for the eight findings",
        got_rt == robustness_table and set(robustness_table) == set(findings.index),
        got_rt,
    )
    check("alpha/J = 0.0017 (J = 30)", int(p0.J.iloc[0]) == 30 and round(0.05 / 30, 4) == 0.0017)
    high = p0[p0.label == "systematic"]
    check(
        "high pooled-rate findings: all local rates >= 0.05; two reject equal rates; unequal mark only for 510_2",
        all(rate(t0[o], e) >= 0.05 for e in high.index for o in ORGS)
        and set(high[high.p_value < high.alpha_adj].index) == {"01_HOOFD_510_1", "01_HOOFD_510_2"}
        and set(high[high.descriptor == "unequal"].index) == {"01_HOOFD_510_2"},
    )
    others = p0[p0.label == "stable"].index
    ever = [e for e in others if any(profiles[c].loc[e, "label"] in protocol.FINDINGS for c in profiles)]
    check(
        "22 other activities low in code/0: 17 are findings in another condition, 5 never",
        (len(others), len(ever)) == (22, 17),
    )
    org_specific = list(p0[p0.label == "organization-specific"].index)
    check(
        "pi = lambda and omega = 0 for the 8 findings in every municipality (code/0)",
        all(
            t0[o].loc[e, "violation_count"] == t0[o].loc[e, "log_move_cases"] and t0[o].loc[e, "omission_count"] == 0
            for e in findings.index
            for o in ORGS
        ),
    )
    check(
        "exactly one unmatched occurrence per affected case for the 5 organization-specific findings",
        all(t0[o].loc[e, "unmatched_count"] == t0[o].loc[e, "log_move_cases"] for e in org_specific for o in ORGS),
    )
    grid, _ = protocol.threshold_grid(tables["code/0"])
    stored_grid = pd.read_csv(R / "bpi2015/code_0/profile/threshold_grid.csv")
    variant = protocol.denominator_variant(tables["code/0"]).set_index("element")
    changed = {
        e: sorted({(g.tau_low, g.tau_high, g.alpha, g.label) for g in grid[grid.element == e].itertuples() if g.label != "systematic"})
        for e in high.index
    }
    check(
        "grid and alpha variants: only 01_HOOFD_500 changes, to intermediate at tau_high = 0.14; also with all-case rates",
        grid.label.tolist() == stored_grid.label.tolist()
        and {e for e, v in changed.items() if v} == {"01_HOOFD_500"}
        and {(lo, hi, lab) for lo, hi, _, lab in changed["01_HOOFD_500"]} == {(lo, 0.14, "moderate") for lo in protocol.GRID_LOW}
        and variant.loc["01_HOOFD_500", "all_cases"] == "moderate"
        and (variant.loc[["01_HOOFD_510_1", "01_HOOFD_510_2"], "all_cases"] == "systematic").all(),
    )
    x = t0["BPIC15_1"].loc["01_HOOFD_491"]
    rest = [rate(t0[o], "01_HOOFD_491") for o in ORGS[1:]]
    check(
        "01_HOOFD_491: 66 of 552 exposed cases in municipality 1 (0.120), 0.005-0.018 elsewhere",
        (int(x.log_move_cases), int(x.executed_cases)) == (66, 552)
        and (round(min(rest), 3), round(max(rest), 3)) == (0.005, 0.018),
    )
    drz = [rate(t0[o], "02_DRZ_010") for o in ORGS]
    check(
        "02_DRZ_010: 0.118 in municipality 3, 0.010-0.071 elsewhere",
        round(drz[2], 3) == 0.118 and (round(min(drz[:2] + drz[3:]), 3), round(max(drz[:2] + drz[3:]), 3)) == (0.010, 0.071),
    )

    def high_set(c, e):
        return members(profiles[c].loc[e, "H"])

    check(
        "030_2, DRZ_010 and 491 keep every primary high-rate municipality in all 10 timestamp-preserving conditions",
        all(set(high_set("code/0", e)) <= set(high_set(c, e)) for e in ["01_HOOFD_030_2", "02_DRZ_010", "01_HOOFD_491"] for c in TS),
    )
    check(
        "491: municipality 1 and DRZ_010: municipality 3 are the only high-rate municipalities in all 10",
        all(high_set(c, "01_HOOFD_491") == ["BPIC15_1"] and high_set(c, "02_DRZ_010") == ["BPIC15_3"] for c in TS),
    )
    check(
        "04_BPT_005: high-rate municipalities 3 and 5 in code order, only 3 in all five source-order conditions",
        all(high_set(f"code/{s}", "04_BPT_005") == ["BPIC15_3", "BPIC15_5"] for s in range(5))
        and all(high_set(f"source/{s}", "04_BPT_005") == ["BPIC15_3"] for s in range(5)),
    )
    check(
        "01_HOOFD_180: label kept in the five code-order conditions, lost in the five source-order conditions",
        all(profiles[f"code/{s}"].loc["01_HOOFD_180", "label"] == "organization-specific" for s in range(5))
        and all(profiles[f"source/{s}"].loc["01_HOOFD_180", "label"] != "organization-specific" for s in range(5)),
    )
    check(
        "02_DRZ_010: municipality 3 high in all 13; high pooled rate only under random order within a date, all five high",
        all("BPIC15_3" in high_set(c, "02_DRZ_010") for c in profiles)
        and sorted(c for c in profiles if profiles[c].loc["02_DRZ_010", "label"] == "systematic")
        == ["day-random-501/0", "day-random-502/0"]
        and all(high_set(c, "02_DRZ_010") == ORGS for c in ["day-random-501/0", "day-random-502/0"]),
    )
    robust = protocol.robustness({c: p.reset_index() for c, p in profiles.items()}, "code/0", expected_conditions=13)
    check(
        "robust findings: the three high pooled-rate labels",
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
        changed = int((profiles[cond].label != p0.label).sum())
        check(f"{cond}: {n} of 30 labels differ from code/0", changed == n, changed)
    moves = {e: (round(float(p0.loc[e, "mu"]), 3), round(float(profiles["source/0"].loc[e, "mu"]), 3)) for e in high.index}
    check(
        "code to source order: pooled rates 0.125 -> 0.813, 0.146 -> 0.247, 0.144 -> 0.151; labels unchanged",
        moves == {"01_HOOFD_500": (0.125, 0.813), "01_HOOFD_510_1": (0.146, 0.247), "01_HOOFD_510_2": (0.144, 0.151)}
        and all(profiles["source/0"].loc[e, "label"] == "systematic" for e in high.index),
        moves,
    )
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
    largest = {}
    for order in ("code", "source"):
        labels = [profiles[f"{order}/{s}"].label.tolist() for s in range(5)]
        fits = [summaries[f"{order}/{s}"].mean_trace_fitness.tolist() for s in range(5)]
        mus = np.array([profiles[f"{order}/{s}"].mu.to_numpy() for s in range(5)])
        largest[order] = float((mus.max(0) - mus.min(0)).max())
        check(
            f"{order} order: labels and fitness equal for selection seeds 0-4",
            all(x == labels[0] for x in labels) and all(x == fits[0] for x in fits),
        )
    # "at most" = the stored maximum rounded up (0.000454 -> 0.00046, 0.026087 -> 0.0261)
    check(
        "selection seeds 0-4: pooled rates vary by at most 0.00046 (code) and 0.0261 (source)",
        0.00045 < largest["code"] <= 0.00046 and 0.0260 < largest["source"] <= 0.0261,
        {k: round(v, 6) for k, v in largest.items()},
    )
    hours = {
        order: max(float(summaries[c].alignment_seconds.max()) for c in profiles if c.startswith(order)) / 3600
        for order in ("code", "source", "day-random")
    }
    check(
        "alignment time of one municipality at most about 20 min (code), 2.9 h (source), 4.5 h (random within a date)",
        (round(hours["code"] * 60), round(hours["source"], 1), round(hours["day-random"], 1)) == (20, 2.9, 4.5),
        {k: round(v, 2) for k, v in hours.items()},
    )
    return tables, profiles


def additional(tables, profiles):
    print("\nAdditional checks: random assignment on BPI 2015 (RQ2)")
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
        "18 of 14,000 partitions; at most 8 (upper 95 % bound 0.0157); no Monte Carlo test needed",
        int(s.false_alarm_partitions.sum()) == 18
        and int(s.false_alarm_partitions.max()) == 8
        and round(protocol.clopper_pearson(8, 1000)[1], 4) == 0.0157
        and int(s.mc_tests.sum()) == 0,
    )
    with_unmatched = {
        c: int((sum(t.set_index("element").log_move_cases for t in tables[c].values()) > 0).sum())
        for c in ("code/0", "source/0")
    }
    check(
        "activities with unmatched events: 29 in code order, 30 in source order",
        with_unmatched == {"code/0": 29, "source/0": 30},
        with_unmatched,
    )
    parts = pd.read_csv(R / "additional_checks/random_assignment_bpi2015/partitions.csv.gz")
    check(
        "partition seeds 20001-21000 for every order and type",
        all(
            sorted(g.seed) == list(range(20001, 21001))
            for _, g in parts.groupby(["condition", "federation_type"])
        ),
    )
    mus = []
    for cond, name in (("code_0", "code/0"), ("source_0", "source/0")):
        alarms = parts[(parts.condition == cond) & (parts.any_orgspec == 1)]
        elements = {e for v in alarms.orgspec_elems for e in members(v)}
        mus += [float(protocol.federated_profile(tables[name]).set_index("element").loc[e, "mu"]) for e in elements]
    check("false labels concern activities with pooled rates 0.046-0.078", (round(min(mus), 3), round(max(mus), 3)) == (0.046, 0.078))
    cal = pd.read_csv(R / "additional_checks/random_assignment_bpi2015/calibration.csv.gz")
    below = cal.groupby(["condition", "federation_type", "element"]).p_value.apply(lambda p: float((p < 0.05).mean()))
    check(
        "asymptotic tests: share of partitions with p < 0.05 is 0.031-0.067 per activity",
        (round(below.min(), 3), round(below.max(), 3)) == (0.031, 0.067),
    )

    print("\nAdditional checks: local versus pooled (RQ1)")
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

    print("\nAdditional checks: reference models and fitness condition")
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
    models = json.loads((R / "additional_checks/reference_models.json").read_text())
    hashes = json.loads((ROOT / "data/required_inputs.json").read_text())
    for name, (visible, silent, d, q) in {"bpi2012": (17, 19, 2, 3), "bpi2015": (30, 75, 3, 15)}.items():
        m = models[name]
        empty = m["empty_trace"]
        check(
            f"{name} reference model: {visible} visible and {silent} silent transitions, unique names, "
            f"one transition per activity; empty-trace alignment D = {d}, Q = {q}",
            m["sha256"] == hashes[m["file"]]
            and (m["visible_transitions"], m["silent_transitions"]) == (visible, silent)
            and all(v is not False for v in m["requirements"].values())
            and (empty["D"], empty["Q"], empty["fewest_visible_transitions_of_a_complete_run"]) == (d, q, d)
            and empty["selected_alignment"] == {"cost": 10000 * d + q, "D": d, "Q": q},
        )

    print("\nAdditional checks: pooled-rate ranges of the BPI 2015 activities over the 13 conditions")
    ranges = pd.read_csv(R / "additional_checks/bpi2015_rate_ranges.csv").set_index("element")
    mu = pd.DataFrame({c: p.mu for c, p in profiles.items()})
    fresh = pd.DataFrame(
        {
            "mu_code_0": mu["code/0"],
            "mu_timestamp_min": mu[TS].min(axis=1),
            "mu_timestamp_max": mu[TS].max(axis=1),
            "mu_date_only_min": mu[DATE].min(axis=1),
            "mu_date_only_max": mu[DATE].max(axis=1),
        }
    ).loc[ranges.index]
    shown = ranges.loc[ranges.label_code_0.isin(protocol.FINDINGS), fresh.columns].round(3)
    check(
        "rate-range table equals the 13 recomputed profiles",
        np.allclose(ranges[fresh.columns], fresh, rtol=0, atol=1e-12)
        and (ranges.label_code_0 == profiles["code/0"].label.loc[ranges.index]).all(),
        "; ".join(f"{e}: {r.mu_code_0} TS {r.mu_timestamp_min}-{r.mu_timestamp_max} "
                  f"Date {r.mu_date_only_min}-{r.mu_date_only_max}" for e, r in shown.iterrows()),
    )

    print("\nAdditional checks: names of the BPI 2015 activity codes")
    names = pd.read_csv(R / "additional_checks/activity_names_bpi2015/names.csv")
    by_name = pd.read_csv(R / "additional_checks/activity_names_bpi2015/cases_by_name.csv")
    first = {
        "01_HOOFD_500": ["register objection and appeal periods"],
        "01_HOOFD_510_1": ["transcript decision environmental permit to stakeholders"],
        "01_HOOFD_510_2": ["enter senddate decision environmental permit"],
        "01_HOOFD_030_2": ["enter senddate acknowledgement"],
        "02_DRZ_010": ["forward to the competent authority"],
        "04_BPT_005": ["regular procedure without MER", "no permit required for application"],
        "01_HOOFD_491": ["submit decision", "register date environmental permit decision"],
        "01_HOOFD_180": ["procedure change", "activities regular procedure"],
    }
    got = {e: names[names.element == e].sort_values("events", ascending=False).name_en.tolist() for e in first}
    check("English names of the eight findings (the more frequent first)", got == first)
    local0 = pd.concat(
        [t.assign(organization=o) for o, t in tables["code/0"].items()]
    ).set_index(["element", "organization"])
    sums = by_name.groupby(["element", "organization"])[["exposed_cases", "unmatched_cases"]].sum()
    check(
        "name-level counts add up to the shared counts n_i(e) and a_i(e) of code/0",
        np.array_equal(sums.exposed_cases, local0.loc[sums.index, "executed_cases"])
        and np.array_equal(sums.unmatched_cases, local0.loc[sums.index, "log_move_cases"])
        and len(sums) == 150,
    )
    b = by_name[by_name.element == "01_HOOFD_491"].set_index(["organization", "name_en"])
    reg, sub = "register date environmental permit decision", "submit decision"
    second = b.xs(reg, level="name_en")
    other = second.drop("BPIC15_1")
    exposed_other = int(b.drop("BPIC15_1", level="organization").exposed_cases.sum())
    check(
        "491: all 91 unmatched in the second name; none of 2,423 cases with the first; "
        "M1 112 of 552, others 416 of 2,399; within the second name M1 66 of 112, others 3-13 of 80-133",
        int(second.unmatched_cases.sum()) == 91
        and int(b.xs(sub, level="name_en").unmatched_cases.sum()) == 0
        and int(b.xs(sub, level="name_en").exposed_cases.sum()) == 2423
        and "both names" not in b.index.get_level_values("name_en")
        and (int(second.loc["BPIC15_1", "exposed_cases"]), int(b.loc["BPIC15_1"].exposed_cases.sum())) == (112, 552)
        and (int(other.exposed_cases.sum()), exposed_other) == (416, 2399)
        and int(second.loc["BPIC15_1", "unmatched_cases"]) == 66
        and (int(other.unmatched_cases.min()), int(other.unmatched_cases.max())) == (3, 13)
        and (int(other.exposed_cases.min()), int(other.exposed_cases.max())) == (80, 133),
    )
    um = by_name.groupby(["element", "name_en"]).unmatched_cases.sum()
    check(
        "180: all 513 unmatched in 'procedure change'; BPT_005: 294 of 297 in 'regular procedure without MER'",
        (int(um["01_HOOFD_180"]["procedure change"]), int(um["01_HOOFD_180"].sum())) == (513, 513)
        and (int(um["04_BPT_005"]["regular procedure without MER"]), int(um["04_BPT_005"].sum())) == (294, 297),
    )


def pairwise():
    print("\nAdditional checks: pairwise Welch baseline on the same activity measurements (RQ3)")
    sys.path.insert(0, str(ROOT / "additional_checks"))
    import pairwise_baseline as pb

    out = R / "additional_checks/pairwise_baseline"
    pairs15, act15 = pb.bpi2015(R)
    run12, tgt12 = pb.bpi2012(R)
    stored = {
        "bpi2015_code0_pairs.csv": pairs15,
        "bpi2015_code0_by_activity.csv": act15,
        "bpi2012_controlled_by_run.csv": run12,
        "bpi2012_controlled_by_target.csv": tgt12,
    }
    same = True
    for name, fresh in stored.items():
        old = pd.read_csv(out / name)
        num = fresh.select_dtypes("number").columns
        same &= list(old.columns) == list(fresh.columns) and len(old) == len(fresh)
        same &= bool(np.allclose(old[num].astype(float), fresh[num].astype(float), rtol=0, atol=1e-12, equal_nan=True))
    check("the four stored tables equal a recomputation from the stored count tables", same)
    s = pb.summary(pairs15, act15, run12, tgt12)
    check("stored summary.json equals the recomputation", json.loads((out / "summary.json").read_text()) == json.loads(json.dumps(s)))
    b = s["bpi2015_code0"]
    check(
        "BPI 2015 code/0: 300 tests; 11 activities with a significant pair after Bonferroni "
        "(5 organization-specific, 2 high, 4 low pooled rate); 19 without correction",
        (b["tests"], b["activities_with_significant_pair_bonferroni"], b["activities_with_significant_pair_uncorrected"])
        == (300, 11, 19)
        and b["flagged_by_label"] == {"organization-specific": 5, "systematic": 2, "stable": 4},
    )
    check(
        "every organization-specific activity has a significant high-low pair; 15 of the 18 high-low pairs are significant",
        b["organization_specific_with_significant_high_low_pair"] == 5 and b["organization_specific_high_low_pairs"] == [15, 18],
    )
    sig = pairs15[pairs15.significant_bonferroni]
    check(
        "45 significant pairs, 15 of them high-low; 01_HOOFD_500 (high pooled rate) has none",
        (len(sig), int((sig.pair_type == "high-low").sum())) == (45, 15) and b["high_pooled_not_flagged"] == ["01_HOOFD_500"],
    )
    low = pd.DataFrame(b["low_pooled_flagged"]).T
    check(
        "the four low pooled-rate activities with a significant pair: pooled rates 0.012-0.0496 (< 0.05), "
        "local rates up to 0.082",
        sorted(low.index) == ["01_HOOFD_011", "01_HOOFD_065_2", "01_HOOFD_200", "01_HOOFD_370"]
        and round(low.mu.min(), 3) == 0.012 and low.mu.max() < 0.05 and round(low.max_rate.max(), 3) == 0.082,
    )
    c = s["bpi2012_controlled"]
    h = c["design_H"]
    check(
        "design H: a significant pair in 59 of 60 runs (199 of 700 pairs); every local rate >= 0.158; "
        "high pooled rate in all 60",
        (h["runs_with_significant_pair_bonferroni"], h["significant_pairs"], h["recovered_high_pooled_by_rule"])
        == (59, [199, 700], 60)
        and round(h["smallest_local_rate"], 3) == 0.158,
    )
    check(
        "R targets with equal designed rates: a significant pair in 0, 2 and 1 of 60 runs (16, 14, 17 without correction)",
        c["R_equal_rate_targets_runs_with_significant_pair_bonferroni"] == {"R-sys": 0, "R-mod": 2, "R-stb": 1}
        and c["R_equal_rate_targets_runs_with_significant_pair_uncorrected"] == {"R-sys": 16, "R-mod": 14, "R-stb": 17},
    )
    check(
        "organization-specific targets (R, D, E_split): a significant high-low pair in all 60 runs each",
        all(v["with_significant_high_low_pair_bonferroni"] == 60 == v["runs"] for v in c["organization_specific_targets"].values()),
    )
    check(
        "unedited activities: no significant pair in 4,500 activity-runs (10 without correction)",
        (c["unedited_activity_runs"], c["unedited_with_significant_pair_bonferroni"], c["unedited_with_significant_pair_uncorrected"])
        == (4500, 0, 10),
    )
    ctrl = tgt12[(tgt12.design == "E_common") & (tgt12.role == "E-O")].iloc[0]
    check(
        "with the E_common control: no significant pair in 4,560 assessments of unedited activities",
        c["unedited_activity_runs"] + int(ctrl.runs) == 4560 and int(ctrl.runs_any_significant_pair_bonferroni) == 0,
    )
    eq = tgt12[(tgt12.design == "R") & tgt12.role.isin(["R-sys", "R-mod", "R-stb"])].set_index("role")
    check(
        "Table 'pairwise': designed label in 240 of 240 organization-specific target runs and in 60, 59, 60 "
        "runs of R's equal-rate targets",
        sum(v["recovered_by_rule"] for v in c["organization_specific_targets"].values()) == 240
        and [int(eq.loc[r, "recovered_by_rule"]) for r in ("R-sys", "R-mod", "R-stb")] == [60, 59, 60],
    )
    lo, hi = protocol.wilson(13, 123)
    check("030_2, municipality 4: 13 of 123 (0.106), Wilson interval 0.063-0.172", (round(lo, 3), round(hi, 3)) == (0.063, 0.172))


def heldout():
    print("\nAdditional checks: reference learned from separate cases (BPI 2015, RQ4)")
    import hashlib

    H = R / "additional_checks/heldout_bpi2015"
    rules = json.loads((H / "rules.json").read_text(encoding="utf-8"))
    stored_hash = rules.pop("rules_sha256")
    check(
        "rules.json is intact (SHA-256 of the rules); split seed 20151, IMf noise 0.10, primary analysis parameters",
        hashlib.sha256(json.dumps(rules, sort_keys=True, default=str).encode()).hexdigest() == stored_hash
        and rules["split"]["seed"] == 20151 and rules["discovery"]["noise_threshold"] == 0.10
        and rules["analysis"] == protocol.parameters(None) | {"m_min": 30},
    )
    split = pd.read_csv(H / "split.csv", dtype=str)
    sizes = split.groupby(["organization", "half"]).size().unstack()
    full = {"BPIC15_1": 1199, "BPIC15_2": 832, "BPIC15_3": 1409, "BPIC15_4": 1053, "BPIC15_5": 1156}
    check(
        "split: reference half 2,823 and evaluation half 2,826 cases; floor(n/2) reference cases per municipality",
        int(sizes.reference.sum()) == 2823 and int(sizes.evaluation.sum()) == 2826
        and all(int(sizes.loc[o, "reference"]) == n // 2 and int(sizes.loc[o].sum()) == n for o, n in full.items())
        and not split.duplicated(["organization", "case_id"]).any(),
    )
    ok = True
    for o, g in split.groupby("organization"):
        ranked = sorted(g.case_id, key=lambda c: hashlib.sha256(f"20151|{o}|{c}".encode()).hexdigest())
        ok &= set(ranked[: len(ranked) // 2]) == set(g.case_id[g.half == "reference"])
    check("the stored split follows the fixed rule (cases sorted by SHA-256 of seed, municipality and case id)", ok)
    primary_tables = {o: pd.read_csv(R / f"bpi2015/code_0/local_{j:03d}.csv") for j, o in enumerate(ORGS, start=1)}
    labels30 = sorted(primary_tables[ORGS[0]].element)
    act = pd.read_csv(H / "activity_set.csv")
    check("the reference half chooses the same 30 activities as the main analysis",
          sorted(act.element) == labels30 and bool(act.in_primary_activity_set.all()))
    mc = json.loads((H / "model_check.json").read_text())
    summ = json.loads((H / "summary.json").read_text())
    check(
        "new model: 30 visible and 69 silent transitions, all input requirements met, empty trace D = 3, Q = 10, "
        "discovery reproduced; the stored PNML is the checked model",
        (mc["visible_transitions"], mc["silent_transitions"]) == (30, 69)
        and all(v is not False for v in mc["requirements"].values())
        and (mc["empty_trace"]["D"], mc["empty_trace"]["Q"]) == (3, 10) and mc["empty_trace"]["selected_equals_search"]
        and mc["discovery_reproduced"]
        and hashlib.sha256((H / "reference_model.pnml").read_bytes()).hexdigest() == mc["sha256"] == summ["model"]["sha256"],
    )
    check(
        "evaluation half: fitness valid in every municipality; at most 91 silent moves (below the 119 of the main runs)",
        all(e["fitness_valid"] for e in summ["evaluation"]) and max(e["max_silent_moves"] for e in summ["evaluation"]) == 91,
    )

    def tables(folder):
        return {o: pd.read_csv(folder / f"local_{j:03d}.csv") for j, o in enumerate(ORGS, start=1)}

    tb, tc = tables(H / "original_model_on_evaluation_half"), tables(H)
    A = protocol.federated_profile(primary_tables).set_index("element")
    B = protocol.federated_profile(tb).set_index("element")
    C = protocol.federated_profile(tc).set_index("element")
    sB = pd.read_csv(H / "original_model_on_evaluation_half/profile.csv").set_index("element")
    sC = pd.read_csv(H / "profile/profile.csv").set_index("element")
    eval_n = [600, 416, 705, 527, 578]
    check(
        "profiles B (original model) and C (new model) of the evaluation half equal a recomputation from their count tables",
        B.label.equals(sB.label) and C.label.equals(sC.label)
        and np.allclose(B.mu, sB.mu, rtol=0, atol=1e-12) and np.allclose(C.mu, sC.mu, rtol=0, atol=1e-12)
        and [int(tb[o].n_cases.iloc[0]) for o in ORGS] == eval_n == [int(tc[o].n_cases.iloc[0]) for o in ORGS],
    )
    findings = A.index[A.label.isin(protocol.FINDINGS)]
    org = A.index[A.label == protocol.ORG_SPECIFIC]
    check(
        "A -> B (half of the cases): no label changes among the 30 activities; every primary high-rate municipality "
        "stays high; pooled rates of the eight findings change by at most 0.02",
        A.label.equals(B.label)
        and all(set(members(A.loc[e, "H"])) <= set(members(B.loc[e, "H"])) for e in org)
        and float((A.mu[findings] - B.mu[findings]).abs().max()) < 0.02,
        f"largest change {float((A.mu[findings] - B.mu[findings]).abs().max()):.3f}",
    )
    kept_org = [e for e in org if C.loc[e, "label"] == protocol.ORG_SPECIFIC]
    sys_ = A.index[A.label == protocol.SYSTEMATIC]
    check(
        "B -> C (new model): 4 of 5 organization-specific labels kept, same high-rate municipalities for 030_2, "
        "DRZ_010 and 491; municipality 5 no longer high for BPT_005; 180 low; only 510_2 of the high pooled-rate labels kept",
        sorted(kept_org) == ["01_HOOFD_030_2", "01_HOOFD_491", "02_DRZ_010", "04_BPT_005"]
        and all(members(A.loc[e, "H"]) == members(C.loc[e, "H"]) for e in ["01_HOOFD_030_2", "02_DRZ_010", "01_HOOFD_491"])
        and "BPIC15_5" not in members(C.loc["04_BPT_005", "H"])
        and C.loc["01_HOOFD_180", "label"] == protocol.STABLE
        and [e for e in sys_ if C.loc[e, "label"] == protocol.SYSTEMATIC] == ["01_HOOFD_510_2"],
    )
    new = sorted(e for e in C.index[C.label.isin(protocol.FINDINGS)] if e not in findings)
    check(
        "three new findings with the new model: 08_AWB45_005 high pooled rate, 09_AH_I_010 and 11_AH_II_010 organization-specific",
        new == ["08_AWB45_005", "09_AH_I_010", "11_AH_II_010"]
        and C.loc["08_AWB45_005", "label"] == protocol.SYSTEMATIC
        and C.loc["09_AH_I_010", "label"] == C.loc["11_AH_II_010", "label"] == protocol.ORG_SPECIFIC,
    )
    short = {protocol.ORG_SPECIFIC: "org.-specific", protocol.SYSTEMATIC: "high", protocol.STABLE: "low"}
    paper = {
        "01_HOOFD_500": ("high", .125, "high", .106, "low", .020),
        "01_HOOFD_510_1": ("high", .146, "high", .150, "low", .049),
        "01_HOOFD_510_2": ("high", .144, "high", .136, "high", .151),
        "01_HOOFD_030_2": ("org.-specific", .046, "org.-specific", .052, "org.-specific", .041),
        "02_DRZ_010": ("org.-specific", .057, "org.-specific", .066, "org.-specific", .059),
        "04_BPT_005": ("org.-specific", .078, "org.-specific", .085, "org.-specific", .071),
        "01_HOOFD_491": ("org.-specific", .031, "org.-specific", .032, "org.-specific", .034),
        "01_HOOFD_180": ("org.-specific", .100, "org.-specific", .106, "low", .001),
        "08_AWB45_005": ("low", .019, "low", .019, "high", .121),
        "09_AH_I_010": ("low", .042, "low", .040, "org.-specific", .117),
        "11_AH_II_010": ("low", .028, "low", .027, "org.-specific", .140),
    }
    got = {e: tuple(x for P in (A, B, C) for x in (short.get(P.loc[e, "label"], P.loc[e, "label"]), round(float(P.loc[e, "mu"]), 3)))
           for e in paper}
    shown = sorted(set(A.index[A.label.isin(protocol.FINDINGS)]) | set(B.index[B.label.isin(protocol.FINDINGS)])
                   | set(C.index[C.label.isin(protocol.FINDINGS)]))
    check("A-B-C comparison (labels and pooled rates in A, B and C) covers every finding of A, B or C",
          got == paper and shown == sorted(paper))
    # New-reference columns of the robustness table: high-rate municipalities (C) of the
    # organization-specific labels.
    high_c = {
        "01_HOOFD_030_2": [2, 4], "02_DRZ_010": [3], "01_HOOFD_491": [1], "04_BPT_005": [2, 3],
        "09_AH_I_010": [1, 2, 4], "11_AH_II_010": [1, 2, 3, 4],
    }
    org_c = sorted(C.index[C.label == protocol.ORG_SPECIFIC])
    check(
        "robustness table, new reference: high-rate municipalities of the organization-specific labels",
        org_c == sorted(high_c)
        and all(members(C.loc[e, "H"]) == [f"BPIC15_{i}" for i in v] for e, v in high_c.items()),
        {e: members(C.loc[e, "H"]) for e in org_c},
    )
    dec = pd.read_csv(H / "original_model_on_evaluation_half/decomposition.csv").set_index("element")
    check("stored decomposition.csv agrees with the recomputed profiles",
          sorted(dec.index) == sorted(paper)
          and all(dec.loc[e, "B_label"] == B.loc[e, "label"] and dec.loc[e, "C_label"] == C.loc[e, "label"] for e in dec.index))


if __name__ == "__main__":
    bpi2012()
    tables, profiles = bpi2015()
    additional(tables, profiles)
    pairwise()
    heldout()
    print(f'\n{"All checks passed." if not FAILED else str(len(FAILED)) + " check(s) failed."}')
    sys.exit(1 if FAILED else 0)
