"""Controlled BPI 2012 experiments: partitions, designs, certification and summaries (synthetic data)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fedexp import protocol
from fedexp.data import Case, inject_design
from fedexp.benchmark import (
    TYPES,
    CONTROLLED_SEEDS,
    H_rates,
    virtual_partition,
    stream,
    truth_tables,
    label_from_counts,
    predicted_probability,
    prepare_case_matrix,
    partition_case_tables,
    select_designs,
    summarize_partitions,
    lambda_case_attribution,
    relabel_profile,
    grid_conditions,
    summarize_threshold_grid,
)
from fedexp.certification import attribution_isolated, attribution_categories
from fedexp.stack import file_sha256

ROOT = Path(__file__).resolve().parents[1]


def cases(n=8022):
    return [Case(str(i), str(i), "pooled", ("A", "B", "C")) for i in range(n)]


@pytest.mark.parametrize(
    "ftype,expected",
    [
        ("B2", [4011, 4011]),
        ("B4", [2006, 2006, 2005, 2005]),
        ("B8", [1003] * 6 + [1002] * 2),
        ("U2", [4813, 3209]),
        ("U4", [4813, 1070, 1070, 1069]),
        ("U8", [4813] + [459] * 3 + [458] * 4),
    ],
)
def test_partition_sizes_and_seeds(ftype, expected):
    original = cases()
    a = virtual_partition(original, ftype, 101)
    b = virtual_partition(original, ftype, 101)
    assert [len(x) for x in a.values()] == expected
    assert {o: [c.uid for c in cs] for o, cs in a.items()} == {o: [c.uid for c in cs] for o, cs in b.items()}
    assert {o: tuple(c.uid for c in cs) for o, cs in a.items()} != {
        o: tuple(c.uid for c in cs) for o, cs in virtual_partition(original, ftype, 102).items()
    }


def test_random_streams_are_separate():
    a = np.random.default_rng(stream(101, "B2", "R", "injection")).integers(0, 1000, 10)
    b = np.random.default_rng(stream(101, "B2", "D", "injection")).integers(0, 1000, 10)
    assert list(a) != list(b)


@pytest.mark.parametrize("ftype", TYPES)
def test_design_H_rates_from_020_to_040(ftype):
    k = int(ftype[1:])
    assert H_rates(ftype, 101) == H_rates(ftype, 101)
    for seed in CONTROLLED_SEEDS:
        assert np.allclose(sorted(H_rates(ftype, seed).values()), np.linspace(0.2, 0.4, k))


def test_design_H_injection_uses_the_organization_rates():
    c = cases(1000)
    groups = virtual_partition(c, "B4", 101)
    rates = H_rates("B4", 101)
    sc = {
        "name": "H",
        "sampling": "bernoulli",
        "injections": [
            {
                "target": "A",
                "operator": "move_first_to_end",
                "rate": 0.20,
                "scope": "all",
                "rate_by_organization": rates,
            }
        ],
    }
    _, ma, sa = inject_design(groups, sc, 101, stream_seed=stream(101, "B4", "H", "injection"))
    _, mb, sb = inject_design(groups, sc, 101, stream_seed=stream(101, "B4", "H", "injection"))
    assert ma.equals(mb) and sa.equals(sb)
    assert all(abs(row.requested_rate - rates[row.organization]) < 1e-12 for row in sa.itertuples())


def test_target_selection_rejects_a_pair_that_fails_one_selection_seed():
    row = {
        "target": "A",
        "operator": "move_first_to_end",
        "certified": True,
        "edited": 300,
        "visible_share": 0.99,
        "eligible_share": 0.9,
    }
    row.update({f"attribution_salt_{s}": 1.0 for s in range(5)})
    data = pd.concat(
        [pd.DataFrame([row]).assign(target=t) for t in ("A", "B", "C", "D", "A_SUBMITTED", "O_SELECTED")],
        ignore_index=True,
    )
    targets = select_designs(data)
    assert targets["H"]["H"] == targets["R"]["R-sys"] and targets["D"]["D-org"] == targets["R"]["R-org"]
    data.loc[data.target == "B", "attribution_salt_4"] = 0.98
    assert "B" not in select_designs(data)["R"].values()


def test_isolated_attribution_requires_no_other_activity_with_a_move():
    data = pd.DataFrame(
        [
            {"omission": "A", "violation": "", "unmatched": "A:1"},
            {"omission": "", "violation": "B", "unmatched": "A:1|B:1"},
            {"omission": "", "violation": "", "unmatched": "A:1"},
        ]
    )
    assert attribution_isolated(data, "A", "violation") == [True, False, True]
    assert attribution_isolated(data, "A", "omission") == [True, False, False]
    data = pd.DataFrame(
        [
            {"omission": "A", "unmatched": "A:1", "violation": ""},
            {"omission": "C", "unmatched": "A:1|C:1", "violation": "C"},
            {"omission": "C", "unmatched": "C:1", "violation": ""},
        ]
    )
    assert attribution_categories(data, "A", "violation") == ["attributable", "mixed", "displaced"]


def test_realized_reference_with_perfect_attribution():
    groups = {
        "O01": [Case(str(i), str(i), "O01", ("A", "B")) for i in range(200)],
        "O02": [Case(str(i), str(i), "O02", ("A", "B")) for i in range(200, 400)],
    }
    sc = {
        "name": "D",
        "sampling": "exact",
        "injections": [{"target": "A", "operator": "move_first_to_end", "rate": 0.30, "scope": {"last": 1}}],
    }
    _, manifest, _ = inject_design(groups, sc, 101)
    truth = protocol.federated_profile(truth_tables(groups, manifest, ["A", "B"])).set_index("element")
    assert truth.loc["A", "label"] == protocol.ORG_SPECIFIC and truth.loc["A", "H"] == "O02"


def test_single_activity_label_equals_the_full_profile():
    tables = {}
    for org, (a, b) in zip(["O01", "O02", "O03"], [(150, 8), (40, 7), (25, 9)]):
        tables[org] = pd.DataFrame(
            [
                {
                    "element": e,
                    "n_cases": 1000,
                    "executed_cases": 1000,
                    "log_move_cases": n,
                    "violation_count": 0,
                    "unmatched_count": n,
                    "required_cases": 1000,
                    "omission_count": 0,
                }
                for e, n in [("A", a), ("B", b)]
            ]
        )
    profile = protocol.federated_profile(tables)
    J = int(profile.J.iloc[0])
    a = profile[profile.element == "A"].iloc[0]
    assert J == 2 and a.label == label_from_counts([150, 40, 25], [1000] * 3, J)
    assert (
        0
        <= predicted_probability(
            [100] * 3, [0.3, 0.0, 0.0], 2, protocol.ORG_SPECIFIC, draws=10, mc_draws=50, seed=11
        )
        <= 1
    )


def test_random_partitions_regroup_stored_case_results():
    details = pd.DataFrame(
        [
            {
                "case_uid": str(i),
                "executed": "A|B",
                "required": "A|B",
                "omission": "B" if i % 2 else "",
                "violation": "A" if i % 3 == 0 else "",
                "unmatched": "A:2" if i % 3 == 0 else "",
            }
            for i in range(100)
        ]
    )
    parsed = prepare_case_matrix(details, ["A", "B"])
    tables = partition_case_tables(details, ["A", "B"], "B2", 10001, parsed=parsed)
    assert sum(int(t.set_index("element").loc["A", "log_move_cases"]) for t in tables.values()) == 34
    assert sum(int(t.set_index("element").loc["A", "unmatched_count"]) for t in tables.values()) == 68
    assert sum(int(t.set_index("element").loc["B", "omission_count"]) for t in tables.values()) == 50


def test_partition_summary_needs_all_1000_partitions():
    summary = summarize_partitions(
        [{"federation_type": "B2", "false_alarm": i < 35, "any_unequal": False} for i in range(1000)], 1000
    )
    assert int(summary.familywise_false_alarm_count.iloc[0]) == 35
    with pytest.raises(ValueError):
        summarize_partitions([{"federation_type": "B2", "false_alarm": False, "any_unequal": False}], 1000)


def test_attribution_is_computed_per_target_and_per_organization():
    manifest = pd.DataFrame(
        [
            {"case_uid": str(i), "target": "A" if i < 10 else "B", "modified": True, "organization": "O01"}
            for i in range(20)
        ]
    )
    details = pd.DataFrame(
        [
            {
                "case_uid": str(i),
                "organization": "O01",
                "unmatched": "A:1" if i < 10 else "C:1",
                "omission": "",
                "violation": "",
            }
            for i in range(20)
        ]
    )
    rows, summary = lambda_case_attribution(manifest, details)
    assert rows.groupby("target").lambda_attributed.mean().to_dict() == {"A": 1.0, "B": 0.0}
    assert summary["modified_cases"] == 20
    swapped = details.assign(organization="O02")
    with pytest.raises(ValueError, match="identical"):
        lambda_case_attribution(manifest, swapped)


def test_relabelling_stored_statistics_equals_a_new_profile():
    tables = {}
    for org, aa in [("O01", (85, 4)), ("O02", (14, 5)), ("O03", (2, 3))]:
        tables[org] = pd.DataFrame(
            [
                {
                    "element": e,
                    "n_cases": 1000,
                    "executed_cases": 500,
                    "log_move_cases": v,
                    "required_cases": 500,
                    "omission_count": 0,
                    "violation_count": v,
                    "unmatched_count": v,
                }
                for e, v in zip(("A", "B"), aa)
            ]
        )
    baseline = protocol.federated_profile(tables)
    assert len(list(grid_conditions())) == 28
    for setting in grid_conditions():
        direct = protocol.federated_profile(
            tables,
            {**protocol.DEFAULTS, "low": setting["low"], "high": setting["high"], "alpha": setting["alpha"]},
        )
        indirect = relabel_profile(baseline, setting["low"], setting["high"], setting["alpha"])
        assert indirect[["label", "descriptor"]].equals(direct[["label", "descriptor"]])


def _grid_row(seed=101, agree=True):
    return {
        "federation_type": "B2",
        "seed": seed,
        "design": "R",
        "role": "R-org",
        "element": "A",
        "kind": "threshold_grid",
        "low": 0.05,
        "high": 0.10,
        "alpha": 0.05,
        "observed_agrees_with_realized_reference": agree,
        "primary_label_unchanged": True,
    }


def test_threshold_grid_summary_needs_every_seed_once():
    r = summarize_threshold_grid(
        pd.DataFrame([_grid_row(101, True), _grid_row(102, False)]), expected_seeds=(101, 102)
    ).iloc[0]
    assert r["seeds"] == 2 and r["realized_reference_agreement_share"] == 0.5
    for rows in ([_grid_row(101)], [_grid_row(101), _grid_row(101)]):
        with pytest.raises(ValueError, match="Incomplete or duplicate"):
            summarize_threshold_grid(pd.DataFrame(rows), expected_seeds=(101, 102))


def test_threshold_grid_command(tmp_path, monkeypatch):
    import run_bpi2012 as runner

    monkeypatch.setattr(runner, "OUT", tmp_path)
    monkeypatch.setattr(runner, "TYPES", ("B2",))
    monkeypatch.setattr(runner, "CONTROLLED_SEEDS", (101, 102))
    monkeypatch.setattr(runner, "DESIGNS", ("R",))
    monkeypatch.setattr(
        runner,
        "grid_conditions",
        lambda: iter([{"kind": "threshold_grid", "low": 0.05, "high": 0.10, "alpha": 0.05}]),
    )
    for seed in (101, 102):
        dest = tmp_path / "controlled" / "B2" / str(seed)
        (dest / "R").mkdir(parents=True)
        (dest / "status.json").write_text(json.dumps({"status": "completed"}))
        pd.DataFrame(
            [{"design": "R", "role": "R-org", "target": "A", "expected_label": protocol.ORG_SPECIFIC}]
        ).to_csv(dest / "recovery.csv", index=False)
        truth = {
            "element": "A",
            "k_applicable": 2,
            "mu": 0.15,
            "p_value": 1e-6,
            "J": 1,
            "max_rate": 0.30,
            "min_rate": 0.0,
            "sigma": 0.15,
            "label": protocol.ORG_SPECIFIC,
        }
        observed = dict(truth)
        if seed == 102:
            observed.update(
                {
                    "mu": 0.01,
                    "p_value": 1.0,
                    "max_rate": 0.02,
                    "min_rate": 0.0,
                    "sigma": 0.01,
                    "label": protocol.STABLE,
                }
            )
        pd.DataFrame([truth]).to_csv(dest / "R" / "realized_reference_profile.csv", index=False)
        pd.DataFrame([observed]).to_csv(dest / "R" / "profile.csv", index=False)
    runner.run_threshold_grid()
    details = pd.read_csv(tmp_path / "threshold_grid" / "observed_vs_realized.csv.gz")
    summary = pd.read_csv(tmp_path / "threshold_grid" / "agreement_summary.csv")
    assert details.observed_agrees_with_realized_reference.tolist() == [True, False]
    assert summary.realized_reference_agreement_share.iloc[0] == 0.5
    assert json.loads((tmp_path / "threshold_grid" / "status.json").read_text())["grid_points"] == 1


def test_expected_labels_of_the_designs():
    from run_bpi2012 import expected_roles

    assert expected_roles("E_common", {}) == {"E-A": protocol.SYSTEMATIC, "E-O": protocol.STABLE}
    assert expected_roles("R", {})["R-mod"] == protocol.MODERATE


def test_fixed_inputs_match_their_hashes_and_each_other():
    required = json.loads((ROOT / "data/required_inputs.json").read_text())
    for name, sha in required.items():
        if not name.startswith("data/raw/"):
            assert file_sha256(ROOT / name) == sha, name
    split = pd.read_csv(ROOT / "data/bpi2012/split_manifest.csv", dtype=str)
    assert (split.role == "training").sum() == 3926 and (split.role == "evaluation").sum() == 9161
    # the reference cases are the first 30 % of the sorted case identifiers in a random order (seed 2026)
    uids = sorted(split.case_uid)
    order = np.random.default_rng(2026).permutation(len(uids))
    assert {uids[int(i)] for i in order[: int(len(uids) * 0.30)]} == set(
        split.loc[split.role == "training", "case_uid"]
    )
    sample = (ROOT / "data/bpi2012/certification_sample_ids.txt").read_text().splitlines()
    assert len(set(sample)) == 1000 and set(sample) <= set(split.loc[split.role == "training", "case_uid"])
    clean = set((ROOT / "data/bpi2012/clean_base_ids.txt").read_text().split())
    assert len(clean) == 8022 and clean <= set(split.loc[split.role == "evaluation", "original_case_id"])
    targets = json.loads((ROOT / "data/bpi2012/targets.json").read_text())
    assert targets["certification_sha256"] == file_sha256(ROOT / "results/bpi2012/certification.csv")
    assert select_designs(pd.read_csv(ROOT / "results/bpi2012/certification.csv")) == targets["targets"]


def test_bpi2012_log_matches_the_split_when_available():
    from fedexp.data import read_source

    log = ROOT / "data/raw/bpi2012/BPI_Challenge_2012.xes.gz"
    if not log.exists():
        pytest.skip("BPI 2012 log not downloaded (see data/README.md)")
    cs, _ = read_source(
        log,
        {},
        {
            "activity": "concept:name",
            "order": "source",
            "keep_lifecycle": "COMPLETE",
            "include_regex": r"(A|O)_.*",
        },
        0,
    )
    split = pd.read_csv(ROOT / "data/bpi2012/split_manifest.csv", dtype=str)
    assert len(cs) == 13087 and {c.uid for c in cs} == set(split.case_uid)
