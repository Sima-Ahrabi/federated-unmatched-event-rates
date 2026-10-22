"""Reading event logs, event-order rules, virtual organizations and injected edits."""

import math

import pandas as pd
import pytest

from fedexp.data import (
    Case,
    read_source,
    partition,
    inject_design,
    InfeasibleInjection,
    _time_fields,
    order_rule,
)
from fedexp.diagnosis import FitOracle
from models import choice_model, swap_model, cases


def test_date_only_and_day_keys_use_the_recorded_offset(tmp_path):
    inst, date, only = _time_fields("2014-10-14T00:00:00.000+02:00", "c")
    assert only and date == pd.Timestamp("2014-10-14").date().toordinal()
    assert pd.Timestamp(inst, tz="UTC").date().isoformat() == "2014-10-13"  # UTC would move the day
    _, date2, only2 = _time_fields("2014-10-14T23:30:00+02:00", "c")
    assert date2 == date and not only2
    _, date3, only3 = _time_fields("2014-11-02T00:00:00+01:00", "c")
    assert only3 and date3 == pd.Timestamp("2014-11-02").date().toordinal()
    assert not _time_fields("2014-11-02T00:00:00.001+01:00", "c")[2]
    # day-code: X (00:00+02:00 on 14 Oct) comes after Y (13 Oct in its own offset)
    p = tmp_path / "log.csv"
    p.write_text(
        "case,activity,time\nc,X,2014-10-14T00:00:00+02:00\nc,Y,2014-10-13T23:00:00+00:00\n"
        "c,A,2014-10-14T08:00:00+02:00\n"
    )
    opt = {"case_id": "case", "activity": "activity", "timestamp": "time"}
    by_time, _ = read_source(p, {"organization": "o"}, {**opt, "order": "source"}, 0)
    by_day, audit = read_source(p, {"organization": "o"}, {**opt, "order": "day-code"}, 0)
    assert by_time[0].events == ("X", "Y", "A")
    assert by_day[0].events == ("Y", "A", "X")  # 13 Oct first; on 14 Oct by activity code
    assert audit["date_only_events"] == 1


def test_mixed_timestamp_precision_and_offsets_in_one_case(tmp_path):
    p = tmp_path / "log.csv"
    p.write_text(
        "case,activity,time\nc,A,2014-10-14T00:00:00.000+02:00\nc,B,2014-10-14T13:20:01+02:00\n"
        "c,C,2014-10-26T09:00:00+01:00\n"
    )
    cs, _ = read_source(
        p,
        {"organization": "o"},
        {"case_id": "case", "activity": "activity", "timestamp": "time", "order": "source"},
        0,
    )
    assert cs[0].events == ("A", "B", "C")


def test_event_orders_resolve_equal_timestamps_as_declared(tmp_path):
    p = tmp_path / "log.csv"
    p.write_text(
        "case,activity,time\nc1,D,2014-10-14T10:00:00.000+02:00\nc1,B,2014-10-14T00:00:00.000+02:00\n"
        "c1,C,2014-10-14T10:00:00.000+02:00\nc1,A,2014-10-14T10:00:00.000+02:00\n"
        "c1,E,2014-10-13T09:00:00.000+02:00\nc2,Z,2014-11-02T00:00:00.000+01:00\n"
        "c2,Y,2014-11-02T00:00:00.000+01:00\nc2,X,2014-11-02T00:00:00.000+01:00\n"
        "c2,W,2014-11-01T23:30:00.000+01:00\n"
    )
    expected = {
        "input": ["DBCAE", "ZYXW"],
        "source": ["EBDCA", "WZYX"],
        "code": ["EBACD", "WXYZ"],
        "day-code": ["EABCD", "WXYZ"],
    }
    for order, seqs in expected.items():
        cs, audit = read_source(
            p,
            {"organization": "X"},
            {"case_id": "case", "activity": "activity", "timestamp": "time", "order": order},
            0,
        )
        assert ["".join(c.events) for c in cs] == seqs, order
        if order != "input":
            assert audit["timestamp_ties"] == 4 and audit["source_decreasing_time_pairs"] == 3


def test_random_order_depends_only_on_the_seed_and_the_case_id(tmp_path):
    rows = "case,activity,time\n" + "".join(f"c1,{a},2014-10-14T00:00:00+02:00\n" for a in "ABCDEFGH")
    other = (
        "case,activity,time\n"
        + "".join(f"z{i},A,2014-10-14T00:00:00+02:00\n" for i in range(5))
        + "".join(f"c1,{a},2014-10-14T00:00:00+02:00\n" for a in "ABCDEFGH")
    )
    (tmp_path / "a.csv").write_text(rows)
    (tmp_path / "b.csv").write_text(other)
    opt = {
        "case_id": "case",
        "activity": "activity",
        "timestamp": "time",
        "order": "day-random",
        "order_seed": 501,
    }
    x, _ = read_source(tmp_path / "a.csv", {"organization": "X"}, opt, 0)
    y, _ = read_source(tmp_path / "b.csv", {"organization": "Y"}, opt, 4)
    y = [c for c in y if c.original_id == "c1"]
    assert x[0].events == y[0].events  # organization, file and position have no effect
    z, _ = read_source(tmp_path / "a.csv", {"organization": "X"}, {**opt, "order_seed": 502}, 0)
    assert z[0].events != x[0].events
    with pytest.raises(ValueError, match="order_seed"):
        order_rule({"order": "day-random"})
    with pytest.raises(ValueError, match="order must be"):
        order_rule({"order": "timestamp_random"})


def test_csv_keeps_repeated_events_and_file_order_for_equal_timestamps(tmp_path):
    p = tmp_path / "events.csv"
    p.write_text("id,activity,time\n001,B,2026-01-01\n001,A,2026-01-01\n001,A,2026-01-01\n", encoding="utf-8")
    cs, audit = read_source(
        p, {}, {"case_id": "id", "activity": "activity", "order": "source", "timestamp": "time"}, 0
    )
    assert cs[0].events == ("B", "A", "A") and cs[0].original_id == "001"
    assert audit["timestamp_ties"] == 2


def test_partition_is_disjoint_complete_reproducible_and_imbalanced():
    cs = cases(*(["ABC"] * 100))
    groups = partition(cs, 4, "imbalanced", 42)
    assert [len(v) for v in groups.values()] == [60, 14, 13, 13]
    assert len({c.uid for g in groups.values() for c in g}) == 100
    assert groups == partition(cs, 4, "imbalanced", 42)
    assert [len(v) for v in partition(cs[:13], 4, "balanced", 42).values()] == [4, 3, 3, 3]
    with pytest.raises(ValueError):
        partition(cs[:3], 4, "balanced", 42)


def _injection_groups(n=2000, share_s=0.4):
    cut = int(n * share_s)
    return {
        "O1": [
            Case(f"c{i:05d}", f"c{i:05d}", "O1", ("inc", "S", "end") if i < cut else ("inc", "B", "end"))
            for i in range(n)
        ]
    }


def test_injection_rate_is_a_share_of_exposed_cases_with_one_edit_per_case():
    net, im, fm = choice_model()
    oracle = FitOracle(net, im, fm, {})
    groups = _injection_groups()
    design = {
        "name": "x",
        "sampling": "bernoulli",
        "injections": [{"target": "S", "operator": "move_first_to_end", "rate": 0.25, "scope": "all"}],
    }
    _, manifest, summary = inject_design(groups, design, 101, oracle)
    s = summary.iloc[0]
    assert s.exposure == 800 and s.rate_base == "exposed"
    assert abs(s.modified_cases / s.exposure - 0.25) <= 3 * math.sqrt(0.25 * 0.75 / 800)
    assert manifest.case_uid.is_unique and manifest.modified.sum() == s.modified_cases
    assert manifest.equals(inject_design(groups, design, 101, oracle)[1])  # same seed, same cases
    assert not manifest.equals(inject_design(groups, design, 102, oracle)[1])
    # rate over all cases: 0.25 of ALL cases = 0.625 of the exposed cases
    other = inject_design(groups, {**design, "rate_base": "all_cases"}, 101, oracle)[2].iloc[0]
    assert abs(other.modified_cases / 800 - 0.625) <= 3 * math.sqrt(0.625 * 0.375 / 800)


def test_infeasible_injection_raises_instead_of_capping():
    net, im, fm = choice_model()
    oracle = FitOracle(net, im, fm, {})
    design = {
        "name": "x",
        "sampling": "bernoulli",
        "injections": [
            {"target": "inc", "operator": "move_first_to_end", "rate": 0.9, "scope": "all"},
            {"target": "S", "operator": "move_first_to_end", "rate": 0.5, "scope": "all"},
        ],
    }
    with pytest.raises(InfeasibleInjection):
        inject_design(_injection_groups(), design, 101, oracle)


def test_exact_injection_counts_and_scopes():
    net, im, fm = swap_model()
    groups = {"A": cases(*([("inc", "S")] * 100), org="A"), "B": cases(*([("inc", "S")] * 50), org="B")}
    design = {
        "name": "d",
        "injections": [
            {"target": "S", "operator": "delete_first", "rate": 0.30, "scope": {"last": 1}},
            {"target": "inc", "operator": "move_first_to_end", "rate": 0.10, "scope": "all"},
        ],
    }
    oracle = FitOracle(net, im, fm, {})
    _, manifest, summary = inject_design(groups, design, 7, oracle)
    s = summary.set_index(["injection", "organization"])
    assert s.loc[(0, "A"), "modified_cases"] == 0 and s.loc[(0, "B"), "modified_cases"] == 15
    assert s.loc[(1, "A"), "modified_cases"] == 10 and s.loc[(1, "B"), "modified_cases"] == 5
    assert manifest.case_uid.is_unique and manifest.modified.sum() == 30
    assert manifest.equals(inject_design(groups, design, 7, oracle)[1])
    with pytest.raises(ValueError):
        inject_design(
            groups,
            {
                "name": "x",
                "injections": [{"target": "B", "operator": "delete_first", "rate": 0.1, "scope": "all"}],
            },
            7,
            oracle,
        )
