"""Checks of the reference models, of the activity names and of the rate ranges (small inputs)."""

import csv
import gzip
import json
import sys

import pandas as pd
import pytest
import yaml
from pm4py.objects.petri_net.exporter import exporter as pnml_out
from pm4py.objects.petri_net.obj import PetriNet, Marking
from pm4py.objects.petri_net.utils.petri_utils import add_arc_from_to

import activity_names_bpi2015 as names
import bpi2015_rate_ranges as ranges
import reference_models as rm
from models import ROOT, choice_model, sequence


def export(net, im, fm, path):
    pnml_out.apply(net, im, str(path), final_marking=fm)
    return path


def test_empty_trace_of_the_toy_model():
    r = rm.check_model(ROOT / "data" / "toy" / "sequence.pnml")
    assert all(v is not False for v in r["requirements"].values())
    e = r["empty_trace"]
    assert (e["D"], e["Q"], e["fewest_visible_transitions_of_a_complete_run"]) == (4, 0, 4)
    assert e["selected_equals_search"] and r["pm4py_import_agrees"]


@pytest.mark.parametrize(
    "model, d, q",
    [(sequence(("A", None, "B")), 2, 1), (choice_model(), 3, 0), (sequence(("A", None, None)), 1, 2)],
)
def test_empty_trace_search_equals_the_selected_alignment(tmp_path, model, d, q):
    r = rm.check_model(export(*model, tmp_path / "m.pnml"))
    e = r["empty_trace"]
    assert (e["optimal_cost"], e["D"], e["Q"]) == (10000 * d + q, d, q)
    assert e["selected_alignment"] == {"cost": 10000 * d + q, "D": d, "Q": q}
    assert e["selected_equals_search"] and r["pm4py_import_agrees"]


def skip_or_visit(n_silent):
    """p0 -A-> p1, or p0 -> p1 through n_silent silent transitions."""
    net = PetriNet("skip")
    p = [PetriNet.Place(f"p{i}") for i in range(n_silent + 1)]
    net.places.update(p)
    a = PetriNet.Transition("a", "A")
    net.transitions.add(a)
    add_arc_from_to(p[0], a, net)
    add_arc_from_to(a, p[-1], net)
    for i in range(n_silent):
        t = PetriNet.Transition(f"s{i}", None)
        net.transitions.add(t)
        add_arc_from_to(p[i], t, net)
        add_arc_from_to(t, p[i + 1], net)
    return net, Marking({p[0]: 1}), Marking({p[-1]: 1})


def test_cost_search_and_fewest_visible_transitions_can_differ(tmp_path, monkeypatch):
    # With K = 2, one visible transition (cost 2) is cheaper than three silent ones (cost 3),
    # although a complete run without visible transitions exists.
    monkeypatch.setattr(rm, "K", 2)
    places, transitions, arcs, im, fm = rm.read_pnml(export(*skip_or_visit(3), tmp_path / "m.pnml"))
    assert rm.cheapest_complete_run(transitions, arcs, im, fm)[:2] == (1, 0)
    assert rm.cheapest_complete_run(transitions, arcs, im, fm, lexicographic=True)[:2] == (0, 3)


def test_requirements_detect_a_repeated_activity(tmp_path):
    net, im, fm = choice_model()
    b = next(t for t in net.transitions if t.label == "B")
    b.label = "S"  # two visible transitions with the label S
    r = rm.check_model(export(net, im, fm, tmp_path / "m.pnml"), with_pm4py=False)
    assert r["requirements"]["one_visible_transition_per_activity"] is False
    assert r["requirements"]["unique_transition_names"] is True


def xes(traces):
    """traces: {case id: [(code, English name), ...]}"""
    out = ['<?xml version="1.0" encoding="UTF-8"?>', '<log xmlns="http://www.xes-standard.org/">']
    for cid, events in traces.items():
        out.append(f'<trace><string key="concept:name" value="{cid}"/>')
        for code, en in events:
            out.append(
                f'<event><string key="concept:name" value="{code}"/>'
                f'<string key="activityNameEN" value="{en}"/><string key="activityNameNL" value="nl {en}"/></event>'
            )
        out.append("</trace>")
    out.append("</log>")
    return "\n".join(out)


def name_run(tmp_path, unmatched_y=1):
    traces = {
        "c1": [("X", "x one"), ("Y", "y")],
        "c2": [("X", "x two")],
        "c3": [("X", "x one"), ("X", "x two"), ("Z", "outside the alphabet")],
    }
    (tmp_path / "log.xes").write_text(xes(traces), encoding="utf-8")
    cfg = {"sources": [{"path": "log.xes", "organization": "O1"}], "input": {"activity": "concept:name"}}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    details = [
        {"case_uid": json.dumps([0, "O1", "c1"], separators=(",", ":")), "unmatched": "X:1", "executed": "X|Y"},
        {"case_uid": json.dumps([0, "O1", "c2"], separators=(",", ":")), "unmatched": "", "executed": "X"},
        {"case_uid": json.dumps([0, "O1", "c3"], separators=(",", ":")), "unmatched": "X:2", "executed": "X"},
    ]
    with gzip.open(run / "case_details_001.csv.gz", "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["case_uid", "unmatched", "executed"])
        w.writeheader()
        w.writerows(details)
    pd.DataFrame(
        [
            {"element": "X", "executed_cases": 3, "log_move_cases": 2},
            {"element": "Y", "executed_cases": 1, "log_move_cases": unmatched_y},
        ]
    ).to_csv(run / "local_001.csv", index=False)
    return run


def test_activity_names_by_case(tmp_path, monkeypatch):
    run = name_run(tmp_path, unmatched_y=0)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", str(run), "--config", str(tmp_path / "cfg.yaml"), "--out", str(out)])
    names.main()
    got = pd.read_csv(out / "cases_by_name.csv")
    assert got.values.tolist() == [
        ["X", "O1", "both names", 1, 1],
        ["X", "O1", "x one", 1, 1],
        ["X", "O1", "x two", 1, 0],
        ["Y", "O1", "y", 1, 0],
    ]
    n = pd.read_csv(out / "names.csv")
    assert n.values.tolist() == [["X", "x one", "nl x one", 2], ["X", "x two", "nl x two", 2], ["Y", "y", "nl y", 1]]


def test_activity_names_stop_when_the_shared_counts_differ(tmp_path, monkeypatch):
    run = name_run(tmp_path, unmatched_y=1)  # the case details have no unmatched Y
    monkeypatch.setattr(
        sys, "argv", ["x", str(run), "--config", str(tmp_path / "cfg.yaml"), "--out", str(tmp_path / "out")]
    )
    with pytest.raises(SystemExit, match="differ from the shared counts"):
        names.main()


def test_rate_ranges_of_timestamp_and_date_only_conditions():
    conditions = ranges.TIMESTAMP + ranges.DATE_ONLY
    profs = {
        c: pd.DataFrame({"label": ["systematic"], "mu": [0.10 + 0.01 * i]}, index=pd.Index(["e"], name="element"))
        for i, c in enumerate(conditions)
    }
    r = ranges.rate_ranges(profs).loc["e"]
    assert (r.label_code_0, r.mu_code_0) == ("systematic", 0.10)
    assert (r.mu_timestamp_min, r.mu_timestamp_max) == pytest.approx((0.10, 0.19))
    assert (r.mu_date_only_min, r.mu_date_only_max) == pytest.approx((0.20, 0.22))
    assert r["mu day-random-502/0"] == pytest.approx(0.22)
