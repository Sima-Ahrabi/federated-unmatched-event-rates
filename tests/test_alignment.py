"""Alignments, selection policy and case-level indicators (synthetic models)."""

import json
import sys

import numpy as np
import pytest
from pm4py.objects.petri_net.obj import PetriNet
from pm4py.objects.petri_net.utils.petri_utils import add_arc_from_to

from fedexp import protocol, stack
from fedexp.data import Case, read_source
from fedexp.diagnosis import (
    signatures,
    compute_alignments,
    net_fingerprint,
    replay_one,
    validate_model,
    model_fingerprint,
    _VARIANT_CACHE,
)
from fedexp.stack import selection_canary, require_stack
from models import sequence, choice_model, swap_model, cases


def test_counts_of_one_organization_and_silent_replay():
    net, im, fm = sequence(("A", None, "B", "C"))
    cs = cases("ABC", "AC", "ABBBC", "")
    t, results, _ = signatures(cs, net, im, fm, {})
    b = t.set_index("element").loc["B"]
    assert b.omission_count == 2  # missing B in two cases, including the empty case
    assert b.violation_count == 1  # two extra Bs still count as one case
    assert b.log_move_cases == 1 and b.unmatched_count == 2 and b.executed_cases == 2
    assert len(results) == 4


def test_rho_can_exceed_one():
    net, im, fm = sequence()
    t, _, _ = signatures(cases("ABBBBC"), net, im, fm, {})
    b = t.set_index("element").loc["B"]
    assert b.unmatched_count == 3 and b.log_move_cases == 1


def test_lambda_and_rho_do_not_depend_on_the_seed_for_a_repeated_activity():
    """<A,A,B,C> on A->B->C: lambda(A) = 1 and rho(A) = 1 for selection seeds 0-7."""
    net, im, fm = sequence()
    for salt in range(8):
        t, *_ = signatures(
            [Case("c", "c", "o", ("A", "A", "B", "C"))],
            net,
            im,
            fm,
            {"tie_salt": salt, "lp_solver": "cvxopt"},
        )
        a = t.set_index("element").loc["A"]
        assert a.log_move_cases == 1 and a.unmatched_count == 1 and a.executed_cases == 1


def test_optional_activity_skipped_by_a_silent_transition_is_no_model_move():
    net, im, fm = sequence()
    b = next(t for t in net.transitions if t.label == "B")
    skip = PetriNet.Transition("skip", None)
    net.transitions.add(skip)
    add_arc_from_to(next(iter(b.in_arcs)).source, skip, net)
    add_arc_from_to(skip, next(iter(b.out_arcs)).target, net)
    t, _, _ = signatures(cases("AC"), net, im, fm, {})
    assert t.omission_count.sum() == 0


def test_event_outside_the_alphabet_is_not_read_as_a_model_activity():
    net, im, fm = sequence(("A", "t_X_0", "C"))
    t, _, _ = signatures(cases(["A", "X", "t_X_0", "C"]), net, im, fm, {})
    assert t.violation_count.sum() == 0 and t.unmatched_count.sum() == 0


def test_enabled_log_move_is_unmatched_but_not_a_violation():
    net, im, fm = sequence(("B",))
    case = cases("BB")[0]
    result = {"alignment": [(("log0", ">>"), ("B", ">>")), (("log1", "t0"), ("B", "B"))]}
    om, vi, un = replay_one(result, case, net, im, fm)
    assert not om and not vi and un["B"] == 1


def test_missing_alignment_and_incomplete_final_marking_stop_the_run():
    net, im, fm = sequence()
    with pytest.raises(RuntimeError):
        signatures(cases("ABC"), net, im, fm, {}, reuse=[None])
    with pytest.raises(RuntimeError):
        signatures(cases("ABC"), net, im, fm, {}, reuse=[{}])
    with pytest.raises(ValueError):
        replay_one({"alignment": []}, cases("")[0], net, im, fm)


def test_duplicate_visible_labels_are_rejected():
    with pytest.raises(ValueError):
        validate_model(*sequence(("A", "A")))


def test_canonical_selection_does_not_depend_on_the_other_traces():
    net, im, fm = swap_model()
    target = ("S", "inc")
    logs = [cases(target), cases(("inc", "S"), target, ("inc", "B")), cases(*([("inc", "B")] * 5 + [target]))]
    picked = set()
    for log in logs:
        res = compute_alignments(log, net, im, fm, {"policy": "canonical", "tie_salt": 0})
        r = [x for c, x in zip(log, res) if c.events == target][0]
        picked.add(json.dumps(r["alignment"]))
    assert len(picked) == 1


def test_selection_seeds_change_ties_but_never_the_optimal_cost():
    net, im, fm = swap_model()
    log = cases(("S", "inc"))
    costs, alignments = set(), set()
    for s in range(8):
        r = compute_alignments(log, net, im, fm, {"tie_salt": s})[0]
        costs.add(r["cost"])
        alignments.add(json.dumps(r["alignment"]))
    assert len(costs) == 1 and len(alignments) >= 2


def test_local_counts_add_up_to_a_fresh_pooled_alignment():
    net, im, fm = swap_model()
    a = cases(("S", "inc"), ("inc", "S"), ("S", "inc"), org="a")
    b = cases(("S", "inc"), ("inc", "B"), org="b")
    ta, *_ = signatures(a, net, im, fm, {})
    tb, *_ = signatures(b, net, im, fm, {})
    pooled, *_ = signatures(b[::-1] + a, net, im, fm, {"variant_cache": False})
    rows = protocol.identity_check({"a": ta, "b": tb}, pooled)
    assert max(r["max_abs_delta"] for r in rows) == 0


def test_projection_does_not_change_the_indicators():
    """Events outside the model alphabet never change the indicators (projection proposition)."""
    net, im, fm = swap_model()
    plain = cases(("S", "inc"), ("inc", "S", "S"), ("inc",), ("B",))
    noisy = cases(("x", "S", "y", "inc", "z"), ("inc", "x", "S", "S"), ("y", "inc", "y"), ("B", "x"))
    t1, _, m1 = signatures(plain, net, im, fm, {})
    t2, _, m2 = signatures(noisy, net, im, fm, {})
    cols = ["omission_count", "violation_count", "unmatched_count", "log_move_cases", "executed_cases"]
    assert t1[cols].equals(t2[cols])
    assert m2["mean_trace_fitness"] == pytest.approx(m1["mean_trace_fitness"])
    assert m2["out_of_model_events"] == 7 and m1["out_of_model_events"] == 0


def test_variant_cache_is_keyed_by_the_lp_solver():
    net, im, fm = choice_model()
    cs = [Case("x", "x", "o", ("S", "inc", "end"))]
    fp = net_fingerprint(net, im, fm)
    for solver in ("cvxopt", "scipy"):
        compute_alignments(cs, net, im, fm, {"variant_cache": True, "lp_solver": solver, "tie_salt": 3})
    keys = {k for k in _VARIANT_CACHE if k[0] == fp and k[1] == 3}
    assert {k[3] for k in keys} == {"cvxopt", "scipy"}


def test_model_fingerprint_follows_changes_of_the_model():
    net, im, fm = sequence()
    before = net_fingerprint(net, im, fm)
    next(t for t in net.transitions if t.label == "B").label = None
    assert net_fingerprint(net, im, fm) != before
    net2, im2, fm2 = swap_model()
    net2.arcs.remove(next(iter(net2.arcs)))
    assert model_fingerprint(*swap_model()) != model_fingerprint(net2, im2, fm2)
    assert model_fingerprint(*swap_model()) == model_fingerprint(*swap_model())


def test_selection_canary_is_deterministic():
    net, im, fm = choice_model()
    first = selection_canary(net, im, fm, {"tie_salt": 0})
    stack._CANARY.clear()
    assert selection_canary(net, im, fm, {"tie_salt": 0}) == first


def test_order_statistics_reach_the_local_summary(tmp_path):
    p = tmp_path / "log.csv"
    p.write_text(
        "case,activity,time\nc,inc,2014-10-14T00:00:00+02:00\nc,x,2014-10-14T00:00:00+02:00\n"
        "c,S,2014-10-14T00:00:00+02:00\nc,end,2014-10-15T10:00:00+02:00\n"
    )
    cs, _ = read_source(
        p,
        {"organization": "o"},
        {"case_id": "case", "activity": "activity", "timestamp": "time", "order": "code"},
        0,
    )
    net, im, fm = choice_model()
    _, _, meta = signatures(cs, net, im, fm, {})
    assert meta["tie_statistics"]["raw"] == {
        "cases": 1,
        "events": 4,
        "pairs": 3,
        "tied_pairs": 2,
        "cases_with_tie": 1,
        "date_only_events": 3,
    }
    assert meta["tie_statistics"]["projected"]["events"] == 3  # x is out of the model
    assert meta["tie_statistics"]["projected"]["tied_pairs"] == 1
    assert meta["projected_events"] == 3
    # code order puts S before inc: 2 visible deviations; |sigma| + D(<>) = 3 + 3
    assert meta["sum_deviations"] == 2 and meta["sum_bwc"] == 6


def test_alignment_stops_when_cvxopt_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "cvxopt", None)  # 'import cvxopt' now fails
    net, im, fm = sequence()
    with pytest.raises(RuntimeError, match="no silent switch"):
        compute_alignments([Case("x", "x", "o", ("A", "C"))], net, im, fm, {"lp_solver": "cvxopt"})


def test_environment_check_stops_on_another_version(monkeypatch):
    monkeypatch.setitem(stack.REQUIRED_VERSIONS, "cvxopt", "9.9.9")
    with pytest.raises(RuntimeError, match="Software environment differs"):
        require_stack({})


def test_only_the_canonical_policy_is_accepted():
    net, im, fm = sequence()
    with pytest.raises(ValueError):
        compute_alignments(cases("ABC"), net, im, fm, {"policy": "pm4py_default"})
    with pytest.raises(ValueError):
        compute_alignments(cases("ABC"), net, im, fm, {"tie_salt": -1})
