"""Boundary cases of the deviation-count fitness (paper, fitness paragraph).

D and Q are counted from the moves of the selected alignment; fitness is 1 for a
zero denominator; it is withheld when Q >= K, at trace, local and federation level.
"""

import pytest
from pm4py.objects.petri_net.obj import PetriNet, Marking
from pm4py.objects.petri_net.utils.petri_utils import add_arc_from_to

from fedexp import diagnosis
from fedexp.diagnosis import K, compute_alignments, fitness_fields, move_counts, signatures, FitOracle
from fedexp.workflow import federation_fitness
from models import cases


def optional_model():
    """p0 -> (A | silent bypass) -> p1: the model accepts the empty trace."""
    net = PetriNet("optional")
    p0, p1 = PetriNet.Place("p0"), PetriNet.Place("p1")
    net.places.update([p0, p1])
    for name, label in [("tA", "A"), ("skip", None)]:
        t = PetriNet.Transition(name, label)
        net.transitions.add(t)
        add_arc_from_to(p0, t, net)
        add_arc_from_to(t, p1, net)
    return net, Marking({p0: 1}), Marking({p1: 1})


def long_silent_model(silent=K):
    """A followed by `silent` mandatory silent transitions."""
    net = PetriNet("long_silent")
    places = [PetriNet.Place(f"p{i}") for i in range(silent + 2)]
    net.places.update(places)
    ts = [PetriNet.Transition("tA", "A")] + [PetriNet.Transition(f"tau{i}", None) for i in range(silent)]
    for i, t in enumerate(ts):
        net.transitions.add(t)
        add_arc_from_to(places[i], t, net)
        add_arc_from_to(t, places[i + 1], net)
    return net, Marking({places[0]: 1}), Marking({places[-1]: 1})


def long_silent_alignment(silent=K):
    """The only (and optimal) alignment of <A>: one synchronous move and `silent` silent moves."""
    return [(("e0", "tA"), ("A", "A"))] + [((">>", f"tau{i}"), (">>", None)) for i in range(silent)]


def test_move_counts_separate_deviations_and_silent_moves():
    aln = [
        (("e0", "tA"), ("A", "A")),  # synchronous
        (("e1", ">>"), ("B", ">>")),  # log move
        ((">>", "tC"), (">>", "C")),  # visible model move
        ((">>", "tau"), (">>", None)),  # silent model move
    ]
    assert move_counts(aln) == (2, 1, 2)


def test_empty_trace_with_zero_denominator_has_fitness_one():
    net, im, fm = optional_model()
    result = compute_alignments(cases(()), net, im, fm, {})[0]
    # PM4Py returns 0 for a zero denominator; the paper defines fitness 1.
    assert result["pm4py_fitness"] == 0
    assert (result["deviations"], result["silent_moves"], result["trace_length"]) == (0, 1, 0)
    assert result["empty_trace_deviations"] == 0 and result["fitness"] == 1.0
    _, _, meta, det = signatures(cases(()), net, im, fm, {}, details=True)
    assert det.fitness.tolist() == [1.0] and det.deviating_visible_moves.tolist() == [0]
    assert meta["fitness_valid"] is True
    assert meta["mean_trace_fitness"] == 1.0 and meta["log_fitness"] == 1.0
    assert meta["sum_deviations"] == 0 and meta["sum_bwc"] == 0 and meta["sum_trace_fitness"] == 1.0
    assert meta["perfectly_fitting_cases"] == 1
    fed = federation_fitness([{**meta, "organization": "o1"}])
    assert fed["log_fitness"] == 1.0 and fed["mean_trace_fitness"] == 1.0


def test_mixed_zero_and_positive_denominators():
    net, im, fm = optional_model()
    _, _, meta, det = signatures(cases((), ("A",), ("A", "A")), net, im, fm, {}, details=True)
    # (), <A>: fitness 1; <A, A>: one log move, 1 - 1 / (2 + 0)
    assert det.fitness.tolist() == [1.0, 1.0, 0.5]
    assert meta["sum_deviations"] == 1 and meta["sum_bwc"] == 3
    assert meta["log_fitness"] == pytest.approx(1 - 1 / 3)
    metas = [
        {"cases": 1, "sum_deviations": 0, "sum_bwc": 0, "sum_trace_fitness": 1.0, "fitness_valid": True},
        {"cases": 2, "sum_deviations": 1, "sum_bwc": 4, "sum_trace_fitness": 1.5, "fitness_valid": True},
    ]
    fed = federation_fitness(metas)
    assert fed["log_fitness"] == pytest.approx(0.75) and fed["mean_trace_fitness"] == pytest.approx(2.5 / 3)
    assert "fitness_unavailable_reason" not in fed
    assert federation_fitness(metas[:1])["log_fitness"] == 1.0  # a valid zero denominator


def test_high_q_alignment_is_counted_from_its_moves_and_fitness_is_withheld(monkeypatch):
    net, im, fm = long_silent_model()
    aln = long_silent_alignment()
    ff = fitness_fields(aln, 1, K)
    assert (ff["deviations"], ff["silent_moves"], ff["trace_length"]) == (0, K, 1)
    assert ff["fitness_condition"] is False and ff["fitness"] is None
    # The empty trace needs the model move A and the same K silent moves: D(<>) = 1, Q(<>) = K.
    monkeypatch.setattr(diagnosis, "empty_trace_counts", lambda *a, **k: (1, K))
    reuse = [{"alignment": aln, "cost": K}]  # cost = K * 0 + K silent moves
    table, _, meta, det = signatures(cases(("A",)), net, im, fm, {}, reuse=reuse, details=True)
    # floor(cost / K) would give one deviation; the moves give none.
    assert det.deviating_visible_moves.tolist() == [0]
    assert det.fitness.isna().all()
    assert meta["perfectly_fitting_cases"] == 1
    assert meta["fitness_valid"] is False and "Q >= K" in meta["fitness_unavailable_reason"]
    for key in ("mean_trace_fitness", "log_fitness", "sum_deviations", "sum_bwc", "sum_trace_fitness"):
        assert meta[key] is None
    assert meta["max_silent_moves"] == K
    # counts and labels do not depend on the fitness condition
    assert int(table.set_index("element").loc["A", "log_move_cases"]) == 0
    assert int(table.set_index("element").loc["A", "executed_cases"]) == 1


def test_federation_withholds_fitness_when_a_summary_is_invalid():
    metas = [
        {"organization": "o1", "cases": 10, "sum_deviations": 1, "sum_bwc": 30, "sum_trace_fitness": 9.5},
        {"organization": "o2", "cases": 5, "sum_deviations": None, "sum_bwc": None,
         "sum_trace_fitness": None, "fitness_valid": False},
    ]
    fed = federation_fitness(metas)
    assert fed["cases"] == 15 and fed["log_fitness"] is None and fed["mean_trace_fitness"] is None
    assert "o2" in fed["fitness_unavailable_reason"]


def test_fit_oracle_stops_when_an_optimal_alignment_has_q_at_least_k(monkeypatch):
    net, im, fm = long_silent_model(1)  # small net; the alignment below is supplied
    monkeypatch.setattr(diagnosis, "compute_alignments", lambda *a, **k: [{"alignment": long_silent_alignment()}])
    with pytest.raises(RuntimeError, match="Q >= K"):
        FitOracle(net, im, fm, {})(("A",))
