"""Checks of the two reference models (no event data are read).

For each model the script checks:

1. The model requirements of the method and of the selection policy: explicit initial
   and final markings, unique place and transition names (the canonical policy hashes
   and sorts the net by name, fedexp/canonical.py), exactly one visible transition per
   activity, at most one arc between two nodes, and only ordinary arcs (no reset or
   inhibitor arcs).
2. The alignment of the empty trace, which gives the term D(<>) of the trace fitness.
   It is computed in two independent ways:
   (a) without PM4Py: a shortest-path search over the markings of the net, with cost
       K = 10,000 per visible and 1 per silent transition; the cheapest complete run
       is the optimal alignment of the empty trace, with cost C = K*D + Q;
   (b) with the repository code: the alignment selected by PM4Py with the canonical
       policy (selection seed 0).
   Both must give the same D and Q.  A second search finds the smallest number of
   visible transitions of any complete run; if it equals D, no complete run has
   fewer visible transitions than the selected empty-trace alignment.

Usage (from the repository root):
  python additional_checks/reference_models.py --out runs/reference_models.json
  python additional_checks/reference_models.py --model name=path/to/model.pnml --out runs/models.json
"""

import argparse
import hashlib
import heapq
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K = 10000
MODELS = {
    "bpi2012": ROOT / "data" / "bpi2012" / "reference_model.pnml",
    "bpi2015": ROOT / "data" / "bpi2015" / "reference_model.pnml",
}


def require(condition, message):
    """Stop with an error (unlike assert, this also works with python -O)."""
    if not condition:
        raise SystemExit(message)


def _tag(element):
    return element.tag.split("}")[-1]


def _text(element):
    """Text of the first <text> child (PNML style), or None."""
    for x in element.iter():
        if _tag(x) == "text" and x.text is not None:
            return x.text.strip()
    return None


def read_pnml(path):
    """Read places, transitions, arcs and markings of a PNML file with ElementTree only.

    Names follow PM4Py's importer: a place or transition is named by its id; the label
    of a transition is the text of its <name>; a transition is silent if a
    <toolspecific> element marks it as invisible.
    """
    root = ET.parse(path).getroot()
    places, transitions, arcs, im, fm = [], {}, [], {}, {}
    for el in root.iter():
        tag = _tag(el)
        if tag == "place" and el.get("id") is not None:  # not the <place idref=...> of a final marking
            places.append(el.get("id"))
            for sub in el:
                if _tag(sub) == "initialMarking" and _text(sub):
                    tokens = int(_text(sub))
                    if tokens > 0:
                        im[el.get("id")] = tokens
        elif tag == "transition":
            label, silent = el.get("id"), False
            for sub in el:
                if _tag(sub) == "name" and _text(sub) is not None:
                    label = _text(sub)
                if _tag(sub) == "toolspecific" and "invisible" in (sub.get("activity") or ""):
                    silent = True
            transitions[el.get("id")] = None if silent else label
        elif tag == "arc":
            weight, kind = 1, "normal"
            for sub in el:
                if _tag(sub) == "inscription" and _text(sub):
                    weight = int(_text(sub))
                if _tag(sub).lower().endswith("arctype") and _text(sub):
                    kind = _text(sub)
            arcs.append((el.get("source"), el.get("target"), weight, kind))
        elif tag == "finalmarkings":
            for pl in el.iter():
                if _tag(pl) == "place" and _text(pl):
                    tokens = int(_text(pl))
                    if tokens > 0:
                        fm[pl.get("idref")] = tokens
    return places, transitions, arcs, im, fm


def requirements(places, transitions, arcs, im, fm):
    labels = [x for x in transitions.values() if x is not None]
    pairs = [(s, t) for s, t, _, _ in arcs]
    nodes = set(places) | set(transitions)
    return {
        "explicit_markings": bool(im) and bool(fm),
        "unique_place_names": len(set(places)) == len(places),
        "unique_transition_names": len(set(transitions)) == len(transitions),
        "one_visible_transition_per_activity": len(set(labels)) == len(labels),
        "unique_arcs": len(set(pairs)) == len(pairs),
        "arcs_between_existing_nodes": all(s in nodes and t in nodes for s, t in pairs),
        "ordinary_arcs": all(kind == "normal" for _, _, _, kind in arcs),
        "arc_weights": sorted({w for _, _, w, _ in arcs}),
    }


def _firing_rules(transitions, arcs):
    pre = {t: {} for t in transitions}
    post = {t: {} for t in transitions}
    for s, t, w, _ in arcs:
        if s in transitions:
            post[s][t] = post[s].get(t, 0) + w
        else:
            pre[t][s] = pre[t].get(s, 0) + w
    return pre, post


def _successors(marking, transitions, pre, post):
    m = dict(marking)
    for t, label in transitions.items():
        if all(m.get(p, 0) >= w for p, w in pre[t].items()):
            new = dict(m)
            for p, w in pre[t].items():
                new[p] -= w
                if new[p] == 0:
                    del new[p]
            for p, w in post[t].items():
                new[p] = new.get(p, 0) + w
            yield tuple(sorted(new.items())), label is not None


def cheapest_complete_run(transitions, arcs, im, fm, lexicographic=False):
    """Dijkstra over markings from the initial to the final marking.

    lexicographic=False: cost K per visible and 1 per silent transition (the alignment
    cost of the empty trace).  lexicographic=True: first the number of visible
    transitions, then the number of silent ones.  Returns (visible, silent, markings seen).
    """
    pre, post = _firing_rules(transitions, arcs)
    start, goal = tuple(sorted(im.items())), tuple(sorted(fm.items()))

    def key(d, q):
        return (d, q) if lexicographic else (K * d + q,)

    heap = [(key(0, 0), 0, 0, start)]
    done = set()
    while heap:
        _, d, q, m = heapq.heappop(heap)
        if m in done:
            continue
        done.add(m)
        if m == goal:
            return d, q, len(done)
        for new, visible in _successors(m, transitions, pre, post):
            if new not in done:
                nd, nq = d + int(visible), q + int(not visible)
                heapq.heappush(heap, (key(nd, nq), nd, nq, new))
    raise SystemExit("The final marking is not reachable")


def selected_empty_alignment(path):
    """The empty-trace alignment selected by the repository code (PM4Py, canonical policy)."""
    sys.path.insert(0, str(ROOT))
    from pm4py.objects.petri_net.importer import importer as pnml_in
    from fedexp.data import Case
    from fedexp.diagnosis import compute_alignments, validate_model

    net, im, fm = pnml_in.apply(str(path))
    labels = validate_model(net, im, fm)
    settings = {"policy": "canonical", "tie_salt": 0, "lp_solver": "cvxopt"}
    result = compute_alignments([Case("empty", "empty", "check", ())], net, im, fm, settings)[0]
    require(isinstance(result, dict), f"{path}: the empty trace has no alignment")
    model_moves = [labels_pair[1] for _, labels_pair in result["alignment"]]
    require(all(lp[0] == ">>" for _, lp in result["alignment"]), "the empty trace has a log move")
    return {
        "cost": int(result["cost"]),
        "D": sum(x is not None for x in model_moves),
        "Q": sum(x is None for x in model_moves),
        "pm4py_places": len(net.places),
        "pm4py_transitions": len(net.transitions),
        "pm4py_visible": len(labels),
    }


def check_model(path, with_pm4py=True):
    path = Path(path)
    places, transitions, arcs, im, fm = read_pnml(path)
    req = requirements(places, transitions, arcs, im, fm)
    d, q, seen = cheapest_complete_run(transitions, arcs, im, fm)
    d_min, q_at_d_min, _ = cheapest_complete_run(transitions, arcs, im, fm, lexicographic=True)
    try:
        shown = str(path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        shown = str(path)
    report = {
        "file": shown,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "places": len(places),
        "transitions": len(transitions),
        "visible_transitions": sum(x is not None for x in transitions.values()),
        "silent_transitions": sum(x is None for x in transitions.values()),
        "arcs": len(arcs),
        "requirements": req,
        "empty_trace": {
            "optimal_cost": K * d + q,
            "D": d,
            "Q": q,
            "Q_below_K": q < K,
            "markings_searched": seen,
            "fewest_visible_transitions_of_a_complete_run": d_min,
            "silent_transitions_of_that_run": q_at_d_min,
        },
    }
    if with_pm4py:
        sel = selected_empty_alignment(path)
        report["empty_trace"]["selected_alignment"] = {k: sel[k] for k in ("cost", "D", "Q")}
        report["empty_trace"]["selected_equals_search"] = (sel["cost"], sel["D"], sel["Q"]) == (K * d + q, d, q)
        report["pm4py_import_agrees"] = (sel["pm4py_places"], sel["pm4py_transitions"], sel["pm4py_visible"]) == (
            len(places),
            len(transitions),
            report["visible_transitions"],
        )
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[], help="name=path.pnml (default: the two reference models)")
    ap.add_argument("--no-pm4py", action="store_true", help="skip the alignment computed with PM4Py")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    models = dict(m.split("=", 1) for m in a.model) if a.model else MODELS
    report = {name: check_model(path, with_pm4py=not a.no_pm4py) for name, path in models.items()}
    for name, r in report.items():
        bad = [k for k, v in r["requirements"].items() if v is False]
        require(not bad, f"{name}: model requirement not met: {bad}")
        if "selected_equals_search" in r["empty_trace"]:
            require(r["empty_trace"]["selected_equals_search"], f"{name}: PM4Py and the search disagree")
            require(r["pm4py_import_agrees"], f"{name}: PM4Py reads another net")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
