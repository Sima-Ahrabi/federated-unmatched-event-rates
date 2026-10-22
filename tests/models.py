"""Small synthetic models, cases and count tables used by the tests."""

from pathlib import Path

import pandas as pd
import yaml
from pm4py.objects.petri_net.obj import PetriNet, Marking
from pm4py.objects.petri_net.utils.petri_utils import add_arc_from_to

from fedexp.data import Case

ROOT = Path(__file__).resolve().parents[1]


def sequence(labels=("A", "B", "C")):
    """A -> B -> C (a label None gives a silent transition)."""
    net = PetriNet("seq")
    places = [PetriNet.Place(f"p{i}") for i in range(len(labels) + 1)]
    net.places.update(places)
    for i, label in enumerate(labels):
        t = PetriNet.Transition(f"t{i}", label)
        net.transitions.add(t)
        add_arc_from_to(places[i], t, net)
        add_arc_from_to(t, places[i + 1], net)
    return net, Marking({places[0]: 1}), Marking({places[-1]: 1})


def choice_model():
    """inc -> (S | B) -> end"""
    net = PetriNet("choice")
    p = [PetriNet.Place(f"p{i}") for i in range(4)]
    net.places.update(p)
    for name, src, dst in [("inc", 0, 1), ("S", 1, 2), ("B", 1, 2), ("end", 2, 3)]:
        t = PetriNet.Transition(name, name)
        net.transitions.add(t)
        add_arc_from_to(p[src], t, net)
        add_arc_from_to(t, p[dst], net)
    return net, Marking({p[0]: 1}), Marking({p[3]: 1})


def swap_model():
    """inc -> (S | B): the trace <S, inc> has two optimal alignments."""
    net = PetriNet("swap")
    p = [PetriNet.Place(f"p{i}") for i in range(3)]
    net.places.update(p)
    for name, src, dst in [("inc", 0, 1), ("S", 1, 2), ("B", 1, 2)]:
        t = PetriNet.Transition(name, name)
        net.transitions.add(t)
        add_arc_from_to(p[src], t, net)
        add_arc_from_to(t, p[dst], net)
    return net, Marking({p[0]: 1}), Marking({p[2]: 1})


def cases(*traces, org="o"):
    return [Case(f"{org}{i}", f"{org}{i}", org, tuple(t)) for i, t in enumerate(traces)]


def table(rows):
    """Local table from (activity, n, exposed cases, unmatched cases) tuples; other counts consistent."""
    return pd.DataFrame(
        [
            {
                "element": e,
                "n_cases": n,
                "executed_cases": m,
                "log_move_cases": a,
                "violation_count": a,
                "unmatched_count": a,
                "required_cases": m,
                "omission_count": 0,
                "involved_cases": m,
            }
            for e, n, m, a in rows
        ]
    )


def tables_from_rates(rates, m):
    return {f"O{i + 1}": table([("e", m, m, int(round(r * m)))]) for i, r in enumerate(rates)}


def make_config(tmp_path):
    """Two organizations from the toy log; organization B swaps B and C in some cases."""
    ev = pd.read_csv(ROOT / "data" / "toy" / "events.csv")
    ids = sorted(ev.case_id.unique())[:40]
    a, b = ids[:20], ids[20:]
    ea = ev[ev.case_id.isin(a)].copy()
    eb = ev[ev.case_id.isin(b)].copy()
    rows = []
    for cid, g in eb.groupby("case_id", sort=False):
        acts = list(g.activity)
        if int(cid.split("_")[1]) % 3 == 0 and "B" in acts and "C" in acts:
            i, j = acts.index("B"), acts.index("C")
            acts[i], acts[j] = acts[j], acts[i]
        rows += [{"case_id": cid, "activity": x} for x in acts]
    ea.to_csv(tmp_path / "a.csv", index=False)
    pd.DataFrame(rows).to_csv(tmp_path / "b.csv", index=False)
    cfg = {
        "name": "toy_local_step",
        "sources": [{"path": "a.csv", "organization": "A"}, {"path": "b.csv", "organization": "B"}],
        "input": {"case_id": "case_id", "activity": "activity", "order": "input"},
        "model": {"path": str(ROOT / "data" / "toy" / "sequence.pnml")},
        "alignment": {"policy": "canonical", "tie_salt": 0, "variant_cache": True},
        "precision_local": False,
        "output_dir": "runs",
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path
