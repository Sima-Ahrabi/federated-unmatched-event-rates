"""Deterministic (canonical) selection among equally optimal alignments.

PM4Py 2.7 hashes Petri-net places, transitions and arcs by object identity
(``id(obj)``).  The state-equation A* keeps enabled transitions in hash-based sets
and breaks ties between search nodes with equal scores by insertion order.  When a
trace has several optimal alignments, the returned one can therefore depend on
memory addresses, and the same trace can receive different alignments in a local
and in a pooled run.

The canonical policy replaces identity hashing by a stable hash of the element
*name* (plus an integer selection seed, ``tie_salt``) while alignments are computed,
and rebuilds the reference net in sorted-name order.  Equality stays identity-based,
so the Petri-net semantics are unchanged; only the iteration order of sets, and
therefore the tie-breaking, becomes a fixed function of (model, trace, seed) for a
fixed software environment.  The A* heuristic solves a linear program; another LP
solver, or another build of it, can return another optimal solution and change the
order in which equal-cost nodes are expanded.  The software environment is
therefore part of the selection policy (see ``fedexp/stack.py``).

* The policy is designed so that, for a fixed environment, the selected alignment of
  a trace does not depend on the run, the process or the other traces in the log
  (trace-local selection).  ``additional_checks/local_vs_pooled.py`` tests this
  property on real data; it is not proved for every input.
* Different seeds give different deterministic tie-breaking policies.  All of them
  return optimal alignments (same cost); the seed is varied only to measure the
  effect of the selection.
"""

from __future__ import annotations
from contextlib import contextmanager
import hashlib
from pm4py.objects.petri_net.obj import PetriNet, Marking
from pm4py.objects.petri_net.utils import petri_utils

# Recorded in every manifest; it identifies the hashing and the rebuild below.
POLICY_VERSION = (
    "canonical-1: blake2b-64 of (salt, kind, repr(name[, label])); net rebuilt in sorted-name order"
)

_ORIGINAL = {
    "place": PetriNet.Place.__hash__,
    "transition": PetriNet.Transition.__hash__,
    "arc": PetriNet.Arc.__hash__,
}
_STATE = {"active": False}


def _stable(salt, kind, key) -> int:
    digest = hashlib.blake2b(f"{salt}|{kind}|{key!r}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=True)


@contextmanager
def canonical_policy(salt):
    """``salt=None`` keeps PM4Py's default identity hashing (no canonical policy)."""
    if salt is None:
        yield
        return
    if type(salt) is not int or salt < 0:
        raise ValueError("tie_salt must be a nonnegative integer or null")
    if _STATE["active"]:
        raise RuntimeError("Nested canonical policies are not supported")

    # The stable hash is computed once per object and cached on it: markings are
    # hashed millions of times during the A* search, and recomputing a cryptographic
    # digest each time would make the search much slower.
    def place_hash(self):
        h = self.__dict__.get("_canonical_hash")
        if h is None or h[0] != salt:
            h = (salt, _stable(salt, "p", self.name))
            self.__dict__["_canonical_hash"] = h
        return h[1]

    def transition_hash(self):
        h = self.__dict__.get("_canonical_hash")
        if h is None or h[0] != salt:
            h = (salt, _stable(salt, "t", (self.name, self.label)))
            self.__dict__["_canonical_hash"] = h
        return h[1]

    def arc_hash(self):
        h = self.__dict__.get("_canonical_hash")
        if h is None or h[0] != salt:
            h = (salt, _stable(salt, "a", (self.source.name, self.target.name)))
            self.__dict__["_canonical_hash"] = h
        return h[1]

    PetriNet.Place.__hash__ = place_hash
    PetriNet.Transition.__hash__ = transition_hash
    PetriNet.Arc.__hash__ = arc_hash
    _STATE["active"] = True
    try:
        yield
    finally:
        PetriNet.Place.__hash__ = _ORIGINAL["place"]
        PetriNet.Transition.__hash__ = _ORIGINAL["transition"]
        PetriNet.Arc.__hash__ = _ORIGINAL["arc"]
        _STATE["active"] = False


def canonical_copy(net, im, fm):
    """Rebuild (net, im, fm) in sorted-name order under the active hash policy.

    Must be called inside ``canonical_policy``.  Place and transition names must
    be unique (they are for PNML-imported nets; ``validate_model`` checks it).
    """
    names = [p.name for p in net.places]
    if len(set(names)) != len(names):
        raise ValueError("Canonical alignment requires unique place names")
    tnames = [t.name for t in net.transitions]
    if len(set(tnames)) != len(tnames):  # the rebuild maps transitions by name
        raise ValueError("Canonical alignment requires unique transition names")
    new = PetriNet(net.name)
    places = {}
    for p in sorted(net.places, key=lambda x: repr(x.name)):
        q = PetriNet.Place(p.name)
        new.places.add(q)
        places[p.name] = q
    transitions = {}
    for t in sorted(net.transitions, key=lambda x: (repr(x.name), repr(x.label))):
        u = PetriNet.Transition(t.name, t.label)
        new.transitions.add(u)
        transitions[t.name] = u
    arcs = sorted(net.arcs, key=lambda a: (repr(a.source.name), repr(a.target.name)))
    for a in arcs:
        if isinstance(a.source, PetriNet.Place):
            petri_utils.add_arc_from_to(places[a.source.name], transitions[a.target.name], new, a.weight)
        else:
            petri_utils.add_arc_from_to(transitions[a.source.name], places[a.target.name], new, a.weight)
    # Iterate over items(): a lookup im[p] would use the new hash on a dict
    # that was filled with the old (identity) hash.
    new_im = Marking()
    for p, n in sorted(im.items(), key=lambda x: repr(x[0].name)):
        new_im[places[p.name]] = n
    new_fm = Marking()
    for p, n in sorted(fm.items(), key=lambda x: repr(x[0].name)):
        new_fm[places[p.name]] = n
    return new, new_im, new_fm
