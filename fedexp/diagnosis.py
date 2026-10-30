"""Alignments and activity-level indicators of one organization.

For every case, the projected trace is aligned with the reference model (canonical
selection, ``fedexp/canonical.py``) and the selected alignment is replayed to obtain
the case-level indicators of the paper:

    lambda  >= 1 unmatched event (log move) of activity e        -> log_move_cases
    pi      >= 1 log move of e at a marking where e is not enabled -> violation_count
    rho     number of log moves of e                              -> unmatched_count
    omega   >= 1 visible model move on e                          -> omission_count
    exposures: executed_cases = cases whose projected trace contains e,
               required_cases = cases whose selected model run contains e.

``signatures`` sums these indicators into the local count table of one organization.
The indicators describe the selected alignment, not necessarily the cause of a mismatch.
"""

from __future__ import annotations
from collections import Counter
from dataclasses import replace
import hashlib
import json
import time
import numpy as np
import pandas as pd
from pm4py.objects.log.obj import EventLog, Trace, Event
from pm4py.objects.petri_net import semantics
from pm4py.algo.conformance.alignments.petri_net import algorithm as align
from .canonical import canonical_policy, canonical_copy
from .stack import lp_solver, lp_solver_name
from .data import tie_counts as _tie_counts

# Definition of the shared counts (recorded in every manifest).  Local tables computed
# under different definitions must not be aggregated together.
INDICATOR_DEFINITIONS = (
    "per case and visible activity e of the selected alignment of the projection onto "
    "the model alphabet: lambda = >= 1 log move on e (log_move_cases); omega = >= 1 "
    "visible model move on e (omission_count); pi = >= 1 log move on e at a marking where "
    "e is not enabled (violation_count); rho = number of log moves on e (unmatched_count); "
    "exposures: executed_cases = projected trace contains e, required_cases = selected "
    "model run contains e"
)
COSTS = {"log": 10000, "visible_model": 10000, "invisible_model": 1, "sync": 0}
K = COSTS["log"]  # cost of a log move and of a visible model move


def move_counts(alignment):
    """Counts of one alignment, taken directly from its moves.

    Returns (D, Q, n): D = log moves + visible model moves (deviations), Q = silent
    model moves, n = moves with a log side (the length of the aligned trace).  D is not
    derived from floor(cost / K), which is correct only when Q < K.
    """
    d = q = n = 0
    for (log_id, model_id), (_, model_label) in alignment:
        has_log, has_model = log_id != ">>", model_id != ">>"
        n += has_log
        if has_log and not has_model:
            d += 1
        elif has_model and not has_log:
            if model_label is None:
                q += 1
            else:
                d += 1
    return d, q, n


def fitness_fields(alignment, d0, q0, out_of_model=0):
    """Deviation-count fitness of one selected alignment (paper, trace-fitness equation).

    f = 1 - D / (|sigma| + D(<>)), and f = 1 when this denominator is zero.  The value
    is reported only when Q < K holds for this alignment and for the selected alignment
    of the empty trace (q0); otherwise ``fitness`` is None and ``fitness_condition`` is
    False.  The activity indicators do not depend on this condition.
    """
    d, q, n = move_counts(alignment)
    valid = q < K and q0 < K
    out = {
        "deviations": d,
        "silent_moves": q,
        "trace_length": n,
        "empty_trace_deviations": d0,
        "empty_trace_silent_moves": q0,
        "fitness_condition": valid,
        "fitness": None,
        "fitness_with_out_of_model": None,
    }
    if valid:
        den = n + d0
        out["fitness"] = 1.0 if den == 0 else 1 - d / den
        den_m = den + out_of_model
        out["fitness_with_out_of_model"] = 1.0 if den_m == 0 else 1 - (d + out_of_model) / den_m
    return out


def model_fingerprint(net, im, fm):
    """SHA-256 of the model structure: place and transition IDs, labels, arcs, markings.

    Two runs (or two organizations) use the same reference model only if their
    fingerprints are equal; a matching activity set is not enough.
    """
    payload = {
        "places": sorted(str(p.name) for p in net.places),
        "transitions": sorted(
            [str(t.name), t.label if t.label is not None else None] for t in net.transitions
        ),
        "arcs": sorted(
            [str(a.source.name), str(a.target.name), int(getattr(a, "weight", 1))] for a in net.arcs
        ),
        "initial_marking": sorted([str(p.name), int(n)] for p, n in im.items()),
        "final_marking": sorted([str(p.name), int(n)] for p, n in fm.items()),
    }
    return hashlib.sha256(json.dumps(payload, separators=(",", ":"), default=str).encode()).hexdigest()


def to_log(cases):
    return EventLog(
        [
            Trace([Event({"concept:name": a}) for a in c.events], attributes={"concept:name": c.uid})
            for c in cases
        ]
    )


def validate_model(net, im, fm):
    if not im or not fm:
        raise ValueError("Both initial and final markings must be explicitly available")
    names = [str(t.name) for t in net.transitions]
    if len(set(names)) != len(names):
        raise ValueError("Transition IDs must be unique")
    labels = [t.label for t in net.transitions if t.label is not None]
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("The method requires unique visible labels; duplicate labels are unsupported")
    if any(not isinstance(x, str) or not x.strip() or x == ">>" for x in labels):
        raise ValueError("Visible labels must be nonempty strings other than '>>'")
    for arc in net.arcs:
        if getattr(arc, "properties", {}).get("arctype"):
            raise ValueError("Only ordinary weighted place/transition nets are supported")
    return sorted(labels)


def replay_one(result, case, net, im, fm):
    """Replay one selected alignment; return the activities with a model move, with a log move
    at a marking where they are not enabled, and the number of log moves per activity.

    The alignment must be complete; a missing alignment stops the run (no case is dropped).
    """
    if not isinstance(result, dict) or result.get("alignment") is None:
        raise RuntimeError(f"No complete alignment for case {case.uid}; results are not published")
    by_name = {str(t.name): t for t in net.transitions}
    by_label = {t.label: t for t in net.transitions if t.label is not None}
    omission, violation = set(), set()
    unmatched = Counter()
    marking = im.copy()
    observed = []
    for move in result["alignment"]:
        if not (
            isinstance(move, (tuple, list))
            and len(move) == 2
            and all(isinstance(v, (tuple, list)) and len(v) == 2 for v in move)
        ):
            raise ValueError(f"Expected product-aware alignment, received {move!r}")
        (log_id, model_id), (log_label, model_label) = move
        has_log, has_model = log_id != ">>", model_id != ">>"
        if has_log:
            if log_label is None:
                raise ValueError("A log move has no event label")
            observed.append(log_label)
        transition = by_name.get(str(model_id)) if has_model else None
        if has_model and transition is None:
            raise ValueError(f"Unresolved transition ID: {model_id}")
        if has_model and transition.label != model_label:
            raise ValueError("Model descriptor label does not match transition ID")
        if has_log and has_model:
            if log_label != transition.label:
                raise ValueError("Invalid synchronous move")
        elif has_log:
            if log_label in by_label:
                unmatched[log_label] += 1
                if not semantics.is_enabled(by_label[log_label], net, marking):
                    violation.add(log_label)
        elif has_model and transition.label is not None:
            omission.add(transition.label)
        elif not has_model:
            raise ValueError("Alignment contains a double skip")
        if has_model:
            if not semantics.is_enabled(transition, net, marking):
                raise ValueError("Alignment fires a disabled transition")
            marking = semantics.execute(transition, net, marking)
    # Alignments are computed on the projection onto the model alphabet; events
    # outside the alphabet are log moves in every optimal alignment and never
    # change the marking (projection proposition of the paper).
    if project(observed, by_label) != project(case.events, by_label):
        raise ValueError("Alignment log projection does not equal the (projected) input case")
    if len(observed) not in (len(case.events), len(project(case.events, by_label))):
        raise ValueError("Alignment log projection has an unexpected length")
    if marking != fm:
        raise ValueError("Alignment did not reach the final marking")
    return omission, violation, unmatched


def any_move_labels(result):
    """Visible labels with any move (synchronous, model or log move) in the alignment."""
    out = set()
    for move in result["alignment"]:
        (log_id, model_id), (log_label, model_label) = move
        if model_id != ">>" and model_label is not None:
            out.add(model_label)
        if log_id != ">>" and log_label is not None:
            out.add(log_label)
    return out


def model_side_labels(result):
    """Visible labels fired on the model side (synchronous or model moves)."""
    out = set()
    for move in result["alignment"]:
        (_, model_id), (_, model_label) = move
        if model_id != ">>" and model_label is not None:
            out.add(model_label)
    return out


def alignment_policy(settings):
    """Return the selection seed (``tie_salt``) of the canonical selection policy."""
    policy = settings.get("policy", "canonical")
    if policy != "canonical":
        raise ValueError("alignment.policy must be canonical")
    salt = settings.get("tie_salt", 0)
    if type(salt) is not int or salt < 0:
        raise ValueError("alignment.tie_salt must be a nonnegative integer")
    return salt


def compute_alignments(cases, net, im, fm, settings, salt="from_settings"):
    """Optimal alignments with explicit costs and the canonical selection policy.

    Costs: synchronous move 0, log move and visible model move K = 10000, silent model
    move 1, so the cost of an alignment is C = K*D + Q.  The search minimizes C.
    D and Q are counted directly from the moves of each selected alignment
    (``move_counts``), and so are D(<>) and Q(<>) of the selected alignment of the
    empty trace.  ``fitness`` is the deviation-count fitness of the paper,
    1 - D / (|sigma| + D(<>)), with value 1 for a zero denominator; it is None when
    Q >= K for this alignment or for the empty-trace alignment.  PM4Py's own value,
    1 - floor(C/K) / floor(bwc/K) (0 for a zero denominator), is kept as
    ``pm4py_fitness``; the two agree whenever Q < K and the denominator is positive.
    """
    if salt == "from_settings":
        salt = alignment_policy(settings)
    solver = lp_solver_name(settings)
    alphabet = {t.label for t in net.transitions if t.label is not None}
    if settings.get("project_out_of_model", True):
        projected = [replace(c, events=project(c.events, alphabet), stamps=None) for c in cases]
    else:
        # Full traces: out-of-model events become log moves chosen by the aligner.
        # Used only in the tests of the projection proposition.
        projected = list(cases)
    use_cache = bool(settings.get("variant_cache", False)) and salt is not None
    # The selected alignment depends on the model, the seed, the projection and the LP
    # solver; all four are in the key.
    key = (net_fingerprint(net, im, fm), salt, bool(settings.get("project_out_of_model", True)), solver)
    store = _VARIANT_CACHE.setdefault(key, {}) if use_cache else {}
    todo = [p for p in dict.fromkeys(c.events for c in projected) if p not in store]
    if todo:
        aligned = _align(todo, net, im, fm, settings, salt, solver)
        fresh = dict(zip(todo, aligned))
        for v, r in fresh.items():
            if isinstance(r, dict):  # a failed alignment (None) is never cached
                store[v] = r
    else:
        fresh = {}
    raw = [fresh[p.events] if p.events in fresh else store[p.events] for p in projected]
    d0 = q0 = None
    results = []
    for c, p, r in zip(cases, projected, raw):
        if not isinstance(r, dict):
            results.append(r)
            continue
        r = dict(r)  # PM4Py may share one dict between equal variants
        m = len(c.events) - len(project(c.events, alphabet))
        r["out_of_model_events"] = m
        if not settings.get("project_out_of_model", True):
            m = 0  # the out-of-model events are already inside the aligned trace
        if r.get("alignment") is not None:
            if d0 is None:
                d0, q0 = empty_trace_counts(net, im, fm, settings, salt)
            if "pm4py_fitness" not in r:
                r["pm4py_fitness"] = r.get("fitness")
            r.update(fitness_fields(r["alignment"], d0, q0, m))
        results.append(r)
    return results


def _align(variants, net, im, fm, settings, salt, solver):
    """Align the given traces (tuples of labels) with the canonical selection policy."""
    from .data import Case

    params = {"ret_tuple_as_trans_desc": True, "show_progress_bar": False}
    # No time limit by default (null = PM4Py's unlimited default).  A limit that is
    # hit returns no alignment, and replay_one then stops the run.
    for key, name in (("timeout_per_trace", "max_align_time_trace"), ("timeout_per_log", "max_align_time")):
        if settings.get(key) is not None:
            params[name] = float(settings[key])
    with lp_solver(solver), canonical_policy(salt):
        n, i, f = canonical_copy(net, im, fm)
        params["model_cost_function"] = {t: 1 if t.label is None else K for t in n.transitions}
        params["sync_cost_function"] = {t: 0 for t in n.transitions}
        todo_cases = [Case(f"v{j}", f"v{j}", "variant", tuple(v)) for j, v in enumerate(variants)]
        return align.apply_log(
            to_log(todo_cases),
            n,
            i,
            f,
            variant=align.Variants.VERSION_STATE_EQUATION_A_STAR,
            parameters=params,
        )


_EMPTY_CACHE = {}


def empty_trace_counts(net, im, fm, settings, salt="from_settings"):
    """D(<>) and Q(<>) of the selected alignment of the empty trace, counted from its moves.

    Computed with the same costs, selection seed and LP solver as the case alignments,
    once per model, seed and solver.
    """
    if salt == "from_settings":
        salt = alignment_policy(settings)
    solver = lp_solver_name(settings)
    key = (net_fingerprint(net, im, fm), salt, solver)
    if salt is not None and key in _EMPTY_CACHE:
        return _EMPTY_CACHE[key]
    r = _align([()], net, im, fm, settings, salt, solver)[0]
    if not isinstance(r, dict) or r.get("alignment") is None:
        raise RuntimeError("The empty trace has no alignment; fitness cannot be computed")
    d0, q0, n0 = move_counts(r["alignment"])
    if n0 != 0:
        raise RuntimeError("The alignment of the empty trace contains a log move")
    if salt is not None:
        _EMPTY_CACHE[key] = (d0, q0)
    return d0, q0


_VARIANT_CACHE = {}


def net_fingerprint(net, im, fm):
    """Content hash of a net and markings (names, labels, arcs, weights).

    Computed from the content on every call, so the variant cache can never return
    alignments computed for another (or a changed) model.
    """
    desc = (
        sorted((repr(t.name), repr(t.label)) for t in net.transitions),
        sorted(repr(p.name) for p in net.places),
        sorted((repr(a.source.name), repr(a.target.name), a.weight) for a in net.arcs),
        sorted((repr(p.name), n) for p, n in im.items()),
        sorted((repr(p.name), n) for p, n in fm.items()),
    )
    return hashlib.sha256(repr(desc).encode()).hexdigest()


def project(events, alphabet):
    return tuple(a for a in events if a in alphabet)


def signatures(cases, net, im, fm, settings, reuse=None, salt="from_settings", details=False):
    """Local count table of one organization (one row per activity), the alignment
    results and the local summary values.  No case is dropped; a failed alignment stops.

    ``reuse`` re-counts given alignment results instead of computing new ones.  With
    details=True, a fourth value is returned: one row per case with its alignment cost,
    fitness and the activities on which it deviates.  These rows contain case
    information; they stay with the organization and are never shared.
    """
    labels = validate_model(net, im, fm)
    if not cases:
        raise ValueError("Cannot diagnose an empty organization")
    start = time.perf_counter()
    results = compute_alignments(cases, net, im, fm, settings, salt) if reuse is None else reuse
    if results is None or len(results) != len(cases):
        raise RuntimeError("Alignment result count does not equal case count")
    om, vi, un, lam = Counter(), Counter(), Counter(), Counter()
    required, executed, involved = Counter(), Counter(), Counter()  # denominators of conditional rates
    label_set = set(labels)
    used_salt = alignment_policy(settings) if salt == "from_settings" else salt
    # D(<>) and Q(<>) of the selected empty-trace alignment, also for reused alignments
    d0, q0 = empty_trace_counts(net, im, fm, settings, used_salt)
    projecting = settings.get("project_out_of_model", True)
    fit_rows = []  # per case: fitness fields counted from the selected alignment
    rows_case = []
    ties = {"raw": Counter(), "projected": Counter()}
    ties_known = True
    empty_projected = 0
    case_hash = hashlib.sha256()
    for case, result in zip(cases, results):
        o, v, u = replay_one(result, case, net, im, fm)
        m_out = len(case.events) - len(project(case.events, label_set)) if projecting else 0
        ff = fitness_fields(result["alignment"], d0, q0, m_out)
        fit_rows.append(ff)
        om.update(o)
        vi.update(v)
        un.update(u)
        lam.update(k for k, n_moves in u.items() if n_moves > 0)  # lambda: >= 1 log move on e
        req = model_side_labels(result)
        exe = set(case.events) & label_set
        required.update(req)
        involved.update(any_move_labels(result) & label_set)
        executed.update(exe)
        empty_projected += int(not exe)
        if case.stamps is not None and len(case.stamps) == len(case.events):
            ties["raw"].update(_tie_counts(case.stamps))
            ties["projected"].update(
                _tie_counts([s for a, s in zip(case.events, case.stamps) if a in label_set])
            )
        else:
            ties_known = False
        case_hash.update(
            json.dumps(
                [case.uid, result.get("cost"), result["alignment"]], default=str, separators=(",", ":")
            ).encode("utf-8")
        )
        if details:
            rows_case.append(
                {
                    "case_uid": case.uid,
                    "cost": result.get("cost"),
                    # D counted from the moves (log moves + visible model moves)
                    "deviating_visible_moves": ff["deviations"],
                    # None when Q >= K (see fitness_fields)
                    "fitness": ff["fitness"],
                    "out_of_model_events": result.get("out_of_model_events"),
                    "omission": "|".join(sorted(o)),
                    "violation": "|".join(sorted(v)),
                    "unmatched": "|".join(f"{k}:{u[k]}" for k in sorted(u)),
                    # exposures (for regrouping cases into random partitions; kept locally)
                    "executed": "|".join(sorted(exe)),
                    "required": "|".join(sorted(req)),
                }
            )
    rows = [
        {
            "element": e,
            "n_cases": len(cases),
            "omission_count": om[e],
            "violation_count": vi[e],
            "unmatched_count": un[e],
            "log_move_cases": lam[e],
            "omission_rate": om[e] / len(cases),
            "violation_rate": vi[e] / len(cases),
            "unmatched_execution_rate": un[e] / len(cases),
            # Exposures:
            #   required_cases  - the selected model run contains e (synchronous or model move);
            #   involved_cases  - any move on e (synchronous, model or log move);
            #   executed_cases  - e occurs in the projected trace.
            "required_cases": required[e],
            "involved_cases": involved[e],
            "executed_cases": executed[e],
            "omission_conditional_rate": om[e] / required[e] if required[e] else float("nan"),
            "omission_rate_given_any_move": om[e] / involved[e] if involved[e] else float("nan"),
            "violation_conditional_rate": vi[e] / executed[e] if executed[e] else float("nan"),
        }
        for e in labels
    ]
    # Fitness from the directly counted D, Q and |sigma|.  It is reported only when every
    # selected alignment, including the empty-trace alignment, has Q < K; otherwise the
    # fitness values are None and the reason is recorded.  Counts and labels are unaffected.
    valid = all(ff["fitness_condition"] for ff in fit_rows)
    deviations = [ff["deviations"] for ff in fit_rows]
    denominators = [ff["trace_length"] + d0 for ff in fit_rows]  # |sigma| + D(<>)
    fitness = [ff["fitness"] for ff in fit_rows] if valid else []
    max_q = max([q0] + [ff["silent_moves"] for ff in fit_rows])
    if valid:
        reason = None
    else:
        high = sum(ff["silent_moves"] >= K for ff in fit_rows)
        reason = (
            f"Q >= K = {K} in {high} selected case alignment(s)"
            + (" and in the empty-trace alignment" if q0 >= K else "")
            + "; deviation-count fitness is not reported"
        )
    out_of_model = int(sum(r.get("out_of_model_events", 0) for r in results if isinstance(r, dict)))
    events = sum(len(c.events) for c in cases)
    metadata = {
        "cases": len(cases),
        "events": events,
        "projected_events": events - out_of_model,
        "alignment_seconds": time.perf_counter() - start,
        "mean_trace_fitness": float(np.mean(fitness)) if valid else None,
        "mean_trace_fitness_with_out_of_model": (
            float(np.mean([ff["fitness_with_out_of_model"] for ff in fit_rows])) if valid else None
        ),
        "out_of_model_events": out_of_model,
        # log fitness: 1 - sum of deviations / sum of (|trace| + D(<>)); 1 for a zero denominator
        "log_fitness": (
            (float(1 - sum(deviations) / sum(denominators)) if sum(denominators) > 0 else 1.0)
            if valid
            else None
        ),
        # the two sums of the log fitness and the sum of trace fitness: the federation
        # values follow exactly from these shared numbers
        "sum_deviations": int(sum(deviations)) if valid else None,
        "sum_bwc": int(sum(denominators)) if valid else None,  # sum of |sigma| + D(<>)
        "sum_trace_fitness": float(sum(fitness)) if valid else None,
        "fitness_valid": valid,
        "fitness_unavailable_reason": reason,
        "max_silent_moves": int(max_q),
        "empty_trace_deviations": int(d0),
        "empty_trace_silent_moves": int(q0),
        "perfectly_fitting_cases": int(sum(d == 0 for d in deviations)),
        "empty_projected_cases": empty_projected,  # kept and aligned
        "failed_cases": 0,  # any failed alignment stops the run (replay_one raises)
        "tie_statistics": {k: dict(v) for k, v in ties.items()} if ties_known else None,
        "case_level_sha256": case_hash.hexdigest(),  # digest only, never the alignments
        "fitness_values": len(fitness),
        "reused_alignments": reuse is not None,
        "alignment_policy": "reused" if reuse is not None else f"canonical(salt={used_salt})",
    }
    if details:
        return pd.DataFrame(rows), results, metadata, pd.DataFrame(rows_case)
    return pd.DataFrame(rows), results, metadata


class FitOracle:
    """Does a sequence fit the model perfectly?

    Uses only the number of visible deviations D of an optimal alignment, counted from
    its moves.  With Q < K (checked; the oracle stops otherwise), D = floor(C/K) is the
    same for every optimal alignment, so the answer is independent of the selection
    policy and of the activity attribution being evaluated.
    """

    def __init__(self, net, im, fm, settings):
        self.net, self.im, self.fm, self.settings = net, im, fm, settings
        self.cache = {}
        self.costs = {}  # number of visible deviations of an optimal alignment

    def prime(self, sequences):
        todo = sorted({tuple(s) for s in sequences} - set(self.cache))
        if not todo:
            return
        from .data import Case

        cases = [Case(f"v{i}", f"v{i}", "oracle", s) for i, s in enumerate(todo)]
        results = compute_alignments(cases, self.net, self.im, self.fm, self.settings)
        for s, r in zip(todo, results):
            if not isinstance(r, dict) or r.get("alignment") is None:
                raise RuntimeError("Fitting oracle could not align a sequence")
            d, q, _ = move_counts(r["alignment"])
            if q >= K:
                # With Q >= K, a minimum-cost alignment may prefer a deviation to a long
                # silent path, so D = 0 no longer decides whether the sequence fits.
                raise RuntimeError(f"Fitting oracle: an optimal alignment has Q >= K = {K} silent moves")
            self.costs[s] = d
            self.cache[s] = d == 0

    def __call__(self, events):
        events = tuple(events)
        if events not in self.cache:
            self.prime([events])
        return self.cache[events]

    def cost(self, events):
        events = tuple(events)
        if events not in self.costs:
            self.prime([events])
        return self.costs[events]
