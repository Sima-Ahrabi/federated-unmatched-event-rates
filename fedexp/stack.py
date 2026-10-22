"""Software environment of the alignment step: LP solver, version check, selection canary.

The canonical selection policy is deterministic only for a fixed software environment.
The state-equation A* of PM4Py solves a linear program for its heuristic; another LP
solver, or another build of it, can return another optimal solution and so change
the order in which equal-cost search nodes are expanded.

PM4Py 2.7.17 chooses its default LP solver at import time (cvxopt if it can be
imported, otherwise scipy, without a message).  Here the solver is an explicit
setting (``alignment.lp_solver``, default ``cvxopt``), its version is checked, and
the environment is recorded in every local manifest.  The *selection canary* aligns
a fixed set of synthetic traces (generated from the model alphabet only, no event
data) and hashes the selected alignments: two organizations whose environments
select differently get different hashes, even when all version strings agree.
"""

from __future__ import annotations
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import platform

import numpy as np

# Versions used in the experiments.  A run stops if the installed versions differ.
REQUIRED_VERSIONS = {"pm4py": "2.7.17", "cvxopt": "1.3.3"}
# alignment.lp_solver -> PM4Py LP-solver variant used by the state-equation A*
SOLVER_VARIANTS = {"cvxopt": "cvxopt_solver_custom_align", "scipy": "scipy"}
ALGORITHM = "PM4Py state-equation A* (alignments.petri_net.algorithm.Variants.VERSION_STATE_EQUATION_A_STAR)"
CANARY_TRACES, CANARY_SEED = 40, 20261007


def _version(distribution):
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def lp_solver_name(settings=None):
    name = (settings or {}).get("lp_solver", "cvxopt")
    if name not in SOLVER_VARIANTS:
        raise ValueError(f"alignment.lp_solver must be one of {sorted(SOLVER_VARIANTS)}")
    return name


@contextmanager
def lp_solver(name):
    """Use exactly this LP solver inside the block; never fall back silently."""
    from pm4py.util.lp import solver as lp

    variant = SOLVER_VARIANTS[name]
    if name == "cvxopt":
        try:
            import cvxopt  # noqa: F401
            import cvxopt.glpk  # noqa: F401  (the solver PM4Py's custom cvxopt variant calls)
        except Exception as exc:  # ImportError, or a hidden module (sys.modules[...] = None)
            raise RuntimeError(
                "cvxopt cannot be imported. The analysis requires cvxopt "
                f"{REQUIRED_VERSIONS['cvxopt']}; there is no silent switch to scipy."
            ) from exc
    if variant not in lp.VERSIONS_APPLY:
        raise RuntimeError(f"PM4Py has no LP-solver variant {variant!r} in this environment")
    old = lp.DEFAULT_LP_SOLVER_VARIANT
    lp.DEFAULT_LP_SOLVER_VARIANT = variant
    try:
        yield variant
    finally:
        lp.DEFAULT_LP_SOLVER_VARIANT = old


def software_stack(settings=None):
    """The environment that determines the selected alignments (recorded in every manifest)."""
    name = lp_solver_name(settings)
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "machine": platform.machine(),
        "pm4py": _version("pm4py"),
        "numpy": _version("numpy"),
        "scipy": _version("scipy"),
        "pandas": _version("pandas"),
        "algorithm": ALGORITHM,
        "lp_solver": {"name": name, "version": _version(name), "pm4py_variant": SOLVER_VARIANTS[name]},
    }


def require_stack(settings=None):
    """Stop before any alignment if PM4Py or the LP solver is not the required version."""
    settings = settings or {}
    required = REQUIRED_VERSIONS
    stack = software_stack(settings)
    problems = []
    if stack["pm4py"] != required["pm4py"]:
        problems.append(f"pm4py {stack['pm4py']} installed, {required['pm4py']} required")
    name = stack["lp_solver"]["name"]
    with lp_solver(name):  # raises if cvxopt cannot be imported
        pass
    if name in required and stack["lp_solver"]["version"] != required[name]:
        problems.append(f"{name} {stack['lp_solver']['version']} installed, {required[name]} required")
    if problems:
        raise RuntimeError("Software environment differs from the required one: " + "; ".join(problems))
    return stack


_CANARY = {}


def selection_canary(net, im, fm, settings):
    """SHA-256 of the alignments selected for fixed synthetic traces over the model alphabet.

    The traces depend only on the model labels and a fixed seed; no event data are used.
    Identical environments give identical hashes; a hash that differs between organizations
    means that the same trace would be explained differently (the aggregator then rejects).
    """
    from .data import Case
    from .diagnosis import compute_alignments, alignment_policy, model_fingerprint

    salt = alignment_policy(settings)
    if salt is None:
        return "not deterministic (pm4py_default policy)"
    key = (model_fingerprint(net, im, fm), salt, lp_solver_name(settings))
    if key not in _CANARY:
        labels = sorted(t.label for t in net.transitions if t.label is not None)
        rng = np.random.default_rng(CANARY_SEED)
        traces = []
        for _ in range(CANARY_TRACES):
            length = int(rng.integers(2, 7))
            traces.append(tuple(labels[int(i)] for i in rng.integers(0, len(labels), size=length)))
        cases = [Case(f"canary{j}", f"canary{j}", "canary", t) for j, t in enumerate(traces)]
        results = compute_alignments(cases, net, im, fm, {**settings, "variant_cache": False})
        payload = [[list(t), r["cost"], r["alignment"]] for t, r in zip(traces, results)]
        _CANARY[key] = hashlib.sha256(
            json.dumps(payload, default=str, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    return _CANARY[key]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
