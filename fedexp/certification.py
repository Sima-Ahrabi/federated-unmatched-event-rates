"""Certification of activity-edit pairs for the controlled BPI 2012 experiments.

Only reference cases (not evaluation cases) are used.  For each of the 17 activities
and three edits (move the first event to the end, delete it, duplicate it), a pair
is certified if the edit changes at least 100 of the 1,000 sample cases, at least
95 % of the changed cases stop fitting, and in at least 99 % of these non-fitting
cases the target has the indicator the edit should produce and no other activity has
a deviation, under each selection seed 0-4.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from .data import Case, mutate, OPERATOR_INDICATOR

SALTS = (0, 1, 2, 3, 4)
OPERATORS = ("move_first_to_end", "delete_first", "duplicate_first")


def clean_reference_sample(train_cases, oracle, max_cases=1000):
    """A deterministic sample of perfectly fitting reference cases.

    At most 3 x max_cases cases are aligned (random order with seed 11); the first
    max_cases fitting cases are returned.
    """
    order = np.random.default_rng(11).permutation(len(train_cases))[: 3 * max_cases]
    sample = [train_cases[int(i)] for i in order]
    oracle.prime([c.events for c in sample])
    return [c for c in sample if oracle(c.events)][:max_cases]


def flagged(cell, counts=False):
    if not isinstance(cell, str) or not cell:
        return set()
    return {s.rsplit(":", 1)[0] if counts else s for s in cell.split("|")}


def attribution_isolated(details, target, designed_indicator):
    """The target receives the designed indicator and NO other label gets any log/model move."""
    result = []
    for r in details.itertuples(index=False):
        om = flagged(r.omission)
        vi = flagged(r.violation)
        un = flagged(r.unmatched, counts=True)
        # 'violation' is a subset of the log moves; both are considered.
        matches = {"violation": un, "omission": om, "unmatched": un}[designed_indicator]
        others = (om | un | vi) - {target}
        result.append(target in matches and not others)
    return result


def attribution_categories(details, target, designed_indicator):
    """Three mutually exclusive categories for non-fitting edited cases.

    'attributable' = designed indicator at target and no other visible move;
    'mixed' = designed indicator at target plus some other visible log/model move;
    'displaced' = target lacks the designed indicator (a different explanation).
    'absorbed' is accounted separately using optimal costs, not selected alignments.
    """
    isolated = attribution_isolated(details, target, designed_indicator)
    categories = []
    for row, is_iso in zip(details.itertuples(index=False), isolated):
        if is_iso:
            categories.append("attributable")
        else:
            target_marks = (
                flagged(row.omission)
                if designed_indicator == "omission"
                else flagged(row.unmatched, counts=True)
            )
            categories.append("mixed" if target in target_marks else "displaced")
    return categories


def certify_pairs(reference_sample, net, im, fm, settings, labels=None, salts=SALTS):
    """Certification table: 51 pairs (17 activities x 3 edits), selection seeds 0-4.

    The sample must consist of exactly 1000 fitting reference cases.  The selected
    alignments can differ with the seed, but fitting is determined by the optimal cost.
    """
    from .diagnosis import FitOracle, signatures, validate_model

    if tuple(salts) != SALTS:
        raise ValueError("Certification uses exactly the selection seeds 0,1,2,3,4")
    if len(reference_sample) != 1000 or len({c.uid for c in reference_sample}) != 1000:
        raise ValueError("Certification requires 1000 distinct reference cases")
    labels = tuple(sorted(labels or validate_model(net, im, fm)))
    if len(labels) != 17:
        raise ValueError("BPI 2012 A/O certification requires exactly 17 visible activities")
    oracle = FitOracle(net, im, fm, settings)
    oracle.prime([c.events for c in reference_sample])
    if any(not oracle(c.events) for c in reference_sample):
        raise ValueError("Certification sample includes a non-fitting case")
    rows = []
    for target in labels:
        for op in OPERATORS:
            changed = [(c, mutate(c.events, target, op)) for c in reference_sample]
            changed = [(c, ch) for c, ch in changed if ch != c.events]
            oracle.prime([ch for c, ch in changed])
            nonfit = [Case(c.uid, c.original_id, c.organization, ch) for c, ch in changed if not oracle(ch)]
            row = {
                "target": target,
                "operator": op,
                "designed_indicator": OPERATOR_INDICATOR[op],
                "sample_cases": len(reference_sample),
                "edited": len(changed),
                "nonfitting": len(nonfit),
                "absorbed": len(changed) - len(nonfit),
                "visible_share": len(nonfit) / len(changed) if changed else 0.0,
                "eligible_share": len(nonfit) / len(reference_sample),
                "certified": False,
            }
            for s in salts:
                if nonfit:
                    _, _, _, details = signatures(nonfit, net, im, fm, settings, salt=s, details=True)
                    classifications = attribution_categories(details, target, OPERATOR_INDICATOR[op])
                    summary = {
                        name: classifications.count(name) for name in ("attributable", "mixed", "displaced")
                    }
                    if sum(summary.values()) != len(nonfit):
                        raise RuntimeError("The classification did not cover all non-fitting cases")
                    row[f"attribution_salt_{s}"] = summary["attributable"] / len(nonfit)
                    row[f"attributed_cases_salt_{s}"] = summary["attributable"]
                    for name, ncount in summary.items():
                        row[f"{name}_salt_{s}"] = ncount
                    row[f"absorbed_salt_{s}"] = row["absorbed"]
                else:
                    row[f"attribution_salt_{s}"] = float("nan")
                    row[f"attributed_cases_salt_{s}"] = 0
                    for name in ("attributable", "mixed", "displaced"):
                        row[f"{name}_salt_{s}"] = 0
                    row[f"absorbed_salt_{s}"] = row["absorbed"]
            row["certified"] = (
                row["edited"] >= 100
                and row["visible_share"] >= 0.95
                and all(row[f"attribution_salt_{s}"] >= 0.99 for s in salts)
            )
            row["screening_category"] = (
                "certified"
                if row["certified"]
                else (
                    "not_applicable"
                    if not changed
                    else (
                        "absorbed"
                        if not nonfit
                        else (
                            "insufficient_sample"
                            if len(changed) < 100
                            else (
                                "low_visibility"
                                if row["visible_share"] < 0.95
                                else "not_isolated_under_every_salt"
                            )
                        )
                    )
                )
            )
            rows.append(row)
    return pd.DataFrame(rows)
