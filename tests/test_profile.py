"""Federated profile: tests of equal rates, labelling rule, sensitivity outputs and robustness."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency, fisher_exact

from fedexp import protocol
from fedexp.data import Case
from fedexp.diagnosis import signatures
from models import choice_model, table, tables_from_rates


def _profile(tables, **kw):
    return protocol.federated_profile(tables, kw or None).set_index("element").loc["e"]


def test_labelling_rule_on_hand_made_inputs():
    # high in every organization, with spread: systematic + unequal
    r = _profile(tables_from_rates([0.335, 0.422, 0.358, 0.478, 0.484], 1000))
    assert r.label == "systematic" and r.descriptor == "unequal" and r.H.count("|") == 4 and r.L == ""
    # one organization high, the others zero: organization-specific with H = {O1}
    r = _profile(tables_from_rates([0.30, 0, 0, 0], 200))
    assert r.label == "organization-specific" and r.H == "O1" and r.L == "O2|O3|O4"
    assert r.test == "asymptotic"
    # one applicable organization: not assessable
    r = _profile({"O1": table([("e", 100, 100, 30)]), "O2": table([("e", 100, 10, 5)])})
    assert r.label == "not assessable" and r.not_applicable == "O2"
    # all zero: stable
    assert _profile(tables_from_rates([0, 0, 0], 500)).label == "stable"
    # 0.12 / 0.06: the second rate is not low (>= 0.05), so not organization-specific
    r = _profile(tables_from_rates([0.12, 0.06], 5000))
    assert r.label == "moderate" and r.L == "" and r.p_value < 1e-10
    # an organization with 29 exposed cases is not applicable
    t = {
        "O1": table([("e", 300, 300, 90)]),
        "O2": table([("e", 300, 29, 0)]),
        "O3": table([("e", 300, 300, 0)]),
    }
    r = _profile(t)
    assert r.not_applicable == "O2" and r.k_applicable == 2 and r.label == "organization-specific"


def test_boundaries_and_bonferroni_over_assessable_activities_only():
    t = {f"O{i}": table([("e", 1000, 1000, 50), ("f", 1000, 1000, 0), ("g", 1000, 10, 0)]) for i in (1, 2)}
    prof = protocol.federated_profile(t).set_index("element")
    assert prof.loc["e", "label"] == "moderate"  # mu exactly tau_low is moderate
    assert prof.loc["g", "label"] == "not assessable"
    assert (prof.J == 2).all()  # e and f are assessable, g is not


def test_examples_of_the_paper():
    """Figure 1 (J = 2) and the examples of the labelling-rule section (J = 30)."""

    def label(rates, sizes, J):
        tables = {
            f"O{i + 1}": table([("e", n, n, int(round(r * n)))] + [(f"z{j}", n, n, 0) for j in range(J - 1)])
            for i, (r, n) in enumerate(zip(rates, sizes))
        }
        row = protocol.federated_profile(tables).set_index("element").loc["e"]
        return row.label, row.descriptor, round(row.mu, 3), round(row.sigma, 3), row.p_value

    lab, desc, mu, v, p = label([0.30, 0.00], [100, 100], 2)
    assert (lab, mu, v) == ("organization-specific", 0.15, 0.15) and p < 0.001
    lab, desc, mu, v, p = label([0.40, 0.20], [100, 100], 2)
    assert (lab, desc, mu, v, round(p, 3)) == ("systematic", "unequal", 0.30, 0.10, 0.002)
    lab, desc, *_, p = label([0.09, 0.00], [1000, 1000], 30)
    assert (lab, desc) == ("stable", "") and p < 1e-20
    assert label([0.40, 0.06], [1000, 1000], 30)[:2] == ("systematic", "unequal")
    assert label([0.20, 0.08], [2636, 2636], 30)[:2] == ("systematic", "unequal")
    assert label([0.20, 0.08], [459, 4813], 30)[:2] == ("moderate", "")


def test_p_values():
    # Monte Carlo (k >= 3, sparse): seed 7, B = 100,000, reproducible and as specified
    a, m = np.array([3, 0, 1]), np.array([40, 35, 38])
    first, second = protocol.homogeneity_test(a, m), protocol.homogeneity_test(a, m)
    assert first == second and first["test"] == "monte_carlo(100000)"
    mu = a.sum() / m.sum()
    sims = np.random.default_rng(7).multivariate_hypergeometric(m, int(a.sum()), size=100_000)
    stat = ((sims - m * mu) ** 2 / (m * mu * (1 - mu))).sum(axis=1)
    assert first["p"] == (1 + (stat >= first["chi2"] - 1e-9 * max(1.0, first["chi2"])).sum()) / 100_001
    # Fisher (k = 2, sparse) equals scipy
    r = protocol.homogeneity_test([1, 9], [200, 210])
    assert r["test"] == "fisher" and r["p"] == pytest.approx(fisher_exact([[1, 199], [9, 201]]).pvalue, abs=0)
    # asymptotic equals chi2_contingency without continuity correction
    a, m = np.array([30, 45, 60]), np.array([300, 320, 350])
    r = protocol.homogeneity_test(a, m)
    stat, p, df, _ = chi2_contingency(np.c_[a, m - a], correction=False)
    assert r["test"] == "asymptotic" and r["chi2"] == pytest.approx(stat) and r["p"] == pytest.approx(p)
    # mu in {0, 1}: p = 1
    assert protocol.homogeneity_test([0, 0], [50, 50])["p"] == 1.0
    assert protocol.homogeneity_test([50, 40], [50, 40])["p"] == 1.0


def test_pearson_statistic_equals_n_v2_over_mu_one_minus_mu():
    n, a = np.array([300, 120, 80]), np.array([30, 30, 2])
    t = {f"O{i}": table([("e", int(x), int(x), int(y))]) for i, (x, y) in enumerate(zip(n, a))}
    row = protocol.federated_profile(t).set_index("element").loc["e"]
    stat = chi2_contingency(np.c_[a, n - a], correction=False)[0]
    assert row.chi2 == pytest.approx(stat)
    assert row.chi2 == pytest.approx(n.sum() * row.sigma**2 / (row.mu * (1 - row.mu)))


def test_profile_from_local_tables_equals_pooled_case_level_counts():
    net, im, fm = choice_model()
    a = [
        Case(f"a{i}", f"a{i}", "a", t)
        for i, t in enumerate(
            [("inc", "S", "end"), ("S", "inc", "end"), ("inc", "S", "S", "end"), ("inc", "B", "end")]
        )
    ]
    b = [
        Case(f"b{i}", f"b{i}", "b", t)
        for i, t in enumerate([("inc", "B", "end"), ("inc", "end", "S"), ("end", "inc", "S")])
    ]
    ta, ra, _ = signatures(a, net, im, fm, {})
    tb, rb, _ = signatures(b, net, im, fm, {})
    pooled, _, _ = signatures(a + b, net, im, fm, {}, reuse=ra + rb)
    rows = protocol.identity_check({"a": ta, "b": tb}, pooled)
    assert max(r["max_abs_delta"] for r in rows) <= 1e-12


def test_missing_or_invalid_rows_are_not_read_as_zero():
    with pytest.raises(ValueError):
        protocol.federated_profile({"a": table([("e", 10, 10, 1)]), "b": table([("f", 10, 10, 1)])})
    with pytest.raises(ValueError):
        protocol.federated_profile({"a": table([("e", 10, 5, 6)]), "b": table([("e", 10, 10, 1)])})
    with pytest.raises(ValueError):
        protocol.parameters({"low": 0.1, "high": 0.1})
    with pytest.raises(ValueError):
        protocol.parameters({"low": 0.0, "high": 0.1})


def test_threshold_grid_and_threshold_distance():
    grid, summary = protocol.threshold_grid(tables_from_rates([0.30, 0, 0, 0], 200))
    s = summary.set_index("element").loc["e"]
    assert s.primary == "organization-specific" and s.share_of_grid_with_primary_label == 1.0
    assert s.distance_nearest == pytest.approx(min(0.30 - 0.10, 0.05 - 0.0))
    assert len(grid[grid.grid == "thresholds"]) == 25 and set(grid[grid.grid == "alpha"].alpha) == {
        0.01,
        0.05,
        0.10,
    }


def test_rates_over_all_cases_can_turn_an_exposure_difference_into_a_contrast():
    """Same rate per exposed case (0.20), different exposure (10 % vs 100 % of the cases)."""
    t = {"O1": table([("e", 1000, 100, 20)]), "O2": table([("e", 1000, 1000, 200)])}
    r = protocol.denominator_variant(t).set_index("element").loc["e"]
    assert r.primary == "systematic" and r.all_cases == "organization-specific" and not r.all_cases_agrees


def test_robustness_rule_on_13_hand_made_profiles():
    conditions = (
        ["code/0"]
        + [f"code/{s}" for s in range(1, 5)]
        + [f"source/{s}" for s in range(5)]
        + ["day-code/0", "day-random-501/0", "day-random-502/0"]
    )
    assert len(conditions) == 13

    def profile(overrides):
        base = {
            "E1": ("organization-specific", "O1"),
            "E2": ("systematic", ""),
            "E3": ("systematic", ""),
            "E4": ("organization-specific", "O1|O2"),
            "E5": ("stable", ""),
            "E6": ("moderate", ""),
            "E7": ("stable", ""),
            "E8": ("systematic", ""),
        }
        base.update(overrides)
        return pd.DataFrame([{"element": e, "label": l, "H": h} for e, (l, h) in base.items()])

    profiles = {c: profile({}) for c in conditions}
    profiles["code/3"] = profile(
        {
            "E1": ("organization-specific", "O1|O3"),  # H grows: still robust
            "E3": ("moderate", ""),  # label changes
            "E4": ("organization-specific", "O2"),  # O1 leaves H
            "E5": ("organization-specific", "O4"),
            "E8": ("stable", ""),
        }
    )
    out = protocol.robustness(profiles, "code/0", expected_conditions=13).set_index("element").category
    assert out.to_dict() == {
        "E1": "robust finding",
        "E2": "robust finding",
        "E3": "present, pattern not robust",
        "E4": "present, pattern not robust",
        "E5": "condition-dependent",
        "E6": "no finding",
        "E7": "no finding",
        "E8": "condition-dependent",
    }
    incomplete = {c: c != "source/2" for c in conditions}
    out = protocol.robustness(profiles, "code/0", incomplete).set_index("element").category
    assert "robust finding" not in set(out) and out["E2"].startswith("not robust: incomplete")
    with pytest.raises(ValueError):
        protocol.robustness({c: profiles[c] for c in conditions[:12]}, "code/0", expected_conditions=13)


def test_intervals():
    assert protocol.wilson(5, 10) == pytest.approx((0.2365931, 0.7634069), abs=1e-6)
    assert protocol.clopper_pearson(0, 1000)[1] == pytest.approx(0.0036821, abs=1e-6)
    assert protocol.clopper_pearson(8, 1000)[1] == pytest.approx(0.0157020, abs=1e-6)
