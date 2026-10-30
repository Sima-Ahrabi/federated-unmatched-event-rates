"""The pairwise Welch baseline (additional_checks/pairwise_baseline.py)."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from pairwise_baseline import pairwise_tests, welch_binary


def zeros_and_ones(a, n):
    return np.array([1] * a + [0] * (n - a), dtype=float)


@pytest.mark.parametrize("a1,n1,a2,n2", [(13, 123, 2, 220), (66, 552, 3, 330), (0, 40, 5, 50), (30, 100, 20, 100)])
def test_welch_from_counts_equals_the_t_test_on_the_cases(a1, n1, a2, n2):
    x, y = zeros_and_ones(a1, n1), zeros_and_ones(a2, n2)
    diff, d, t, df, p = welch_binary(a1, n1, a2, n2)
    ref = stats.ttest_ind(x, y, equal_var=False)
    assert t == pytest.approx(ref.statistic, rel=1e-12) and p == pytest.approx(ref.pvalue, rel=1e-9)
    assert diff == pytest.approx(x.mean() - y.mean())
    sp = math.sqrt(((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (n1 + n2 - 2))
    assert d == pytest.approx((x.mean() - y.mean()) / sp)


def test_constant_groups():
    assert welch_binary(0, 50, 0, 80)[4] == 1.0  # both rates 0: no difference
    assert welch_binary(0, 50, 0, 80)[1] == 0.0
    assert welch_binary(50, 50, 0, 80)[4] == 0.0  # 1 versus 0


def _table(rows):
    return pd.DataFrame(
        [{"element": e, "executed_cases": n, "log_move_cases": a} for e, n, a in rows]
    )


def test_bonferroni_over_all_tests_and_minimum_exposure():
    tables = {
        "O1": _table([("e", 100, 30), ("f", 100, 1)]),
        "O2": _table([("e", 100, 0), ("f", 20, 0)]),  # f: 20 exposed cases, below m_min = 30
        "O3": _table([("e", 100, 1), ("f", 100, 2)]),
    }
    pairs = pairwise_tests(tables)
    # e: 3 pairs; f: only O1-O3 (O2 has too few exposed cases) -> 4 tests in the run
    assert len(pairs) == 4 and set(pairs.tests_in_run) == {4}
    assert pairs.alpha_bonferroni.iloc[0] == pytest.approx(0.05 / 4)
    e = pairs[pairs.element == "e"].set_index(["organization_1", "organization_2"])
    assert e.loc[("O1", "O2"), "pair_type"] == "high-low" and bool(e.loc[("O1", "O2"), "significant_bonferroni"])
    assert not bool(e.loc[("O2", "O3"), "significant_bonferroni"])
