"""The labelling rule used by the BPI 2015 random-assignment check equals fedexp.protocol."""

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from assignment_rule import counts, homogeneity, profile
from fedexp import protocol


def test_counts_and_tests_on_small_inputs():
    X = np.array([[1, 1], [1, 0], [1, 1], [1, 1], [1, 0]], bool)
    Lam = np.array([[1, 0], [0, 0], [0, 1], [0, 0], [0, 0]], bool)
    m, a = counts(np.array([0, 1, 0, 1, 0]), 2, X, Lam)
    assert m.tolist() == [[3, 2], [2, 1]] and a.tolist() == [[1, 1], [0, 0]]
    assert abs(homogeneity([1, 0], [10, 10], seed=7)[0] - fisher_exact([[1, 9], [0, 10]])[1]) < 1e-12
    assert homogeneity([0, 0], [10, 10], seed=7)[0] == 1
    p = profile(np.array([[100], [100]]), np.array([[40], [0]]), shortcut=True)
    assert p.label.iloc[0] == "organization-specific" and bool(p.HL.iloc[0])
    assert profile(np.array([[100], [100]]), np.array([[9], [8]]), shortcut=True).label.iloc[0] == "moderate"
    assert (
        abs(profile(np.array([[100], [300]]), np.array([[0], [90]]), shortcut=True).mu.iloc[0] - 0.225)
        < 1e-12
    )


def test_same_labels_as_fedexp_protocol_on_random_tables():
    rng = np.random.default_rng(3)
    for _ in range(60):
        k, E = int(rng.integers(2, 6)), 6
        m = rng.integers(0, 400, size=(k, E))
        rates = rng.choice([0, 0.01, 0.04, 0.06, 0.09, 0.12, 0.3], size=(k, E))
        a = np.minimum(m, rng.binomial(m, rates))
        tables = {
            f"O{i}": pd.DataFrame(
                [
                    {
                        "element": f"e{e}",
                        "n_cases": 400,
                        "executed_cases": int(m[i, e]),
                        "log_move_cases": int(a[i, e]),
                        "violation_count": int(a[i, e]),
                        "unmatched_count": int(a[i, e]),
                        "required_cases": int(m[i, e]),
                        "omission_count": 0,
                    }
                    for e in range(E)
                ]
            )
            for i in range(k)
        }
        expected = protocol.federated_profile(tables)
        got = profile(m, a, shortcut=False)
        assert got.label.tolist() == expected.label.tolist()
        assert got.unequal.tolist() == (expected.descriptor == "unequal").tolist()
        shortcut = profile(m, a, shortcut=True)
        assert shortcut.label.tolist() == expected.label.tolist()
