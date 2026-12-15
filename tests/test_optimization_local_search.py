import numpy as np
import pytest

from kaiwu.torch_plugin.optimization.qubo import _solve_ising_local_search


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_local_search_rejects_non_finite_ising_coefficients(value):
    matrix = np.zeros((2, 2), dtype=float)
    matrix[0, 1] = value

    with pytest.raises(ValueError, match="finite"):
        _solve_ising_local_search(matrix, initial_binary=np.array([0]))
