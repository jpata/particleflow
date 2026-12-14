"""Numerical definitions used by the ColliderML merge-gate study."""

import numpy as np
import pytest

from scripts.studies.compare_colliderml_merge_gates import overlap_coefficient


def test_overlap_is_independent_of_absolute_deposited_energy():
    overlap, support = overlap_coefficient(np.array([1, 2]), np.array([1.0, 3.0]), np.array([1, 2]), np.array([10.0, 30.0]))
    assert overlap == pytest.approx(1)
    assert support == pytest.approx(1)


def test_disjoint_cells_have_no_overlap_even_if_they_share_a_cluster():
    assert overlap_coefficient(np.array([1, 2]), np.array([1.0, 3.0]), np.array([3, 4]), np.array([1.0, 3.0])) == (0, 0)


def test_shared_support_distinguishes_different_energy_shapes():
    overlap, support = overlap_coefficient(np.array([1, 2]), np.array([9.0, 1.0]), np.array([1, 2]), np.array([1.0, 9.0]))
    assert overlap == pytest.approx(0.2)
    assert support == pytest.approx(1)


def test_overlap_uses_both_particles_normalizations():
    overlap, support = overlap_coefficient(np.array([1, 2]), np.array([1.0, 3.0]), np.array([2, 3]), np.array([1.0, 1.0]))
    assert overlap == pytest.approx(0.5)
    assert support == pytest.approx(0.5)
