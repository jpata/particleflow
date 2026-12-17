"""MET sign, direction and original-host merge-lineage checks."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from scripts.studies.colliderml_merge_met import infer_merges, met_metrics


def test_equal_met_magnitudes_can_hide_a_large_vector_error():
    result = met_metrics([30, 40], [0, 50])
    assert result["delta_met"] == 0
    assert result["vector_error"] == pytest.approx(np.sqrt(1000))
    assert result["parallel_residual"] == -10
    assert result["perpendicular_residual"] == -30
    assert result["magnitude_response"] == 1
    assert result["parallel_response"] == pytest.approx(0.8)


def test_low_truth_met_does_not_produce_unstable_response_ratios():
    result = met_metrics([1, 2], [0, 0])
    assert result["vector_error"] == pytest.approx(np.sqrt(5))
    assert np.isnan(result["magnitude_response"])
    assert np.isnan(result["parallel_response"])
    assert np.isnan(result["delta_phi"])


def test_merge_host_ties_use_lowest_cluster_index_and_zero_deposit_drops():
    assignment = np.array([[-1, 0], [-1, 1], [-1, -1], [-1, -1], [-1, -1]])
    deposit = csr_matrix(np.array([[3.0, 0], [0, 3], [1, 1], [0, 2], [0, 0]]))
    hosts, sources = infer_merges(assignment, deposit)
    np.testing.assert_array_equal(hosts, [0, 1])
    np.testing.assert_array_equal(sources, [2, 3])


def test_unowned_largest_cluster_drops_without_searching_for_an_alternate():
    assignment = np.array([[-1, 0], [-1, -1]])
    hosts, sources = infer_merges(assignment, csr_matrix(np.array([[3.0, 0], [1, 2]])))
    assert not len(hosts)
    assert not len(sources)
