"""Physics bookkeeping and denominator checks for the paired jet study."""

import numpy as np
import pytest

from scripts.studies.colliderml_merge_jet_response import jets, reconstruct_targets, response_rows


def test_reconstruction_accumulates_sources_and_preserves_hardscatter_components():
    original = np.array([[10.0, 0, 0, 10], [2.0, 0, 0, 2], [0, 3.0, 0, 3], [-1.0, 0, 0, 1]])
    target, hs, rejected = reconstruct_targets(
        original, np.array([0]), np.array([0, 0, 0]), np.array([1, 2, 3]), np.array([True, True, False]), np.array([1.0, 0, 1, 0])
    )
    np.testing.assert_allclose(target, [[12, 3, 0, 15]])
    np.testing.assert_allclose(hs, [[2, 0, 0, 2]])
    np.testing.assert_allclose(rejected, [[-1, 0, 0, 1]])
    assert target[:, 3].sum() + rejected[:, 3].sum() == original[:, 3].sum()


def test_never_merge_keeps_hosts_without_promoting_unassigned_particles():
    original = np.array([[10.0, 0, 0, 10], [2.0, 0, 0, 2]])
    target, _, rejected = reconstruct_targets(original, np.array([0]), np.array([0]), np.array([1]), np.array([False]), np.zeros(2))
    np.testing.assert_array_equal(target, original[:1])
    np.testing.assert_array_equal(rejected, original[1:])


def test_jet_four_vector_addition_and_radius():
    result = jets(np.array([[10.0, 0, 0, 10], [5.0, 0, 0, 5], [-6.0, 0, 0, 6]]))
    np.testing.assert_allclose(result[:, 0], [15, 6])
    assert result[0, 3] == pytest.approx(15)


def test_unmatched_truth_jets_remain_in_efficiency_denominator():
    reference = jets(np.array([[40.0, 0, 0, 40], [-30.0, 0, 0, 30]]))
    candidate = jets(np.array([[20.0, 0, 0, 20]]))
    rows = response_rows(reference, candidate, 0.1)
    assert len(rows) == 2
    assert rows.matched.sum() == 1
    assert rows.loc[rows.matched, "response"].iloc[0] == pytest.approx(0.5)
    assert rows.loc[~rows.matched, "response"].isna().all()


def test_empty_target_collection_does_not_remove_reference_rows():
    reference = jets(np.array([[40.0, 0, 0, 40]]))
    rows = response_rows(reference, jets(np.empty((0, 4))), 0.1)
    assert len(rows) == 1
    assert not rows.matched.any()
