"""Causal decomposition checks, including selection loss and jet migration."""

import numpy as np
import pandas as pd
import pytest

from scripts.studies.colliderml_jet_spread_causes import cluster, flow_terms
from scripts.studies.plot_colliderml_jet_spread_causes import split_truthjet_control


def test_cluster_membership_preserves_original_atom_indices():
    atoms = np.array(
        [[100.0, 0, 0, 100], [5.0, 0, 0, 5], [0, 20.0, 0, 20], [0, 0, 0, 0]]
    )
    jets, owners = cluster(atoms)
    np.testing.assert_allclose(jets[:, 0], [105, 20])
    np.testing.assert_array_equal(owners, [0, 0, 1, -1])


def test_visibility_loss_and_cross_jet_inflow_reproduce_vector_and_scalar_response():
    atoms = np.array([[100.0, 0, 0, 100], [5.0, 0, 0, 5], [0, 20.0, 0, 20]])
    reference, owners = cluster(atoms)
    target, _ = cluster(np.array([[100.0, 20.0, 0, 120]]))
    response = target[0, 0] / reference[0, 0]
    matched = pd.DataFrame(
        [
            dict(
                matched=True,
                truth_jet=0,
                target_jet=0,
                truth_pt=105.0,
                truth_eta=0.0,
                response=response,
            )
        ]
    )
    result = flow_terms(
        atoms,
        reference,
        owners,
        np.array([True, False, True]),
        np.array([True, False, True]),
        np.array([0, -1, 0]),
        target,
        matched,
        np.zeros(3),
    ).iloc[0]
    assert result.visibility_parallel == pytest.approx(5 / 105)
    assert (
        result.allocation_parallel
        == result.outflow_parallel
        == result.inflow_parallel
        == 0
    )
    assert result.axis_term > 0
    assert response - 1 == pytest.approx(-result.visibility_parallel + result.axis_term)
    assert result.shared_completeness == pytest.approx(100 / 105)
    assert result.shared_purity == pytest.approx(100 / 120)


def test_identity_control_has_no_migration_or_loss():
    atoms = np.array([[100.0, 0, 0, 100], [5.0, 0, 0, 5], [0, 20.0, 0, 20]])
    reference, owners = cluster(atoms)
    matched = pd.DataFrame(
        [
            dict(
                matched=True,
                truth_jet=0,
                target_jet=0,
                truth_pt=105.0,
                truth_eta=0.0,
                response=1.0,
            )
        ]
    )
    result = flow_terms(
        atoms,
        reference,
        owners,
        np.ones(3, dtype=bool),
        np.ones(3, dtype=bool),
        owners,
        reference,
        matched,
        np.zeros(3),
    ).iloc[0]
    assert (
        result.visibility_parallel
        == result.allocation_parallel
        == result.outflow_parallel
        == result.inflow_parallel
        == result.axis_term
        == 0
    )
    assert result.shared_completeness == result.shared_purity == 1


def test_oracle_split_preserves_represented_four_momentum_without_restoring_drops():
    atoms = np.array(
        [
            [100.0, 0, 0, 100],
            [5.0, 0, 0, 5],
            [0, 20.0, 0, 20],
            [0, 1.0, 0, 1],
            [-7.0, 0, 0, 7],
        ]
    )
    split = split_truthjet_control(
        atoms, np.array([0, 0, 0, 0, -1]), np.array([0, 0, 1, -1, 2])
    )
    assert len(split) == 3  # one target per truth jet, plus the soft atom
    np.testing.assert_allclose(split.sum(axis=0), atoms[:4].sum(axis=0))
