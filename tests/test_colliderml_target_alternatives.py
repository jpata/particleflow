import numpy as np

from scripts.studies.colliderml_target_alternatives import angular_grid, local_split


def test_local_split_prevents_transitive_bridging_and_preserves_p4():
    eta = np.array([0.0, 0.09, 0.18])
    phi = np.zeros(3)
    energy = np.array([10.0, 9.0, 8.0])
    vectors = np.column_stack(
        [energy / np.cosh(eta), np.zeros(3), energy * np.tanh(eta), energy]
    )
    split = local_split(vectors, np.zeros(3, dtype=int), eta, phi, energy, 0.1)
    assert len(split) == 2
    np.testing.assert_allclose(split.sum(axis=0), vectors.sum(axis=0))


def test_local_split_wraps_phi_and_does_not_restore_dropped_sources():
    eta = np.zeros(3)
    phi = np.array([np.pi - 0.01, -np.pi + 0.01, 0])
    energy = np.array([10.0, 10.0, 10.0])
    vectors = np.column_stack(
        [energy * np.cos(phi), energy * np.sin(phi), np.zeros(3), energy]
    )
    split = local_split(vectors, np.array([0, 0, -1]), eta, phi, energy, 0.1)
    assert len(split) == 1
    np.testing.assert_allclose(split.sum(axis=0), vectors[:2].sum(axis=0))


def test_flow_cells_keep_energy_and_momentum_without_massless_projection():
    eta = np.array([0.01, 0.02, 1.0])
    phi = np.array([0.01, 0.02, 2.0])
    energy = np.array([10.0, 11.0, 12.0])
    pt = energy / np.cosh(eta)
    vectors = np.column_stack(
        [pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta), energy]
    )
    cells = angular_grid(vectors, eta, phi)
    assert len(cells) == 2
    np.testing.assert_allclose(cells.sum(axis=0), vectors.sum(axis=0))
    assert np.any(cells[:, 3] ** 2 - np.sum(cells[:, :3] ** 2, axis=1) > 1e-6)
