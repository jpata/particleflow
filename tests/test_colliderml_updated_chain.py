"""Checks on the new audit's event-vector diagnostics and serialized rows."""

import numpy as np
import pytest

from scripts.studies.colliderml_updated_chain import met_row, rows_p4


def test_met_conservation_is_independent_of_grouping():
    particles = np.array(
        [[10.0, 2.0, 3.0, 12.0], [-4.0, 6.0, 1.0, 9.0], [1.0, -5.0, 0.0, 6.0]]
    )
    grouped = np.array([particles[:2].sum(axis=0), particles[2]])
    row = met_row(grouped, particles)
    assert row["response"] == pytest.approx(1)
    assert row["vector_error"] == 0
    assert row["parallel_error"] == row["perpendicular_error"] == 0


def test_met_magnitude_can_hide_a_vector_error():
    row = met_row(
        np.array([[0.0, 10.0, 0.0, 10.0]]), np.array([[10.0, 0.0, 0.0, 10.0]])
    )
    assert row["response"] == 1
    assert row["delta_met"] == 0
    assert row["vector_error"] == pytest.approx(np.sqrt(200))


def test_met_ratio_is_undefined_for_zero_reference():
    row = met_row(np.array([[3.0, 4.0, 0.0, 5.0]]), np.zeros((0, 4)))
    assert np.isnan(row["response"])
    assert row["vector_error"] == row["target_met"] == 5


def test_target_row_decoder_preserves_mass_and_direction():
    row = np.zeros((1, 14), dtype=np.float32)
    row[0, [2, 3, 4, 5, 6]] = [10, 1, 0.6, 0.8, 20]
    px, py, pz, energy = rows_p4(row)[0]
    assert px == pytest.approx(8)
    assert py == pytest.approx(6)
    assert pz == pytest.approx(10 * np.sinh(1))
    assert energy == 20
    assert energy**2 - px**2 - py**2 - pz**2 > 0
