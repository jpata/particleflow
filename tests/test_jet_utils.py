from dataclasses import FrozenInstanceError
import sys
from types import SimpleNamespace

import awkward as ak
import numpy as np
import pytest
import torch

from mlpf.conf import Dataset, JET_CONFIG, JetConfig
from mlpf.jet_utils import get_jet_config, jet_matching_metrics, match_jets
from mlpf.plotting.plot_utils import jet_response_metrics


def make_jets(eta_events, phi_events):
    return ak.zip({"eta": eta_events, "phi": phi_events})


def test_jet_configs_are_immutable_named_records():
    cms = JET_CONFIG[Dataset.CMS.value]
    clic = JET_CONFIG[Dataset.CLIC.value]

    assert isinstance(cms, JetConfig)
    assert set(JET_CONFIG) == {dataset.value for dataset in Dataset}
    assert cms.algorithm == "antikt_algorithm"
    assert cms.p is None
    assert cms.pt_cut == 3.0
    assert clic.algorithm == "ee_genkt_algorithm"
    assert clic.p == -1.0
    assert clic.match_rel_pt == 0.5
    with pytest.raises(FrozenInstanceError):
        cms.radius = 0.8


@pytest.mark.parametrize(
    ("dataset", "expected_algorithm", "expected_arguments", "expected_ptcut"),
    [
        (Dataset.CMS, "antikt", (0.4,), 3.0),
        (Dataset.CLD, "ee_genkt", (0.4, -1.0), 5.0),
    ],
)
def test_get_jet_config_builds_expected_definition(monkeypatch, dataset, expected_algorithm, expected_arguments, expected_ptcut):
    definitions = []

    def jet_definition(algorithm, *arguments):
        definition = (algorithm, arguments)
        definitions.append(definition)
        return definition

    fake_fastjet = SimpleNamespace(
        antikt_algorithm="antikt",
        ee_genkt_algorithm="ee_genkt",
        JetDefinition=jet_definition,
    )
    monkeypatch.setitem(sys.modules, "fastjet", fake_fastjet)

    definition, ptcut, match_dr = get_jet_config(dataset)

    assert definition == (expected_algorithm, expected_arguments)
    assert definitions == [definition]
    assert ptcut == expected_ptcut
    assert match_dr == 0.1


def test_match_jets_is_one_to_one_and_maximizes_angular_matches():
    reference = make_jets([[0.0, 0.08]], [[0.0, 0.0]])
    candidate = make_jets([[0.04, 0.12]], [[0.0, 0.0]])

    reference_indices, candidate_indices = match_jets(reference, candidate, 0.1)

    assert reference_indices == [[0, 1]]
    assert candidate_indices == [[0, 1]]


def test_match_jets_does_not_reuse_a_candidate():
    reference = make_jets([[0.0, 0.05]], [[0.0, 0.0]])
    candidate = make_jets([[0.025]], [[0.0]])

    reference_indices, candidate_indices = match_jets(reference, candidate, 0.1)

    assert len(reference_indices[0]) == 1
    assert candidate_indices == [[0]]


def test_match_jets_wraps_phi_and_handles_empty_events():
    reference = make_jets([[0.0], []], [[np.pi - 0.01], []])
    candidate = make_jets([[0.0], []], [[-np.pi + 0.01], []])

    reference_indices, candidate_indices = match_jets(reference, candidate, 0.1)

    assert reference_indices == [[0], []]
    assert candidate_indices == [[0], []]


def test_jet_matching_metrics_separate_angular_and_response_quality():
    metrics = jet_matching_metrics(
        response_ratios=[1.0, 1.4, 1.6],
        num_reference_jets=4,
        num_candidate_jets=5,
        response_rel_pt_cut=0.5,
    )

    assert metrics["num_reference_jets"] == 4
    assert metrics["num_candidate_jets"] == 5
    assert metrics["num_angular_matches"] == 3
    assert metrics["num_response_qualified_matches"] == 2
    assert metrics["response_rel_pt_cut"] == 0.5
    assert metrics["angular_recall"] == pytest.approx(3 / 4)
    assert metrics["angular_precision"] == pytest.approx(3 / 5)
    assert metrics["angular_f1"] == pytest.approx(6 / 9)
    assert metrics["angular_fake_rate"] == pytest.approx(2 / 5)
    assert metrics["response_qualified_recall"] == pytest.approx(2 / 4)
    assert metrics["response_qualified_precision"] == pytest.approx(2 / 5)
    assert metrics["response_qualified_f1"] == pytest.approx(4 / 9)
    assert metrics["match_frac"] == metrics["angular_recall"]


def test_jet_matching_metrics_reject_invalid_counts_and_cuts():
    with pytest.raises(ValueError, match="cannot exceed"):
        jet_matching_metrics([1.0, 1.0], 1, 2)
    with pytest.raises(ValueError, match="must be positive"):
        jet_matching_metrics([], 0, 0, response_rel_pt_cut=0)


def test_jet_response_metrics_uses_both_collection_denominators():
    yvals = {
        "jet_ratio_target_to_pred_pt": np.asarray([1.0, 1.6]),
        "jets_target_pt": ak.Array([[10.0, 20.0, 30.0]]),
        "jets_pred_pt": ak.Array([[10.0, 32.0, 8.0, 6.0]]),
    }

    metrics = jet_response_metrics(yvals, "target", "pred", response_rel_pt_cut=0.5)

    assert metrics["med"] == pytest.approx(1.3)
    assert metrics["iqr"] == pytest.approx(0.3)
    assert metrics["angular_recall"] == pytest.approx(2 / 3)
    assert metrics["angular_fake_rate"] == pytest.approx(2 / 4)
    assert metrics["response_qualified_recall"] == pytest.approx(1 / 3)
    assert metrics["response_qualified_precision"] == pytest.approx(1 / 4)


@pytest.mark.parametrize("include_full_truth", [True, False])
def test_inference_logs_shared_truth_jet_denominator(tmp_path, monkeypatch, include_full_truth):
    from mlpf.conf import OutputMode
    from mlpf.model import inference
    from mlpf.model.PFDataset import PFBatch
    from mlpf.model.training import _jet_validation_scalars
    from mlpf.model.utils import unpack_target

    # One predicted jet, plus an unpredicted photon far from the charged target.
    physical = torch.zeros(1, 2, 14)
    physical[0, :, 0] = torch.tensor([1, 3])
    physical[0, :, 2] = torch.tensor([20.0, 10.0])
    physical[0, :, 3] = torch.tensor([0.2, 0.3])
    physical[0, :, 6] = physical[0, :, 2] * physical[0, :, 3].cosh()
    physical[0, 0, 5] = physical[0, 1, 4] = 1.0
    predictions = unpack_target(physical[:, :1], None)
    view = physical[:, :1].clone()
    view[..., [2, 6]] = view[..., [2, 6]].log()
    batch = PFBatch(
        X=torch.ones(1, 1, 15),
        ytarget_set=view,
        ytarget_particles=physical if include_full_truth else None,
        ycand=torch.zeros_like(view),
        genmet=torch.zeros(1),
        genjets=torch.zeros(1, 0, 4),
    )
    model = SimpleNamespace(output_mode=OutputMode.SET, predict_particles=lambda *args, **kwargs: predictions)
    sample = "maia_edm_ttbar_full" if include_full_truth else "maia_edm_ttbar_hits"
    (tmp_path / "preds" / sample).mkdir(parents=True)
    ds = Dataset.MAIA
    inference.predict_one_batch(None, model, 0, batch, "cpu", *get_jet_config(ds), tmp_path, "", sample)

    monkeypatch.setattr(inference, "plot_num_elements", lambda *a, **k: None)
    monkeypatch.setattr(inference, "plot_jets", lambda *a, **k: None)
    monkeypatch.setattr(
        inference,
        "plot_jet_ratio",
        lambda yvals, **k: {"jet_ratio_target_to_pred_pt": jet_response_metrics(yvals, "target", "pred")},
    )
    metrics = _jet_validation_scalars(inference.make_plots(tmp_path, sample, ds), sample)
    assert metrics[f"step/{sample}/jet_ratio/jet_ratio_target_to_pred_pt/angular_recall"] == 1.0
    if include_full_truth:
        shared = f"validation/shared_truth/sample/{sample}/jet"
        assert metrics[f"{shared}/num_reference_jets"] == 2
        assert metrics[f"{shared}/angular_recall"] == 0.5
        assert metrics[f"{shared}/response_qualified_f1"] == pytest.approx(2 / 3)
        assert metrics[f"{shared}/med"] == pytest.approx(1.0)
        assert metrics[f"validation/view_truth/sample/{sample}/jet/num_reference_jets"] == 1
    else:
        assert not any("shared_truth" in tag or "view_truth" in tag for tag in metrics)
