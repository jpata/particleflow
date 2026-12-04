import json

import pytest

from long_run import train_command, verify_fixed_history
from validation_report import (
    JET_METRICS,
    SAMPLES,
    build_figure,
    jet_key,
    latest_metrics,
    read_history,
    render_charts,
    write_kfp_metrics,
    write_report,
)


def test_latest_scalars_follow_numeric_step_order_and_ignore_missing_values(tmp_path):
    row = {
        "train": {"Total": 3.0},
        "valid": {
            "Total": 4.0,
            "metrics/particle/matching/f1": 0.0,
            "metrics/particle/matching/purity": float("nan"),
        },
        jet_key("cld_edm_qq_pf", "med"): 0.93,
    }
    (tmp_path / "step_10.json").write_text(json.dumps(row))
    (tmp_path / "step_2.json").write_text(json.dumps(row))
    (tmp_path / "step_unused.json").write_text("{}")
    history = read_history(tmp_path)
    assert [step for step, _ in history] == [2, 10]
    metrics = latest_metrics(history)
    assert metrics["validation_step"] == 10
    assert metrics["validation_loss"] == 4.0
    assert metrics["validation_particle_f1"] == 0.0
    assert metrics["test_qq_jet_pt_ratio_median"] == 0.93
    assert "validation_particle_purity" not in metrics


def test_single_step_generates_html_and_kubeflow_metrics(tmp_path):
    (tmp_path / "step_2.json").write_text(
        json.dumps({"train": {"Total": 3.0}, "valid": {"Total": 4.0}})
    )
    html = tmp_path / "validation.html"
    metrics_file = tmp_path / "metrics.json"
    metrics = write_report(tmp_path, html, metrics_file)
    assert "1 validation check" in html.read_text()
    assert "data:image/png;base64," in html.read_text()
    assert metrics == json.loads(metrics_file.read_text())

    output = tmp_path / "kfp_outputs" / "output_metadata.json"
    port = {
        "name": "validation_metrics",
        "uri": "minio://mlpipeline/validation_metrics",
    }
    write_kfp_metrics(
        {
            "outputs": {
                "outputFile": str(output),
                "artifacts": {"validation_metrics": {"artifacts": [port]}},
            }
        },
        metrics,
    )
    assert json.loads(output.read_text()) == {
        "artifacts": {
            "validation_metrics": {"artifacts": [{**port, "metadata": metrics}]}
        }
    }


def test_response_is_missing_when_no_jets_match_but_zero_f1_is_retained():
    sample = "cld_edm_qq_pf"
    row = {"train": {"Total": 3.0}, "valid": {"Total": 4.0}}
    row.update({jet_key(sample, key): 0 for _, key in JET_METRICS})
    history = [(2000, row)]
    metrics = latest_metrics(history)
    assert "test_qq_jet_pt_ratio_median" not in metrics
    assert "test_qq_jet_pt_ratio_iqr" not in metrics
    assert metrics["test_qq_jet_response_qualified_f1"] == 0
    assert metrics["test_qq_jet_angular_matches"] == 0
    assert (
        len(build_figure(history).axes[2].get_lines()) == 1
    )  # Unit-response reference only.


def test_report_ignores_global_inference_plot_style():
    from matplotlib import rc_context

    history = [(2000, {"train": {"Total": 3.0}, "valid": {"Total": 4.0}})]
    default_chart = render_charts(history)
    with rc_context({"font.size": 30, "axes.titlesize": 45, "xtick.top": True}):
        assert render_charts(history) == default_chart


def test_shared_step_axis_when_only_final_checkpoint_has_jet_metrics():
    steps = [2000, 4000, 6000, 8000, 10000]
    history = [
        (step, {"train": {"Total": 3.0}, "valid": {"Total": 4.0}}) for step in steps
    ]
    history[-1][1][jet_key("cld_edm_qq_pf", "med")] = 0.99
    fig = build_figure(history)
    for axis in fig.axes:
        assert axis.get_xlim() == (0, 10000)
        assert list(axis.get_xticks()) == [0, *steps]
    response = fig.axes[2].get_lines()[0]
    assert list(response.get_xdata()) == steps
    assert all(value != value for value in response.get_ydata()[:-1])
    assert response.get_ydata()[-1] == 0.99
    assert all(
        ax.get_xlim() == (0, 10000)
        for ax in build_figure(history[:1], max_step=10000).axes
    )


@pytest.mark.parametrize(
    "seconds,trial,expected",
    [(None, False, "all"), (60, False, "final"), (15, True, "disabled")],
)
def test_training_only_evaluates_jets_every_validation_for_fixed_mode(
    tmp_path, seconds, trial, expected
):
    command = train_command(
        tmp_path, "1", tmp_path, 128, 10000, seconds, 2000, trial=trial
    )
    assert command[command.index("--validation_test_mode") + 1] == expected
    assert command[command.index("--val_freq") + 1] == "2000"


def test_fixed_history_requires_all_expected_steps_and_jet_metrics():
    empty_matches = {
        jet_key(sample, key): float("nan") if key in ("med", "iqr") else 0
        for sample in SAMPLES.values()
        for _, key in JET_METRICS
    }
    history = [(step, empty_matches) for step in (2000, 4000, 6000, 8000, 10000)]
    verify_fixed_history(history, 10000, 2000)
    with pytest.raises(RuntimeError, match="Expected validation at steps"):
        verify_fixed_history(history[1:], 10000, 2000)
    with pytest.raises(
        RuntimeError, match="Step 2000 is missing jet evaluation metrics"
    ):
        verify_fixed_history([(2000, {}), *history[1:]], 10000, 2000)
