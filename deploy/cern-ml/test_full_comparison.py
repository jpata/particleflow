import json
import os
from argparse import Namespace
from copy import deepcopy

import pytest

from full_comparison import (
    MODES,
    SAMPLES,
    TARGET_COUNT,
    check_comparability,
    comparison_figure,
    extract_measurements,
    final_scalars,
    GIB,
    gpu_figure,
    gpu_html,
    latest_checkpoint,
    read_gpu_measurements,
    scoped_checkpoint_directory,
    summarize_gpu,
    train_command,
)
from validation_report import JET_METRICS, PARTICLE, jet_key


@pytest.mark.parametrize("mode", MODES)
def test_training_uses_one_model_with_the_selected_full_views(tmp_path, mode):
    args = Namespace(
        mode=mode,
        batch_size=2,
        steps=10000,
        validation_interval=2000,
        validation_events=32,
        test_events=32,
    )
    cmd = train_command(args, tmp_path, tmp_path)
    expected = {
        "--model-name": "pyg-cld-hits-heptv2-set-v1",
        "--data_config": "1",
        "--num_steps": "10000",
        "--val_freq": "2000",
        "--validation_test_mode": "all",
        "--full_elements": json.dumps(MODES[mode][0]),
    }
    assert {key: cmd[cmd.index(key) + 1] for key in expected} == expected


def measurements():
    row = {"valid": {"Total": 5.0, PARTICLE + "f1": 0.6, TARGET_COUNT: 20.0}}
    for sample in SAMPLES.values():
        row.update({jet_key(sample, key): 0 for _, key in JET_METRICS})
    return [(step, deepcopy(row)) for step in (2000, 4000, 6000, 8000, 10000)]


def test_expected_schedule_and_missing_jet_data_fail_loudly():
    history = measurements()
    first = extract_measurements(history, 10000, 2000)[0]
    for row in first["jets"].values():
        assert row["pt_ratio_median"] is None and row["response_qualified_f1"] == 0
    with pytest.raises(ValueError, match="Expected validation at steps"):
        extract_measurements(history[:-1], 10000, 2000)
    del history[0][1][jet_key(next(iter(SAMPLES.values())), "med")]
    with pytest.raises(ValueError, match="Missing jet evaluation"):
        extract_measurements(history, 10000, 2000)


def test_comparison_rejects_mismatches_and_aligns_all_panels():
    rows = {
        mode: {
            "elements": list(elements),
            "protocol": {"steps": 10000, "validation_interval": 2000, "seed": 12345},
            "dataset": {"hub_revision": "fixed"},
            "points": extract_measurements(measurements(), 10000, 2000),
        }
        for mode, (elements, _) in MODES.items()
    }
    steps, _ = check_comparability(rows)
    figure = comparison_figure(rows, steps)
    assert len(figure.axes) == 9
    for axis in figure.axes:
        assert axis.get_xlim() == (0, 10000)
        assert list(axis.get_xticks()) == [0, *steps]
        assert len(axis.get_legend_handles_labels()[1]) == 3
    rows["tracks-clusters"]["protocol"]["seed"] = 0
    with pytest.raises(
        ValueError, match="dataset, protocol, input kind or validation schedule differs"
    ):
        check_comparability(rows)


def test_gpu_summary_keeps_device_memory_distinct_and_does_not_bridge_gaps():
    def row(elapsed, busy, gib, phase="training_loop"):
        return {
            "elapsed_seconds": elapsed,
            "phase": phase,
            "gpu": {
                "device_id": "A",
                "metrics": {
                    "gpu_busy_percent": busy,
                    "memory_used_bytes": gib * GIB,
                    "memory_total_bytes": 40 * GIB,
                },
            },
        }

    samples = [
        row(0, 0, 1),
        row(1, 100, 2),
        {"elapsed_seconds": 2, "gpu": None},
        row(18, 30, 2, "validation"),
        row(20, 50, 5, "inference"),
        row(45, 80, 3),
    ]
    gpu = summarize_gpu(
        samples,
        {
            "worker_elapsed_seconds": 46,
            "framework_memory_bytes": {"process_peak_reserved_bytes": 7 * GIB},
        },
        {"name": "A100"},
    )
    assert gpu["overall_busy_percent"] == pytest.approx((50 + 2 * 40) / 3)
    assert gpu["busy_covered_seconds"] == 3
    assert gpu["sampled_vram_peak_gib"] == 5
    assert gpu["pytorch_reserved_peak_gib"] == 7
    assert gpu["capacity_gib"] == 40
    assert gpu["bins"][2] == {
        "elapsed_seconds": 45,
        "busy_percent": None,
        "vram_peak_gib": None,
    }
    assert gpu["bins"][-1]["elapsed_seconds"] == 46
    payload = {"points": [{"step": 4000, "jets": {}}], "gpu": gpu}
    metrics = final_scalars(payload)
    assert metrics["gpu_busy_coverage_percent"] == pytest.approx(100 * 3 / 46)
    figure = gpu_figure(dict.fromkeys(MODES, payload))
    assert len(figure.axes) == 2
    assert all(len(axis.lines) == 3 for axis in figure.axes)
    assert figure.axes[-1].get_ylim() == (0, 100)
    assert "Overall GPU busy" in gpu_html(dict.fromkeys(MODES, payload), None)


def test_missing_gpu_samples_use_none_instead_of_fabricating_zero(tmp_path):
    assert read_gpu_measurements(tmp_path) is None
    session = tmp_path / "benchmark" / "single"
    session.mkdir(parents=True)
    (session / "summary.json").write_text(json.dumps({"worker_elapsed_seconds": 3}))
    (session / "telemetry.jsonl").write_text(
        json.dumps({"elapsed_seconds": 1, "gpu": None}) + "\n"
    )
    gpu = read_gpu_measurements(tmp_path)
    assert gpu["sampled_vram_peak_gib"] is gpu["overall_busy_percent"] is None
    payload = {"points": [{"step": 4000, "jets": {}}], "gpu": gpu}
    metrics = final_scalars(payload)
    assert "gpu_overall_busy_percent" not in metrics
    assert "gpu_sampled_vram_peak_gib" not in metrics
    assert "No GPU telemetry was retained" in gpu_html(dict.fromkeys(MODES, {}), None)


def test_retry_selects_a_checkpoint_with_matching_validation_history(tmp_path):
    import torch

    ckpts = tmp_path / "checkpoints"
    ckpts.mkdir()
    paths = [ckpts / f"checkpoint-{step:08d}.pth" for step in (1, 2, 3)]
    for step, path in enumerate(paths[:2], start=1):
        torch.save({"extra_state": {"step": step}}, path)
    paths[2].write_bytes(b"partial checkpoint")
    assert latest_checkpoint(tmp_path, 2) == (1, paths[0])

    history = tmp_path / "history"
    history.mkdir()
    (history / "step_2.json").write_text("{}")
    assert latest_checkpoint(tmp_path, 2) == (2, paths[1])


def test_shared_state_must_really_be_mounted_before_scoping(tmp_path):
    from pathlib import Path

    root = Path("/shared/particleflow/checkpoints")
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text("21 1 0:7 / / rw - overlay overlay rw\n")
    run_id = "758e9128-3ff0-4fbf-b9d2-0c5278a1edd0"
    with pytest.raises(RuntimeError, match="/shared mount is not available"):
        scoped_checkpoint_directory(root, run_id, mountinfo)
    mountinfo.write_text("21 1 0:7 / /shared rw - ceph ceph rw\n")
    assert scoped_checkpoint_directory(root, run_id, mountinfo) == root / run_id


def test_gpu_attempts_keep_interrupted_measurements_and_do_not_bridge(tmp_path):
    for index, busy in ((1, 10), (2, 50)):
        directory = tmp_path / "benchmark" / str(index)
        directory.mkdir(parents=True)
        metadata = directory / "metadata.json"
        metadata.write_text("{}")
        os.utime(metadata, (index, index))
        telemetry = "".join(
            json.dumps(
                {
                    "elapsed_seconds": elapsed,
                    "gpu": {"device_id": "A", "metrics": {"gpu_busy_percent": busy}},
                }
            )
            + "\n"
            for elapsed in (0, 1)
        )
        (directory / "telemetry.jsonl").write_text(
            telemetry + ('{"interrupted":' if index == 1 else "")
        )
    gpu = read_gpu_measurements(tmp_path)
    assert gpu["attempts"] == 2
    assert gpu["profiled_seconds"] == 2
    assert gpu["busy_covered_seconds"] == 2
    assert gpu["overall_busy_percent"] == 30
    assert any(
        point["elapsed_seconds"] == 1 and point["busy_percent"] is None
        for point in gpu["bins"]
    )
