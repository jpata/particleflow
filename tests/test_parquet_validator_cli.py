"""The validator has one CLI workflow and descriptive report names."""

import json
import sys

import awkward as ak
import numpy as np
import pytest

from tests.validate_parquet import ENERGY, PID, ParquetValidator, main


def test_help_lists_only_supported_options(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["validate_parquet.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    for option in ["--input", "--detector", "--max-events", "--plots-dir"]:
        assert option in help_text
    assert "--mode" not in help_text
    assert "--alignment-only" not in help_text


@pytest.mark.parametrize("extra", [["--mode", "report"], ["--alignment-only"], ["--max-events", "0"]])
def test_invalid_options_are_rejected(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["validate_parquet.py", "--input", "unused.parquet", "--detector", "colliderml", *extra])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_missing_fields_produce_report_and_failure_exit(tmp_path, monkeypatch):
    source, output = tmp_path / "input.parquet", tmp_path / "plots"
    ak.to_parquet(ak.Array({"genmet": [1.0]}), source)
    monkeypatch.setattr(sys, "argv", ["validate_parquet.py", "--input", str(source), "--detector", "colliderml", "--plots-dir", str(output)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    report = json.loads((output / "validation_report.json").read_text())
    checks = {g["gate_id"]: g for g in report["gates"]}
    assert checks["file_contents"]["status"] == "PASS"
    assert checks["required_fields"]["status"] == "FAIL"
    assert (output / "required_fields.png").exists()
    assert not (output / "gate_S2.png").exists()


@pytest.mark.parametrize("passed,exit_code", [(True, 0), (False, 1)])
def test_directory_uses_same_checks_for_each_file(tmp_path, monkeypatch, passed, exit_code):
    from tests.validate_parquet import ParquetValidator

    source, output = tmp_path / "input", tmp_path / "output"
    source.mkdir()
    for name in ["one.parquet", "two.parquet"]:
        (source / name).touch()
    calls = []

    def run(validator):
        calls.append((validator.input_path.name, validator.plots_dir))
        return passed

    monkeypatch.setattr(ParquetValidator, "run", run)
    monkeypatch.setattr(sys, "argv", ["validate_parquet.py", "--input", str(source), "--detector", "colliderml", "--plots-dir", str(output)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == exit_code
    assert calls == [("one.parquet", output / "one"), ("two.parquet", output / "two")]


@pytest.mark.parametrize(
    "fields,expected",
    [
        (["genjet", "genmet"], ("genjet", "genmet")),
        (["genjet", "genmet", "genjet_withpu", "genmet_withpu"], ("genjet_withpu", "genmet_withpu")),
        (["genjet", "genmet", "genjet_withpu"], ("genjet", "genmet")),
    ],
)
def test_target_comparisons_use_the_gen_reference_with_pileup_when_present(tmp_path, fields, expected):
    # files with pileup truth store the hard-scatter reference in genjet/genmet; the targets
    # include pileup, so closure and jet response compare with the *_withpu reference
    from tests.validate_parquet import ParquetValidator

    validator = ParquetValidator(tmp_path / "unused.parquet", "colliderml", None, tmp_path, save_plots=False)
    validator.data = ak.Array({f: [[[1.0, 0.0, 0.0, 1.0]]] if "jet" in f else [1.0] for f in fields})
    assert validator.gen_reference_fields() == expected


@pytest.mark.parametrize(("detector", "status"), [("colliderml", "PASS"), ("clic", "FAIL")])
def test_calorimeter_response_threshold_uses_em_particles_for_colliderml(tmp_path, detector, status):
    validator = ParquetValidator("unused.parquet", detector, None, tmp_path, save_plots=False)
    pdg = np.repeat([11, 22, 211, 130, 13], 100)
    ratios = np.repeat([1.0, 1.0, 0.3, 0.4, 0.1], 100)

    validator.gate_calorimeter_hit_energy(ratios, pdg)

    (gate,) = validator.gates
    assert gate.status == status
    if detector == "colliderml":
        assert gate.observed.startswith("n=200")
        assert "charged hadrons" in gate.observed
        assert "neutral hadrons" in gate.observed
        assert "muons" in gate.observed


@pytest.mark.parametrize(
    ("detector", "status", "reference"),
    [
        ("colliderml", "PASS", "target_energy_accounting.source_energy"),
        ("clic", "FAIL", "genjet+genmet"),
    ],
)
def test_target_energy_closure_uses_measurable_truth_for_colliderml(tmp_path, detector, status, reference):
    validator = ParquetValidator("unused.parquet", detector, None, tmp_path, save_plots=False)
    track, cluster = np.zeros((2, 14))
    track[PID], cluster[PID] = 211, 22
    track[ENERGY], cluster[ENERGY] = 60, 39
    validator.data = ak.Array(
        {
            "genjet": [[[10.0, 0.0, 0.0, 25.0]]],
            "genmet": [10.0],
            "ytarget_track": [[track.tolist()]],
            "ytarget_cluster": [[cluster.tolist()]],
            "target_energy_accounting": [[100.0, 0.0, 1.0, 99.0]],
        }
    )
    validator.nev_used = 1

    validator.gate_truth()

    gate = next(gate for gate in validator.gates if gate.gate_id == "target_truth_energy")
    assert gate.status == status
    assert f"reference={reference}," in gate.observed
