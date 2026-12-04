from datetime import date
from hashlib import sha256
import json
import sys

import pytest

import export_eos
from export_eos import export_report, report_destination

RUN_ID = "c1f23148-af70-4251-80b8-ca5b325105ce"
RUN_DATE = date(2026, 12, 3)


def test_dated_export_verifies_files_and_does_not_replace_an_existing_version(tmp_path):
    html = tmp_path / "source.html"
    html.write_text("<!doctype html><title>CLD comparison</title>")
    history = tmp_path / "source.json"
    history.write_text(
        json.dumps(
            {
                "validation_steps": [2000, 4000],
                "modes": {"tracks-clusters": {"protocol": {"batch_size": 4}}},
            }
        )
    )
    eos = tmp_path / "eos"
    eos.mkdir()
    root = eos / "reports"
    args = (html, history, root, RUN_ID, RUN_DATE, 4000, 4)
    result = export_report(*args, eos_mount=eos)
    target = root / "2026-12-03" / f"4k-b4-{RUN_ID}"
    assert result["directory"] == str(target)
    assert result["sha256"]["comparison.html"] == sha256(html.read_bytes()).hexdigest()
    assert (target / "comparison.json").read_bytes() == history.read_bytes()
    assert export_report(*args, eos_mount=eos) == result
    html.write_text("<!doctype html><title>Different</title>")
    with pytest.raises(FileExistsError):
        export_report(*args, eos_mount=eos)
    assert (
        target / "comparison.html"
    ).read_text() == "<!doctype html><title>CLD comparison</title>"
    with pytest.raises(ValueError, match="do not match"):
        export_report(html, history, root, RUN_ID, RUN_DATE, 4000, 8, eos_mount=eos)


def test_must_name_a_safe_eos_directory_and_source_run(tmp_path):
    eos = tmp_path / "eos"
    for location in (tmp_path, eos, eos / ".." / "outside"):
        with pytest.raises(ValueError, match="Report root"):
            report_destination(location, RUN_ID, RUN_DATE, 4000, 4, eos_mount=eos)
    with pytest.raises(ValueError):
        report_destination(
            eos / "reports", "../../invalid", RUN_DATE, 4000, 4, eos_mount=eos
        )


def test_cli_names_from_pod_label_and_report_timestamp(tmp_path, monkeypatch):
    history = tmp_path / "source.json"
    history.write_text(
        json.dumps({"report_created_at_utc": "2026-12-03T22:56:15+00:00"})
    )
    wanted = []

    def fake_export(*settings):
        wanted.extend(settings)
        return {"directory": "tested"}

    monkeypatch.setattr(export_eos, "export_report", fake_export)
    monkeypatch.setenv("CLD_KFP_RUN_ID", RUN_ID)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_eos.py",
            "--html",
            "report.html",
            "--history",
            str(history),
            "--root",
            "/eos/project/particleflow/reports",
            "--steps",
            "4000",
            "--batch-size",
            "4",
        ],
    )
    export_eos.main()
    assert wanted[-4:] == [RUN_ID, RUN_DATE, 4000, 4]
