"""Every Key4hep production must build complete datasets from its own spec entry."""

import importlib
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DETECTORS = ("cld", "clic", "idea", "ild")
SAMPLES = {"ttbar", "qq", "ww_fullhad", "z_qq", "z_tautau"}


def local_spec(tmp_path):
    spec = yaml.safe_load((ROOT / "particleflow_spec.yaml").read_text())
    spec["project"]["paths"] = {
        "project_root": str(ROOT),
        "storage_root": str(tmp_path / "storage"),
        "scratch_root": str(tmp_path / "scratch"),
        "tmpdir": str(tmp_path / "tmp"),
    }
    return spec


@pytest.mark.parametrize("detector", DETECTORS)
def test_production_sample_labels_render(detector):
    import matplotlib.pyplot as plt

    from mlpf.plotting.plot_utils import sample_label

    fig, ax = plt.subplots()
    try:
        for index, sample in enumerate(sorted(SAMPLES), start=1):
            sample_label(ax, f"{detector}_edm_{sample}_pf", y=1 - index / (len(SAMPLES) + 1))
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_production_datasets_resolve_to_builders_of_the_configured_version(tmp_path, monkeypatch):
    import tensorflow_datasets as tfds

    monkeypatch.delenv("TFDS_VERSION", raising=False)
    spec = local_spec(tmp_path)
    for detector in DETECTORS:
        production = spec["productions"][detector]
        for kind in ("tfds_mapping", "tfds_full_mapping"):
            assert set(production[kind]) <= set(production["samples"])
            for sample, settings in production.get(kind, {}).items():
                module = importlib.import_module(settings["builder_path"].replace("/", "."))
                classes = [
                    c
                    for c in vars(module).values()
                    if isinstance(c, type) and c.__module__ == module.__name__ and issubclass(c, tfds.core.GeneratorBasedBuilder)
                ]
                assert len(classes) == 1
                builder = classes[0](config="1", version=settings["version"], data_dir=tmp_path / "tfds")
                assert str(builder.version) == settings["version"]


@pytest.mark.parametrize("detector", DETECTORS)
@pytest.mark.parametrize("channel", ("qq", "tautau"))
def test_z_builder_selects_only_91gev_process(tmp_path, monkeypatch, detector, channel):
    module = importlib.import_module(f"mlpf.heptfds.{detector}_pf_edm4hep.z_{channel}")
    cls = next(c for c in vars(module).values() if isinstance(c, type) and c.__module__ == module.__name__)
    base = importlib.import_module(f"mlpf.heptfds.{detector}_pf_edm4hep.qq")
    selected = []
    if detector == "idea":
        monkeypatch.setattr(base, "find_idea_parquets", lambda path, process_name: selected.append(path / process_name) or [])
        monkeypatch.setattr(base, "split_event_references", lambda files: {"train": [], "test": []})
    else:
        monkeypatch.setattr(base, "split_sample", lambda path, *args, **kwargs: selected.append(path) or {})
    builder = cls(config="1", data_dir=tmp_path / "tfds")
    builder._split_generators(SimpleNamespace(manual_dir=tmp_path))
    assert selected == [tmp_path / f"p8_ee_Z_{channel}_ecm91"]
    assert "91 GeV" in builder.info.description


@pytest.mark.parametrize("detector", DETECTORS)
def test_new_z_dataset_arrayrecord_roundtrip(tmp_path, detector):
    import awkward as ak
    import tensorflow_datasets as tfds
    from tests.test_ild_pipeline import write_event
    from mlpf.heptfds.edm4hep_utils import utils_idea

    manual = tmp_path / "manual"
    directory = manual / "p8_ee_Z_qq_ecm91"
    directory.mkdir(parents=True)
    for index in range(100 if detector != "idea" else 2):
        path = directory / f"seed{index:03d}.parquet"
        write_event(path, energy=10.0 + index)
        if detector == "idea":
            data = ak.from_parquet(path)
            fields = {name: data[name] for name in data.fields}
            fields["X_track"] = data.X_track[:, :, : len(utils_idea.X_FEATURES_TRK)]
            for field, value in {
                "metadata_track_source": utils_idea.TRACK_SOURCE,
                "metadata_track_collection": utils_idea.TRACK_COLLECTION,
                "metadata_track_quality_policy": utils_idea.TRACK_QUALITY_POLICY,
                "metadata_track_truth_policy": utils_idea.TRACK_TRUTH_POLICY,
                "metadata_track_truth_min_purity": utils_idea.TRACK_TRUTH_MIN_PURITY,
            }.items():
                fields[field] = ak.Array([value])
            ak.to_parquet(ak.Record(fields), path)
    module = importlib.import_module(f"mlpf.heptfds.{detector}_pf_edm4hep.z_qq")
    cls = next(c for c in vars(module).values() if isinstance(c, type) and c.__module__ == module.__name__)
    builder = cls(config="1", data_dir=tmp_path / "tfds")
    builder.download_and_prepare(download_config=tfds.download.DownloadConfig(manual_dir=manual))
    assert builder.info.splits["train"].num_examples == (9 if detector != "idea" else 1)
    assert builder.info.splits["test"].num_examples == 1
    example = builder.as_data_source(split="test")[0]
    assert example["X"].shape == (1, 19)
    assert example["ytarget"].shape == (1, 14)
    assert example["ytarget"][0, 0] == 1  # charged-hadron class, rather than a raw PDG ID


@pytest.mark.parametrize("detector", ("cld", "clic", "idea", "ild", "maia"))
def test_every_key4hep_detector_generates_the_full_dataset_stage(tmp_path, monkeypatch, detector):
    from mlpf.snakemake import produce_snakemake

    spec = local_spec(tmp_path)
    # MAIA converts existing files: its workspace is under the repository, keep the test output in tmp_path.
    spec["productions"]["maia"]["workspace_dir"] = str(tmp_path / "maia")
    monkeypatch.chdir(tmp_path)
    produce_snakemake.main(["--production", detector], spec=spec)
    jobs = tmp_path / "snakemake_jobs" / detector
    production = spec["productions"][detector]
    assert production["tfds_full_mapping"]
    for sample, settings in production["tfds_full_mapping"].items():
        assert sample in production["samples"]
        script = (jobs / f"tfds_full/tfds_full_{sample}.sh").read_text()
        assert settings["builder_path"] in script
        assert f"--detector {detector}" in (jobs / f"post/post_{sample}.sh").read_text()
    graph = (jobs / "Snakefile").read_text()
    assert "rule tfds_full_task" in graph and "rule post_task" in graph
    # A production without a generator cannot schedule generation jobs.
    assert ("rule gen_task" in graph) == (not production.get("dataset_only", False))


@pytest.mark.parametrize("detector", DETECTORS)
def test_generated_jobs_carry_the_production_settings(tmp_path, monkeypatch, detector):
    from mlpf.snakemake import produce_snakemake

    spec = local_spec(tmp_path)
    monkeypatch.chdir(tmp_path)
    produce_snakemake.main(["--production", detector], spec=spec)
    jobs = tmp_path / "snakemake_jobs" / detector
    production = spec["productions"][detector]
    graph = (jobs / "Snakefile").read_text()
    assert "glob_wildcards" not in graph  # partial datasets are not allowed
    for stage in ("gen", "post"):
        rule = graph.split(f"rule {stage}_task:", 1)[1].split("\nrule ", 1)[0]
        assert f"mem_mb={production['memory'][stage]}," in rule
    for sample, settings in production["samples"].items():
        events = settings["events_per_job"]
        gen = jobs / "gen" / f"gen_{sample}.sh"
        subprocess.run(["bash", "-n", str(gen)], check=True)
        text = gen.read_text()
        assert f"export NEV={events} &&" in text and f"t.GetEntries()=={events}," in text
        assert f"scratch/{detector}_" in text
        tfds = (jobs / "tfds" / f"tfds_{sample}.sh").read_text()
        assert f"export TFDS_VERSION={production['tfds_mapping'][sample]['version']}" in tfds
