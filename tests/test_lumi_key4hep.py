import hashlib
import json
import subprocess
from pathlib import Path

import pytest
import requests

from tests.test_tfds_webdav_tree import MemoryWebDAV


@pytest.fixture
def job_cli(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "lumi-gen"))
    import lumi_key4hep

    return lumi_key4hep


@pytest.fixture
def image(tmp_path):
    image = tmp_path / "test.sif"
    image.write_bytes(b"fixture")
    image.with_suffix(".sif.sha256").write_text(f"{hashlib.sha256(b'fixture').hexdigest()}  {image.name}\n")
    return image


def test_campaign_plan_and_bounded_submission(job_cli, tmp_path, image, capsys):
    production = tmp_path / "production"
    job_cli.main(["plan", str(production), "--image", str(image), "--mode", "production"])
    manifest = job_cli.read_json(production / "manifest.json")
    assert sum(wave["shards"] for wave in manifest["waves"].values()) == 80_000
    assert manifest["waves"]["idea-0049"] == {"detector": "idea", "memory_mib": 36000, "shards": 100}
    _, _, shards = job_cli.load_wave(production, "cld-0000")
    assert (shards[0].process, shards[0].seed, shards[0].events) == ("p8_ee_ttbar_ecm365", 300000, 10)
    assert {len(job_cli.read_json(path)) for path in (production / "waves").glob("*.json")} == {100}

    pilot = tmp_path / "pilot"
    job_cli.main(["plan", str(pilot), "--image", str(image), "--mode", "pilot"])
    _, _, shards = job_cli.load_wave(pilot, "idea-0000")
    assert len(shards) == 5
    assert [shard.seed for shard in shards] == [300000, 400000, 500000, 600000, 700000]
    shards[1].ready_dir(pilot).mkdir(parents=True)
    capsys.readouterr()
    job_cli.main(["submit", str(pilot), "idea-0000", "--dry-run", "--concurrency", "2"])
    command = capsys.readouterr().out
    assert "--array=0,2,3,4%2" in command
    assert "--mem=36000M" in command
    assert "python3.11" in command


def test_failed_generation_does_not_publish_and_can_be_retried(job_cli, monkeypatch, tmp_path, image):
    workspace = tmp_path / "smoke"
    job_cli.main(["plan", str(workspace), "--image", str(image)])
    calls = []

    def run_container(command, check):
        assert check
        calls.append(command)
        scratch = Path(command[command.index("--bind") + 1].removesuffix(":/job"))
        _, _, process, seed, output, events = command[-6:]
        assert (process, seed, output, events) == ("p8_ee_Z_qq_ecm91", "600000", "/job/gen", "2")
        directory = scratch / "gen" / process / "root"
        directory.mkdir(parents=True)
        (directory / f"reco_{process}_{seed}.root").write_bytes(b"fake ROOT")
        (directory / f"reco_{process}_{seed}.software.txt").write_text("stack provenance")
        if len(calls) == 1:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(job_cli.subprocess, "run", run_container)
    command = ["run", str(workspace), "cld-0000", "0"]
    with pytest.raises(SystemExit) as exc:
        job_cli.main(command)
    assert exc.value.code == 1
    _, _, (shard,) = job_cli.load_wave(workspace, "cld-0000")
    assert not shard.ready_dir(workspace).exists()
    job_cli.main(command)
    job_cli.main(command)
    assert len(calls) == 2
    metadata = job_cli.read_json(shard.ready_dir(workspace) / "shard.json")
    assert metadata["sha256"] == hashlib.sha256(b"fake ROOT").hexdigest()
    assert metadata["software"] == "stack provenance"
    assert len(list((workspace / "logs" / shard.key).glob("attempt-*"))) == 2


def mark_ready(workspace, shard):
    payload = shard.stem.encode()
    directory = shard.ready_dir(workspace)
    directory.mkdir(parents=True)
    (directory / f"{shard.stem}.root").write_bytes(payload)
    (directory / "shard.json").write_text(
        json.dumps({"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()})
    )
    return payload


def test_stage_resumes_partial_transfer_and_publishes_manifest_last(job_cli, monkeypatch, tmp_path, image):
    import stage_root
    from stage_root import WebDAV, WebDAVError

    session = requests.Session()
    storage = MemoryWebDAV()
    session.mount("https://example.org", storage)
    monkeypatch.setattr(WebDAV, "session", lambda self: session)
    monkeypatch.setattr(
        stage_root, "put_with_curl", lambda client, url, source: client.put(url, source, source.stat().st_size)
    )
    proxy = tmp_path / "proxy.pem"
    proxy.touch()
    workspace = tmp_path / "demo"
    root_url = "https://example.org/data/demo"
    job_cli.main(["plan", str(workspace), "--image", str(image), "--mode", "pilot", "--remote-url", root_url])
    _, _, shards = job_cli.load_wave(workspace, "cld-0000")
    first = shards[0]
    payload = mark_ready(workspace, first)
    first_path = f"/data/demo/cld/{first.process}/{first.stem}.root"
    publish = ["stage", str(workspace), "cld-0000", "--proxy", str(proxy), "--attempts", "1"]

    put = WebDAV.put

    def interrupted_put(self, *args):
        storage.files[first_path] = b"partial"
        raise WebDAVError("interrupted PUT", retryable=True)

    monkeypatch.setattr(WebDAV, "put", interrupted_put)
    with pytest.raises(SystemExit):
        job_cli.main(publish)
    monkeypatch.setattr(WebDAV, "put", put)
    job_cli.main(publish)
    assert storage.files[first_path] == payload
    manifest_path = "/data/demo/manifests/cld-0000.json"
    assert manifest_path not in storage.files

    for shard in shards[1:]:
        mark_ready(workspace, shard)
    job_cli.main([*publish, "--verify-mode", "md5-server"])
    remote_manifest = json.loads(storage.files[manifest_path])
    assert len(remote_manifest["shards"]) == 5
    assert remote_manifest["shards"][0]["url"].endswith(first_path)
    assert [path for method, path, _ in storage.calls if method == "PUT"][-1] == f"/storage{manifest_path}"
    storage.calls.clear()
    job_cli.main(publish)
    assert all(method != "PUT" for method, _, _ in storage.calls)


def test_stage_leaves_preexisting_conflict_alone(job_cli, monkeypatch, tmp_path, image):
    from stage_root import WebDAV

    storage = MemoryWebDAV()
    session = requests.Session()
    session.mount("https://example.org", storage)
    monkeypatch.setattr(WebDAV, "session", lambda self: session)
    proxy = tmp_path / "proxy.pem"
    proxy.touch()
    workspace = tmp_path / "conflict"
    job_cli.main(["plan", str(workspace), "--image", str(image), "--remote-url", "https://example.org/data/conflict"])
    _, _, (shard,) = job_cli.load_wave(workspace, "cld-0000")
    payload = mark_ready(workspace, shard)
    target = f"/data/conflict/cld/{shard.process}/{shard.stem}.root"
    original = b"?" * len(payload)
    storage.files[target] = original
    with pytest.raises(SystemExit):
        job_cli.main(["stage", str(workspace), "cld-0000", "--proxy", str(proxy)])
    assert storage.files[target] == original
    assert all(method != "PUT" for method, _, _ in storage.calls)


def test_curl_put_waits_for_and_checks_redirect(job_cli, monkeypatch, tmp_path):
    import stage_root
    from stage_root import WebDAV, WebDAVError

    proxy = tmp_path / "proxy.pem"
    proxy.touch()
    source = tmp_path / "sample.root"
    source.write_bytes(b"root")
    root = "https://xrootd.hep.kbfi.ee:1094/test"
    url = f"{root}/{source.name}"
    storage_url = "https://xrootd4.hep.kbfi.ee:1094/test/sample.root"
    commands = []

    def redirects(target):
        def curl(command, check, capture_output, text):
            assert not check and capture_output and text
            commands.append(command)
            reply = f"307\n{target}\n" if command[-1] == url else "201\n\n"
            return subprocess.CompletedProcess(command, 0, reply, "")

        return curl

    with WebDAV(root, proxy=proxy) as client:
        monkeypatch.setattr(subprocess, "run", redirects(storage_url))
        stage_root.put_with_curl(client, url, source)
        assert [command[-1] for command in commands] == [url, storage_url]
        assert all("Expect: 100-continue" in command and str(source) in command for command in commands)
        commands.clear()
        monkeypatch.setattr(subprocess, "run", redirects("https://untrusted.example/sample.root"))
        with pytest.raises(WebDAVError, match="untrusted"):
            stage_root.put_with_curl(client, url, source)
        assert [command[-1] for command in commands] == [url]
