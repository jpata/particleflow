"""Publish validated Key4hep shards through the repository's WebDAV client."""

import sys
from pathlib import Path

from lumi_key4hep import HERE, digest_file, load_wave, lock, read_json, write_json

sys.path.insert(0, str(HERE.parent / "scripts"))
from tfds_webdav_client import WebDAV, WebDAVError, child_url, digest_blocks, put_with_curl, retry


def checksum(client, url, mode):
    if mode == "sha256-readback":
        with client.request("GET", url, (200,), stream=True) as response:
            return digest_blocks(client.blocks(response, url), "sha256")
    return client.checksum(url)


def remote_digest(client, url, mode):
    try:
        return retry(lambda: checksum(client, url, mode), client.attempts)
    except WebDAVError as exc:
        if exc.status != 404:
            raise
        return None


def publish_file(client, url, source, fingerprint, receipt, mode):
    """Check existing files and allow recovery of a transfer claimed by this workspace."""
    size, sha256 = fingerprint
    expected = {"url": url, "size": size, "sha256": sha256}
    claimed = receipt.is_file()
    if claimed:
        state = read_json(receipt)
        if any(state[key] != value for key, value in expected.items()):
            raise ValueError(f"transfer receipt does not match {source}")
        if state["verified"]:
            return

    if digest_file(source) != fingerprint:
        raise ValueError(f"local file changed after validation: {source}")
    check_size, check_digest = fingerprint if mode == "sha256-readback" else digest_file(source, "md5")
    remote_expected = check_size, bytes.fromhex(check_digest)
    observed = remote_digest(client, url, mode)
    if observed != remote_expected:
        if observed is not None and not claimed:
            raise ValueError(f"conflicting remote file: {url}")
        if not claimed:
            write_json(receipt, dict(expected, verified=False))

        def transfer():
            put_with_curl(client, url, source)
            if checksum(client, url, mode) != remote_expected:
                raise WebDAVError(f"{mode} mismatch for {url}", retryable=True)

        retry(transfer, client.attempts)
    write_json(receipt, dict(expected, verified=True, verification=mode))


def stage_wave(args):
    workspace = args.workspace
    manifest, _, shards = load_wave(workspace, args.wave)
    state_dir = workspace / "staging" / args.wave
    with lock(state_dir / "stage.lock"):
        ready = []
        for shard in shards:
            directory = shard.ready_dir(workspace)
            if directory.is_dir():
                ready.append((shard, directory, read_json(directory / "shard.json")))
        if not ready:
            print(f"No ready shards in {args.wave}")
            return

        with WebDAV(
            manifest["remote"],
            proxy=args.proxy,
            capath=args.capath,
            attempts=args.attempts,
            redirect_hosts=args.redirect_host,
        ) as client:
            staged = []
            collections = set()
            for shard, directory, metadata in ready:
                collection = child_url(client.root, shard.detector, shard.process)
                if collection not in collections:
                    client.ensure_collection(collection)
                    collections.add(collection)
                name = f"{shard.stem}.root"
                url = child_url(collection, name)
                publish_file(
                    client,
                    url,
                    directory / name,
                    (metadata["size"], metadata["sha256"]),
                    state_dir / "files" / shard.process / f"{shard.seed}.json",
                    args.verify_mode,
                )
                staged.append(dict(metadata, url=url))

            if len(staged) == len(shards):
                remote_manifests = child_url(client.root, "manifests")
                client.ensure_collection(remote_manifests)
                filename = f"{args.wave}.json"
                local_manifest = state_dir / filename
                write_json(local_manifest, {"wave": args.wave, "shards": staged})
                url = child_url(remote_manifests, filename)
                publish_file(
                    client,
                    url,
                    local_manifest,
                    digest_file(local_manifest),
                    state_dir / "manifest-receipt.json",
                    args.verify_mode,
                )
                print(f"Published {url}")
        print(f"Verified {len(staged)}/{len(shards)} ROOT shards in {args.wave}")
