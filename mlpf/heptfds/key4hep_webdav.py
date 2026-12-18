"""Offload closed Key4hep ArrayRecords to a run-scoped WebDAV collection."""

import fcntl
import hashlib
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from scripts.tfds_webdav_client import (
    WebDAV,
    WebDAVError,
    child_url,
    file_digest,
    put_with_curl,
    retry,
)

RECORD_VIEWS = ("pf", "full")


def upload_failure(workspace, *, reset=False):
    marker = workspace / "webdav-upload-failed"
    if reset:
        marker.unlink(missing_ok=True)
    else:
        marker.touch()


def check_uploads(workspace):
    if (workspace / "webdav-upload-failed").is_file():
        raise RuntimeError("Chunk uploads stopped after a failed transfer. Check the first failure and resume the driver.")


@contextmanager
def upload_slot(workspace, limit, *, ignore_pause=False):
    slots = workspace / "webdav-upload-slots"
    slots.mkdir(exist_ok=True)
    with ExitStack() as stack:
        handles = [stack.enter_context((slots / str(index)).open("a")) for index in range(limit)]
        while True:
            if not ignore_pause:
                check_uploads(workspace)
            for slot in handles:
                try:
                    fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                    if not ignore_pause:
                        check_uploads(workspace)
                yield
                return
            sleep(3)


def put_verified(client, url, path, *, max_rate):
    """Publish or repair a file in this run's exclusively owned collection."""
    size, md5 = file_digest(path, "md5")

    def transfer():
        try:
            observed = client.checksum(url)
        except WebDAVError as error:
            if error.status != 404:
                raise
            observed = None
        if observed == (size, md5):
            return
        put_with_curl(client, url, path, max_rate=max_rate)
        if client.checksum(url) != (size, md5):
            raise WebDAVError(f"MD5 mismatch after upload for {url}", retryable=True)

    retry(transfer, client.attempts)
    return {"size": size, "md5": md5.hex()}


def chunk_collection(client, plan, chunk):
    return child_url(client.root, plan["run_id"], str(int(chunk) // 1000))


def chunk_url(collection, chunk, view):
    return child_url(collection, f"{chunk}-{view}.array_record")


def upload_chunk(plan, workspace, directory, chunk, *, ignore_pause=False):
    settings = plan["webdav"]
    records = {}
    with upload_slot(workspace, settings["upload_slots"], ignore_pause=ignore_pause), WebDAV(settings["chunks"]) as client:
        collection = chunk_collection(client, plan, chunk)
        client.ensure_collection(collection)
        for view in RECORD_VIEWS:
            path = directory / f"{view}.array_record"
            url = chunk_url(collection, chunk, view)
            records[view] = put_verified(client, url, path, max_rate=settings["put_rate"])
            records[view]["sha256"] = file_digest(path, "sha256")[1].hex()
    return records


@contextmanager
def cached_record(client, cache, plan, chunk, view, receipt):
    collection = chunk_collection(client, plan, chunk.name)
    url = chunk_url(collection, chunk.name, view)
    expected = receipt["webdav_records"][view]
    with TemporaryDirectory(prefix="record-", dir=cache) as temporary:
        path = Path(temporary) / f"{view}.array_record"

        def download():
            digest = hashlib.sha256()
            size = 0
            with client.request("GET", url, (200,), stream=True) as response, path.open("wb") as stream:
                for block in client.blocks(response, url):
                    stream.write(block)
                    digest.update(block)
                    size += len(block)
                    if size > expected["size"]:
                        raise WebDAVError(f"Oversized chunk download for {url}", retryable=True)
            if (size, digest.hexdigest()) != (expected["size"], expected["sha256"]):
                raise WebDAVError(f"Chunk verification failed for {url}", retryable=True)

        retry(download, client.attempts)
        yield path


def upload_datasets(plan, published):
    output_root = Path(plan["output_root"])
    remote = {}
    with WebDAV(plan["webdav"]["tfds"]) as client:
        root = child_url(client.root, plan["run_id"])
        for name, counts in published["datasets"].items():
            local = Path(name)
            collection = child_url(root, *local.relative_to(output_root).parts)
            client.ensure_collection(collection)
            metadata = local / "dataset_info.json"
            if not metadata.is_file():
                raise ValueError(f"No completed TFDS metadata at {local}")
            files = sorted(path for path in local.iterdir() if path.is_file() and path != metadata)
            for path in [*files, metadata]:
                put_verified(client, child_url(collection, path.name), path, max_rate=plan["webdav"]["put_rate"])
            remote[collection] = counts
            print(f"Verified TFDS configuration at {collection}", flush=True)
    return remote
