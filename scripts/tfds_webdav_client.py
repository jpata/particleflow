"""Compatibility imports for the WebDAV commands run from a source checkout."""

import sys
from pathlib import Path

# The transfer CLI also supports running without installing ParticleFlow.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlpf.data.webdav_client import (
    CHUNK_SIZE,
    DAV,
    DEFAULT_REMOTE,
    PROPERTIES,
    TRANSIENT_STATUS,
    Entry,
    UploadBody,
    WebDAV,
    WebDAVError,
    child_url,
    default_proxy,
    digest_blocks,
    file_digest,
    https_url,
    parse_listing,
    put_with_curl,
    retry,
    safe_component,
)

__all__ = [
    "CHUNK_SIZE",
    "DAV",
    "DEFAULT_REMOTE",
    "PROPERTIES",
    "TRANSIENT_STATUS",
    "Entry",
    "UploadBody",
    "WebDAV",
    "WebDAVError",
    "child_url",
    "default_proxy",
    "digest_blocks",
    "file_digest",
    "https_url",
    "parse_listing",
    "put_with_curl",
    "retry",
    "safe_component",
]
