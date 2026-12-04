from types import SimpleNamespace
from unittest.mock import Mock

from watch_resilient import failure_reason

RUN_ID = "fb21c1c2-3322-4467-8899-aabbccddeeff"
METADATA = {"name": "cld-test", "creationTimestamp": "2026-01-02T03:04:05Z"}


def failed_pod(message="Error (exit code 1)"):
    return {
        "nodes": {
            "one": {
                "type": "Pod",
                "phase": "Failed",
                "message": message,
                "podName": "cld-test-pod-a",
                "finishedAt": "2026-01-02T03:04:06Z",
            }
        }
    }


def test_deleted_pod_is_a_retry_without_requiring_logs():
    session = Mock()
    assert (
        failure_reason(session, RUN_ID, "example", METADATA, failed_pod("pod deleted"))
        == "pod deleted"
    )
    session.get.assert_not_called()


def test_eos_mount_failure_is_retryable_but_oom_is_not():
    session = Mock()
    session.get.return_value = SimpleNamespace(
        status_code=200, text="RuntimeError: The CERN EOS mount is not available"
    )
    assert (
        failure_reason(session, RUN_ID, "example", METADATA, failed_pod())
        == "The CERN EOS mount is not available"
    )
    assert session.get.call_args.kwargs["params"]["podname"] == "cld-test-pod-a"
    session.get.return_value = SimpleNamespace(
        status_code=200, text="torch.OutOfMemoryError: CUDA out of memory"
    )
    assert failure_reason(session, RUN_ID, "example", METADATA, failed_pod()) is None


def test_explicit_smoke_marker_can_enable_retry():
    session = Mock()
    session.get.return_value = SimpleNamespace(
        status_code=200, text="ERROR: committed step 1 before TEST_KILL"
    )
    assert failure_reason(session, RUN_ID, "example", METADATA, failed_pod()) is None
    assert (
        failure_reason(
            session, RUN_ID, "example", METADATA, failed_pod(), ("TEST_KILL",)
        )
        == "TEST_KILL"
    )
