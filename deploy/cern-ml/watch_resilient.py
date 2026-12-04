"""Watch a CERN CLD run and resume from its original checkpoint namespace."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
from uuid import UUID

import requests

HOST = "https://ml.cern.ch/pipeline"
TERMINAL = {"SUCCEEDED", "FAILED", "ERROR", "CANCELED", "SKIPPED"}
TRANSIENT = re.compile(
    r"pod deleted|pod has been deleted|\bevicted\b|\bnodelost\b|"
    r"deadlineexceeded|exceeded (?:its |the )?(?:active )?deadline|"
    r"the cern eos mount is not available|the cern /shared mount is not available",
    re.IGNORECASE,
)


def argo_status(session, run_id):
    response = session.get(
        f"{HOST}/apis/v1beta1/runs/{run_id}", timeout=15, allow_redirects=False
    )
    response.raise_for_status()
    payload = response.json()
    runtime = payload.get("pipeline_runtime") or payload.get("pipelineRuntime") or {}
    manifest = runtime.get("workflow_manifest") or runtime.get("workflowManifest")
    if not manifest:
        return {}, {}
    workflow = json.loads(manifest)
    return workflow.get("metadata", {}), workflow.get("status", {})


def failure_reason(session, run_id, namespace, metadata, status, extra_reasons=()):
    failed_pods = [
        node
        for node in status.get("nodes", {}).values()
        if node.get("type") == "Pod" and node.get("phase") in {"Failed", "Error"}
    ]
    failed_pods.sort(key=lambda node: node.get("finishedAt", ""), reverse=True)
    for node in failed_pods:
        match = TRANSIENT.search(node.get("message") or "")
        if match:
            return match.group()
    if not metadata.get("name"):
        return None
    for node in failed_pods:
        pod_name = (
            node.get("podName")
            or f"{metadata['name']}-{node['templateName']}-{node['id'].rsplit('-', 1)[-1]}"
        )
        response = session.get(
            f"{HOST}/k8s/pod/logs",
            params={
                "podname": pod_name,
                "podnamespace": namespace,
                "runid": run_id,
                "createdat": metadata.get("creationTimestamp", "")[:10],
            },
            timeout=15,
            allow_redirects=False,
        )
        if response.status_code != 200:
            continue
        lines = response.text.splitlines()[-100:]
        for line in reversed(lines):
            # Inspect diagnostics, not user-controlled paths embedded in normal log lines.
            if line.startswith(("RuntimeError:", "Error:")):
                match = TRANSIENT.search(line)
                if match:
                    return match.group()
            for keyword in extra_reasons:
                if keyword in line:
                    return keyword
    return None


def watch(run_id, namespace, max_retries, interval, extra_reasons, resume_package=None):
    from kfp import Client

    token = next(
        (
            os.environ[key].strip()
            for key in ("KFP_TOKEN", "KUBEFLOW_TOKEN", "TOKEN")
            if os.environ.get(key, "").strip()
        ),
        "",
    ).removeprefix("Bearer ")
    if not token:
        raise SystemExit(
            "Source the CERN token into KFP_TOKEN before starting the watcher."
        )
    client = Client(host=HOST, existing_token=token, namespace=namespace)
    used = 0
    last_progress = None
    last_retried_failure = None
    retry_at = 0.0
    state_id = None
    run_name = None
    with requests.Session() as session:
        session.headers.update(Authorization=f"Bearer {token}")
        # Confirm which namespace this run belongs to before allowing any retry.
        namespace_check = session.get(
            f"{HOST}/apis/v2beta1/runs/{run_id}", timeout=15, allow_redirects=False
        )
        namespace_check.raise_for_status()
        actual_namespace = namespace_check.json().get("namespace")
        if actual_namespace and actual_namespace != namespace:
            raise SystemExit(f"Run belongs to {actual_namespace}, not {namespace}.")
        while True:
            run = client.get_run(run_id)
            active = sorted(
                {
                    task.display_name
                    for task in getattr(run.run_details, "task_details", None) or []
                    if task.display_name
                    and task.display_name.startswith("train-")
                    and not task.display_name.endswith("-driver")
                    and task.state in {"RUNNING", "SUCCEEDED", "FAILED", "ERROR"}
                }
            )
            progress = (run.state, active)
            if progress != last_progress:
                print(run_id, run.state, *active, flush=True)
                last_progress = progress
            if run.state not in TERMINAL:
                time.sleep(interval)
                continue
            if run.state not in {"FAILED", "ERROR"}:
                return 0 if run.state == "SUCCEEDED" else 1

            metadata, status = argo_status(session, run_id)
            last_failure = (
                status.get("finishedAt"),
                tuple(
                    sorted(
                        (node.get("id"), node.get("finishedAt", ""))
                        for node in status.get("nodes", {}).values()
                        if node.get("type") == "Pod"
                        and node.get("phase") in {"Error", "Failed"}
                    )
                ),
            )
            if last_failure == last_retried_failure:
                if time.monotonic() - retry_at > 120:
                    raise SystemExit(
                        "The retry was accepted but no new attempt was visible within two minutes."
                    )
                time.sleep(interval)
                continue
            if used >= max_retries:
                raise SystemExit(
                    f"Retry budget exhausted ({used} retries) for {run_id}."
                )
            reason = failure_reason(
                session, run_id, namespace, metadata, status, extra_reasons
            )
            if not reason:
                raise SystemExit(
                    f"Failure was not identified as transient for {run_id}. Check the failed pod in Kubeflow."
                )
            if resume_package:
                params = dict(run.runtime_config.parameters or {})
                state_id = state_id or params.get("resume_state_run_id") or run_id
                run_name = run_name or run.display_name
                params["resume_state_run_id"] = state_id
                replacement = client.create_run_from_pipeline_package(
                    pipeline_file=str(resume_package),
                    arguments=params,
                    run_name=f"{run_name[:110]}-resume-{used + 1}",
                    experiment_id=run.experiment_id,
                    namespace=namespace,
                    enable_caching=False,
                )
                used += 1
                run_id = replacement.run_id
                last_progress = None
                print(
                    f"Replacement {used}/{max_retries}: {run_id}, "
                    f"state {state_id}. Matching diagnostic: {reason}",
                    flush=True,
                )
                time.sleep(interval)
                continue
            response = session.post(
                f"{HOST}/apis/v2beta1/runs/{run_id}:retry",
                timeout=15,
                allow_redirects=False,
            )
            response.raise_for_status()
            if not 200 <= response.status_code < 300:
                raise SystemExit(
                    f"Kubeflow did not accept the retry (HTTP {response.status_code})."
                )
            used += 1
            last_retried_failure, retry_at = last_failure, time.monotonic()
            print(
                f"Retry {used}/{max_retries} accepted for {run_id}. Matching diagnostic: {reason}",
                flush=True,
            )
            time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", type=lambda raw: str(UUID(raw)))
    parser.add_argument(
        "--namespace", required=True, help="CERN Kubeflow profile namespace."
    )
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--poll-interval", type=float, default=15)
    parser.add_argument(
        "--resume-package",
        type=Path,
        help="Exact resilient pipeline package used for the original run. Launch a new workflow retaining its checkpoint namespace.",
    )
    parser.add_argument(
        "--retry-on-log-marker",
        action="append",
        default=[],
        help="Additional explicit marker, for example in a fault-injection test.",
    )
    args = parser.parse_args()
    if (
        args.max_retries < 0
        or args.poll_interval <= 0
        or any(not marker for marker in args.retry_on_log_marker)
    ):
        parser.error(
            "Use a nonnegative retry limit, a positive polling interval, and nonempty markers."
        )
    if args.resume_package and not args.resume_package.is_file():
        parser.error("--resume-package must be the existing pipeline YAML")
    sys.exit(
        watch(
            args.run_id,
            args.namespace,
            args.max_retries,
            args.poll_interval,
            args.retry_on_log_marker,
            args.resume_package,
        )
    )


if __name__ == "__main__":
    main()
