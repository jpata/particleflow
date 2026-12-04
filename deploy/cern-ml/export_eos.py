"""Copy a CLD comparison report to an immutable dated directory on CERN EOS."""

import argparse
from datetime import date
from hashlib import sha256
import json
import os
from pathlib import Path
from uuid import UUID, uuid4


def report_destination(
    root, run_id, run_date, steps, batch_size, *, eos_mount=Path("/eos")
):
    # Validate lexical containment before accessing the mount.
    if (
        not root.is_absolute()
        or not root.is_relative_to(eos_mount)
        or root == eos_mount
        or ".." in root.parts
    ):
        raise ValueError(
            f"Report root must be an absolute directory below {eos_mount}: {root}"
        )
    if steps < 1 or batch_size < 1:
        raise ValueError("Steps and batch size must be positive")
    version = f"{steps // 1000}k" if steps % 1000 == 0 else str(steps)
    return root / run_date.isoformat() / f"{version}-b{batch_size}-{UUID(run_id)}"


def write_once(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(
                f"Refusing to overwrite different report content at {path}"
            )
        return
    # Publish only a complete file. Stage it in the target directory so the rename stays on EOS.
    temp = path.with_name(f".{path.name}.{uuid4().hex}")
    try:
        with temp.open("xb") as staged:
            staged.write(content)
        if path.exists():
            if path.read_bytes() != content:
                raise FileExistsError(
                    f"Refusing to overwrite different report content at {path}"
                )
        else:
            temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    if sha256(path.read_bytes()).digest() != sha256(content).digest():
        raise IOError(f"EOS verification failed for {path}")


def export_report(
    html_path,
    history_path,
    root,
    run_id,
    run_date,
    steps,
    batch_size,
    *,
    eos_mount=Path("/eos"),
):
    target = report_destination(
        root, run_id, run_date, steps, batch_size, eos_mount=eos_mount
    )
    if not eos_mount.is_dir():
        raise FileNotFoundError(f"EOS mount is not available at {eos_mount}")
    html, history = html_path.read_bytes(), history_path.read_bytes()
    combined = json.loads(history)
    if not html.lstrip().startswith(b"<!doctype html>") or not combined.get("modes"):
        raise ValueError("Empty or invalid comparison artifacts")
    if combined["validation_steps"][-1] != steps or any(
        data["protocol"]["batch_size"] != batch_size
        for data in combined["modes"].values()
    ):
        raise ValueError(
            "The source artifacts do not match the requested export version"
        )
    target.mkdir(parents=True, exist_ok=True)
    # Check both existing destinations before writing either one.
    files = {"comparison.json": history, "comparison.html": html}
    for name, content in files.items():
        if (target / name).exists() and (target / name).read_bytes() != content:
            raise FileExistsError(
                f"Different report content already exists at {target / name}"
            )
    for name, content in files.items():
        write_once(target / name, content)
    return {
        "directory": str(target),
        "sha256": {name: sha256(value).hexdigest() for name, value in files.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--run-id",
        default="auto",
        help="Source run UUID. Auto reads the Kubeflow pod's run ID.",
    )
    parser.add_argument(
        "--run-date",
        default="auto",
        help="Source report date (ISO 8601). Auto reads the creation date in the comparison history.",
    )
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    args = parser.parse_args()
    run_id = os.environ.get("CLD_KFP_RUN_ID") if args.run_id == "auto" else args.run_id
    if not run_id:
        parser.error(
            "The export needs the source run's UUID (via --run-id or CLD_KFP_RUN_ID)"
        )
    timestamp = (
        json.loads(args.history.read_text()).get("report_created_at_utc")
        if args.run_date == "auto"
        else args.run_date
    )
    if not timestamp:
        parser.error(
            "Use --run-date for a comparison history without a report creation timestamp"
        )
    run_date = date.fromisoformat(timestamp[:10])
    print(
        json.dumps(
            export_report(
                args.html,
                args.history,
                args.root,
                run_id,
                run_date,
                args.steps,
                args.batch_size,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
