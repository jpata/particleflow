"""Log cumulative energy for the GPUs visible to an Arrhenius job."""

import argparse
import csv
import ctypes
import os
from datetime import datetime, timezone
import signal
import subprocess
import threading
import time


def energy_reader():
    uuids = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"]
    ).splitlines()
    expected = os.environ.get("SLURM_GPUS_ON_NODE")
    if not uuids or (expected and expected.isdecimal() and len(uuids) != int(expected)):
        raise RuntimeError(f"Expected {expected or 'at least one'} allocated GPUs, found {len(uuids)}")
    nvml = ctypes.CDLL("libnvidia-ml.so.1")

    def check(code):
        if code:
            raise RuntimeError(f"NVML error {code}")

    check(nvml.nvmlInit_v2())
    handles = []
    for uuid in uuids:
        handle = ctypes.c_void_p()
        check(nvml.nvmlDeviceGetHandleByUUID(uuid, ctypes.byref(handle)))
        handles.append(handle)

    def read():
        readings = []
        for handle in handles:
            value = ctypes.c_ulonglong()
            check(nvml.nvmlDeviceGetTotalEnergyConsumption(handle, ctypes.byref(value)))
            readings.append(value.value)
        return readings

    return [uuid.decode() for uuid in uuids], read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--scope", choices=("training", "attached"), required=True)
    args = parser.parse_args()
    if not 0 < args.interval < float("inf"):
        parser.error("--interval must be positive and finite")

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())

    uuids, read = energy_reader()
    with open(args.output, "x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["utc", "gpu_uuid", "scope", "elapsed_s", "device_energy_mj", "cumulative_gpu_energy_j"])
        start = time.monotonic()
        baseline = previous = read()

        def sample(values):
            now = datetime.now(timezone.utc).isoformat()
            elapsed = f"{time.monotonic() - start:.3f}"
            deltas = [v - b for v, b in zip(values, baseline)]
            for uuid, value, delta in zip(uuids, values, deltas):
                writer.writerow([now, uuid, args.scope, elapsed, value, f"{delta / 1000:.3f}"])
            if len(uuids) > 1:
                writer.writerow([now, "all_gpus", args.scope, elapsed, "", f"{sum(deltas) / 1000:.3f}"])
            handle.flush()

        def record():
            nonlocal previous
            value = read()
            if any(v < p for v, p in zip(value, previous)):
                raise RuntimeError("GPU energy counter reset. The last CSV row is the valid partial total.")
            sample(value)
            previous = value

        sample(baseline)
        while not stop.wait(args.interval):
            record()
        record()


if __name__ == "__main__":
    main()
