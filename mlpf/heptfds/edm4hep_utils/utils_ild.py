"""ILD PF conversion with explicit provenance and no silently skipped events."""

from pathlib import Path

import awkward as ak
import numpy as np

from mlpf.heptfds.edm4hep_utils.utils_pf import track_cluster_rows
from mlpf.data.key4hep.ild import PROVENANCE


def _root_digest(data, path):
    if "metadata_input_sha256" not in data.fields:
        raise ValueError(f"{path}: missing source ROOT checksum")
    values = set(ak.to_list(data["metadata_input_sha256"]))
    if len(values) != 1 or any(not isinstance(value, str) or len(value) != 64 for value in values):
        raise ValueError(f"{path}: invalid source ROOT checksums")
    return values.pop()


def generate_examples(files):
    for path in files:
        for index, example in ild_pf_examples(ak.from_parquet(path), path):
            yield f"{Path(path).resolve()}:{index}", example


def ild_pf_examples(data, path, *, require_all=True):
    for field, expected in PROVENANCE.items():
        values = ak.to_list(data[field]) if field in data.fields else None
        if not isinstance(values, list) or len(values) != len(data["X_track"]) or any(value != expected for value in values):
            raise ValueError(f"{path}: missing or incompatible {field}")
    _root_digest(data, path)
    rows = list(track_cluster_rows(data))
    if require_all and len(rows) != len(data["X_track"]):
        raise ValueError(f"{path}: PF conversion discarded events")
    for index, x, target, candidate, met, jets, targetjets in rows:
        arrays = dict(X=x, ytarget=target, ycand=candidate, genjets=jets, targetjets=targetjets)
        for name, value in arrays.items():
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{path}:{index}: nonfinite {name}")
        met = float(np.asarray(met).reshape(-1)[0])
        if not np.isfinite(met):
            raise ValueError(f"{path}:{index}: nonfinite genmet")
        yield index, {
            **{name: value.astype(np.float32) for name, value in arrays.items()},
            "genmet": np.float32(met),
        }


def split_sample(path, builder_config, num_configs=1):
    group = int(builder_config.name) - 1
    if not 0 <= group < num_configs:
        raise ValueError(f"ILD version has {num_configs} builder configurations")
    files = sorted(Path(path).glob("*.parquet"))
    if len(files) < 2:
        raise ValueError("ILD needs at least two independent ROOT/Parquet jobs for disjoint train/test files")
    digests = [_root_digest(ak.from_parquet(path, columns=["metadata_input_sha256"]), path) for path in files]
    if len(set(digests)) != len(digests):
        raise ValueError("ILD input contains duplicate ROOT jobs; train/test splits must be independent")
    boundary = min(len(files) - 1, max(1, int(0.9 * len(files))))
    splits = {"train": files[:boundary], "test": files[boundary:]}
    if any(len(split) < num_configs for split in splits.values()):
        raise ValueError(f"ILD needs at least {num_configs} independent jobs per split for its configurations")
    examples = {}
    for name, split in splits.items():
        start = group * len(split) // num_configs
        stop = (group + 1) * len(split) // num_configs
        examples[name] = generate_examples(split[start:stop])
    return examples
