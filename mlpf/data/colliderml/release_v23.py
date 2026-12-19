"""Adapter for the public ColliderML v23 ttbar hard-scatter tables."""

from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow.parquet as pq

from mlpf.conf import ParticleFeatures
from mlpf.data.colliderml.reader import CALO_REGIONS, _iter_table_rows
from mlpf.data.target_building import map_pdgid_to_candid

SOURCE_URL = "https://portal.nersc.gov/cfs/m4958/ColliderML/hard_scatter/ttbar/v23/parquet/"
SOURCE_SCHEMA = b"colliderml-release2-v23.1"
TFDS_VERSION = "1.1.0"
CALO_CELL_ENERGY = "digitized-gev"
TABLES = {
    "particles": "truth/particles",
    "tracks": "reco/tracks",
    "calo_hits": "reco/calo_cells",
    "tracker_hits": "reco/tracker_hits",
    "pfos": "reco/pfos",
}
TRACKER_TRUTH = "unambiguous-hit-owner-v1"
Y_FEATURES = ParticleFeatures.get_names()
CLASS_LABELS = [0, 211, 130, 22, 11, 13]


def pfo_candidates(pfos: ak.Record) -> np.ndarray:
    """Encode one independent candidate row per upstream PFO."""
    ids = ak.to_numpy(pfos["pfo_id"])
    if len(np.unique(ids)) != len(ids):
        raise ValueError("duplicate pfo_id")
    pdg, charge, energy, px, py, pz = [ak.to_numpy(pfos[field]) for field in ("pdg", "charge", "energy", "px", "py", "pz")]
    if not np.isfinite([energy, px, py, pz]).all() or np.any(energy < 0):
        raise ValueError("non-finite PFO kinematics or negative PFO energy")
    pt = np.hypot(px, py)
    phi = np.arctan2(py, px)
    eta = np.arcsinh(pz.astype(np.float64) / np.maximum(pt, 1e-12))
    candidates = np.zeros((len(ids), len(Y_FEATURES)), dtype=np.float32)
    candidates[:, 0] = [
        CLASS_LABELS.index(map_pdgid_to_candid(abs(int(code)) or 211, q)) for code, q in zip(pdg, charge, strict=True)
    ]
    candidates[:, 1:7] = np.column_stack((charge, pt, eta, np.sin(phi), np.cos(phi), energy))
    candidates[:, Y_FEATURES.index("jet_idx")] = -1
    candidates[:, Y_FEATURES.index("particle_number")] = np.arange(1, len(ids) + 1)
    return candidates


def tracker_owners(hits: ak.Record, particle_ids: ak.Array) -> tuple[np.ndarray, int]:
    """Use a hit for truth assignment when all its contributing IDs agree."""
    contributors = hits["particle_ids"]
    lowest = ak.to_numpy(ak.fill_none(ak.min(contributors, axis=-1), 0))
    highest = ak.to_numpy(ak.fill_none(ak.max(contributors, axis=-1), 0))
    shared = lowest != highest
    valid = (ak.to_numpy(ak.num(contributors)) > 0) & ~shared & np.isin(lowest, ak.to_numpy(particle_ids))
    return np.where(valid, lowest.astype(np.int64), -1), int(np.count_nonzero(shared))


def iter_events(paths: dict[str, Path], first: int, last: int, max_events: int | None = None):
    expected = np.arange(first, last + 1, dtype=np.int64)
    for name, path in paths.items():
        parquet = pq.ParquetFile(path)
        metadata = parquet.metadata.metadata or {}
        if metadata.get(b"schema_version") != SOURCE_SCHEMA or metadata.get(b"table") != TABLES[name].encode():
            raise ValueError(f"{path}: unexpected v23 table or schema")
        ids = pq.read_table(path, columns=["event_id"])["event_id"].to_numpy()
        if not np.array_equal(ids, expected):
            raise ValueError(f"{path}: event_id column disagrees with range {first}–{last}")

    rows = zip(*[_iter_table_rows(paths[name], batch_size=5, keep=None) for name in TABLES], strict=True)
    shared_hits = tracker_hits = 0
    for event_id, event_rows in zip(expected[:max_events], rows):
        event = dict(zip(TABLES, (record for _, record in event_rows), strict=True))
        try:
            calo = event["calo_hits"]
            if not np.isin(ak.to_numpy(calo["detector"]), CALO_REGIONS).all():
                raise ValueError("unexpected calorimeter region")
            if not ak.all(ak.num(calo["contrib_particle_ids"]) == ak.num(calo["contrib_energies"])):
                raise ValueError("unaligned calorimeter truth contributions")
            hits = event["tracker_hits"]
            track_refs = ak.to_numpy(ak.flatten(event["tracks"]["hit_ids"]))
            if np.any(track_refs >= len(hits["x"])) or np.any(track_refs < 0):
                raise ValueError("track references a tracker hit outside the event")
            owners, n_shared = tracker_owners(hits, event["particles"]["particle_id"])
            tracker_hits += len(owners)
            shared_hits += n_shared
            # The reconstructed tracker-hit table has no measured time.
            event["tracker_hits"] = ak.Record(
                {
                    **{name: hits[name] for name in hits.fields},
                    "particle_id": owners,
                    "time": np.zeros(len(owners), dtype=np.float32),
                }
            )
            event["ycand"] = pfo_candidates(event.pop("pfos"))
        except ValueError as error:
            raise ValueError(f"v23 event {event_id}: {error}") from error
        yield {"event_id": int(event_id), **event}
    print(f"v23 {first}–{last}: {shared_hits} of {tracker_hits} tracker hits have multiple owners", flush=True)
