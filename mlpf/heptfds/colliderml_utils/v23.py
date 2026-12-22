"""TFDS views of the NERSC ColliderML v23 ttbar no-pileup sample."""

import json
from pathlib import Path

import tensorflow_datasets as tfds

from mlpf.data.colliderml.release_v23 import CALO_CELL_ENERGY, SOURCE_SCHEMA, SOURCE_URL, TFDS_VERSION, TRACKER_TRUTH
from mlpf.heptfds.colliderml_full.ttbar import CollidermlTtbarFull
from mlpf.heptfds.colliderml_pf.ttbar import CollidermlTtbarNopuPf

from .utils import generate_examples

SPLIT_MANIFEST = "tfds_inputs.json"
V23_RELEASE_NOTE = "ColliderML v23 ttbar PU0 with digitized calorimeter cell energies and event-level NERSC PFOs."


class V23Inputs:
    MANUAL_DOWNLOAD_INSTRUCTIONS = (
        "Use scripts/flatiron/colliderml_v23.sh to stage the NERSC v23 source, "
        "convert it to MLPF Parquet, and produce a train/test manifest for each config."
    )

    def _info(self):
        info = super()._info()
        info.metadata.update(
            ycand_layout="event_particles",
            source_url=SOURCE_URL,
            source_schema=SOURCE_SCHEMA.decode(),
            tracker_truth=TRACKER_TRUTH,
            calo_cell_energy=CALO_CELL_ENERGY,
        )
        return info

    def _split_generators(self, dl_manager):
        manual_dir = Path(dl_manager.manual_dir)
        manifest = json.loads((manual_dir / SPLIT_MANIFEST).read_text())
        if set(manifest) != {"train", "test"} or not all(manifest.values()):
            raise ValueError(f"{manual_dir}: expected non-empty train and test shard lists")
        names = manifest["train"] + manifest["test"]
        if len(set(names)) != len(names) or any(Path(name).name != name or not name.endswith(".parquet") for name in names):
            raise ValueError(f"{manual_dir}: invalid or repeated shard in {SPLIT_MANIFEST}")
        paths = {split: [manual_dir / name for name in shards] for split, shards in manifest.items()}
        missing = [path.name for path in paths["train"] + paths["test"] if not path.is_file()]
        if missing:
            raise ValueError(f"{manual_dir}: missing {len(missing)} converted shards, starting with {missing[0]}")
        return {split: self._generate_examples(files) for split, files in paths.items()}


# The Release 1 builders own the TFDS registry entries. The v23 pipeline selects these
# builders explicitly, and readers can load the prepared 2.0.0 directories by version.
class CollidermlTtbarNopuPfV23(V23Inputs, CollidermlTtbarNopuPf, skip_registration=True):
    name = CollidermlTtbarNopuPf.name
    VERSION = tfds.core.Version(TFDS_VERSION)
    RELEASE_NOTES = {**CollidermlTtbarNopuPf.RELEASE_NOTES, TFDS_VERSION: V23_RELEASE_NOTE}
    DESCRIPTION = "ColliderML v23 ttbar with no pileup. Reconstructed tracks, CLUE clusters and the NERSC PFO baseline."

    def _generate_examples(self, files):
        yield from generate_examples(files, stable_event_keys=True, event_candidates=True)


class CollidermlTtbarFullV23(V23Inputs, CollidermlTtbarFull, skip_registration=True):
    name = CollidermlTtbarFull.name
    VERSION = tfds.core.Version(TFDS_VERSION)
    RELEASE_NOTES = {**CollidermlTtbarFull.RELEASE_NOTES, TFDS_VERSION: V23_RELEASE_NOTE}
    DESCRIPTION = "ColliderML v23 ttbar with no pileup. Tracks, CLUE clusters, raw hits, per-element truth labels and the NERSC PFO baseline."
    EVENT_CANDIDATES = True
