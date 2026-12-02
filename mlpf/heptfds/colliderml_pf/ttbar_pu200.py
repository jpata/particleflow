import os
from pathlib import Path

import tensorflow_datasets as tfds

from mlpf.heptfds.colliderml_pf.ttbar import CollidermlTtbarNopuPf

_DESCRIPTION = """
ColliderML Release 1 (ttbar with ~200 pileup interactions) converted for MLPF training.
Clustered view: reconstructed ACTS tracks + CLUE clusters derived from raw calo hits.
Pileup membership is carried per target/gen particle in the `ispu` feature.
"""

# versions whose targets need a non-default converter setting, as recorded in the parquet metadata
# (postprocessing._assignment_tag): the build refuses parquet written with another setting
TARGET_ASSIGNMENT = {"1.6.0": b"majority_deposit+same_origin-v1"}


def check_target_assignment(manual_dir: Path, expected: bytes) -> None:
    """Raise unless every parquet file in manual_dir was converted with the expected target assignment."""
    import pyarrow.parquet as pq

    files = sorted(Path(manual_dir).glob("*.parquet"))
    bad = [f.name for f in files if (pq.read_metadata(f).metadata or {}).get(b"mlpf.target_assignment") != expected]
    if bad:
        raise ValueError(
            f"{len(bad)} of {len(files)} parquet files in {manual_dir} were not converted with target assignment "
            f"{expected.decode()} (e.g. {bad[0]}); convert with --assignment majority_deposit --merge-policy same_origin"
        )


class CollidermlTtbarPu200Pf(CollidermlTtbarNopuPf):
    """ttbar_pu200 variant: identical schema and split logic to CollidermlTtbarNopuPf.

    Only the dataset name (derived from the class name) and the description differ; the
    manual_dir content (converted parquet under clue/ttbar_pu200/) drives the data.
    """

    DESCRIPTION = _DESCRIPTION
    VERSION = tfds.core.Version(os.environ.get("TFDS_VERSION", "1.6.0"))
    RELEASE_NOTES = {
        "1.3.0": "Bipartite track/cluster assignment majority_energy: majority-owned tracks only, then a cluster matching with an energy score.",
        "1.0.0": "Prepared 2026-10-06 from parquet converted with the tuned pu200 clustering "
        "(bfs, merge-frac 0, radii ECAL 16.25 mm / HCAL 36 mm).",
        "1.1.0": "CLUE clustering (converter --algorithm clue --clue-preset pu200).",
        "1.2.0": "Surrogate ancestors in the truth (key4hep parity): generator-decayed particles that "
        "interacted before decaying become targets, recovering their deposits. Clustering as in 1.1.0.",
        "1.4.0": "Pileup truth: ispu is the pileup share of the target energy (fractional for targets merging "
        "hard-scatter and pileup particles); genmet/genjets restricted to the hard scatter, the previous ones kept as "
        "genmet_withpu/genjets_withpu; new features event_id and pufrac (pileup fraction of each element).",
        "1.5.0": "Out-of-acceptance truth: particles beyond |eta| > 3.5 are no longer targets.",
        "1.6.0": "Deposit-greedy cluster assignment (converter --assignment majority_deposit --merge-policy same_origin): "
        "a trackless particle keeps the cluster holding most of its deposit instead of being moved to make room for a "
        "particle that barely deposited there, and particles left without an input merge only into a target of the same "
        "origin (hard scatter / pileup), otherwise dropped, so ispu is binary.",
    }

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        expected = TARGET_ASSIGNMENT.get(str(self.version))
        if expected is not None:
            check_target_assignment(Path(dl_manager.manual_dir), expected)
        return super()._split_generators(dl_manager)
