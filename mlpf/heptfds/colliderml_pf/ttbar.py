import os
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds

from mlpf.heptfds.colliderml_utils.utils import NUM_SPLITS, generate_examples, split_sample

_DESCRIPTION = """
ColliderML Release 1 (ttbar, no pileup) converted for MLPF training.
Clustered view: reconstructed ACTS tracks + CLUE clusters derived from raw calo hits.
"""

_CITATION = """
Elitez, Murnane, Gessinger et al. (2025). ColliderML: The First Release of an
OpenDataDetector High-Luminosity Physics Benchmark Dataset. arXiv:2512.15230.
DOI 10.57967/hf/7269. CC-BY-4.0.
"""

# X layout must match X_FEATURES[Dataset.COLLIDERML] in mlpf/conf.py
_X_FEATURES = [
    "type | elemtype",
    "pt | et",
    "eta | eta",
    "sin_phi | sin_phi",
    "cos_phi | cos_phi",
    "p | energy",
    "d0 | position.x",
    "z0 | position.y",
    "theta | position.z",
    "qop | iTheta",
    "tanLambda | energy_ecal",
    "omega | energy_hcal",
    "radiusOfInnermostHit | energy_other",
    "n_meas | num_hits",
    "Null | sigma_x",
    "Null | sigma_y",
    "Null | sigma_z",
]
assert len(_X_FEATURES) == 17

# versions whose targets need a specific converter setting, as recorded in the parquet metadata
# (postprocessing._assignment_tag): the build refuses parquet written with another setting
TARGET_ASSIGNMENT = {"1.5.0": b"majority_energy-v1", "1.6.0": b"majority_deposit+same_origin-v1"}
RELEASE_NOTE_1_6_0 = (
    "Deposit-greedy cluster assignment, now the converter default (--assignment majority_deposit --merge-policy "
    "same_origin): a trackless particle keeps the cluster holding most of its deposit instead of being moved to make "
    "room for a particle that barely deposited there, and particles left without an input merge only into a target of "
    "the same origin (hard scatter / pileup), otherwise dropped, so ispu is binary. Examples are keyed by source event ID."
)


def check_target_assignment(manual_dir: Path, expected: bytes) -> None:
    """Raise unless every parquet file in manual_dir was converted with the expected target assignment."""
    import pyarrow.parquet as pq

    files = sorted(Path(manual_dir).glob("*.parquet"))
    bad = [f.name for f in files if (pq.read_metadata(f).metadata or {}).get(b"mlpf.target_assignment") != expected]
    if bad:
        assignment, _, merge_policy = expected.decode().removesuffix("-v1").partition("+")
        raise ValueError(
            f"{len(bad)} of {len(files)} parquet files in {manual_dir} were not converted with target assignment "
            f"{expected.decode()} (e.g. {bad[0]}); reconvert them with "
            f"--assignment {assignment} --merge-policy {merge_policy or 'any'}"
        )


class CollidermlTtbarNopuPf(tfds.core.GeneratorBasedBuilder):
    VERSION = tfds.core.Version(os.environ.get("TFDS_VERSION", "1.6.0"))
    RELEASE_NOTES = {
        "1.3.0": "Bipartite track/cluster assignment majority_energy: majority-owned tracks only, then a cluster matching with an energy score.",
        "1.0.0": "Initial release (bfs_merge clustering, merge-frac 0.25, radii ECAL 25 mm / HCAL 90 mm).",
        "1.1.0": "CLUE clustering (converter --algorithm clue --clue-preset pu0, i.e. the CLUE defaults).",
        "1.2.0": "Surrogate ancestors in the truth (key4hep parity): generator-decayed particles that "
        "interacted before decaying become targets, recovering their deposits. Clustering as in 1.1.0.",
        "1.4.0": "Pileup truth: ispu is the pileup share of the target energy (fractional for targets merging "
        "hard-scatter and pileup particles); genmet/genjets restricted to the hard scatter, the previous ones kept as "
        "genmet_withpu/genjets_withpu; new features event_id and pufrac (pileup fraction of each element).",
        "1.5.0": "Out-of-acceptance truth: particles beyond |eta| > 3.5 are no longer targets.",
        "1.6.0": RELEASE_NOTE_1_6_0,
    }
    DESCRIPTION = _DESCRIPTION
    MANUAL_DOWNLOAD_INSTRUCTIONS = """
    ColliderML release 1 is downloaded on Ceph under
    /mnt/ceph/users/ewulff/data/colliderml/CERN__ColliderML-Release-1/ at pinned revision
    64c3d2f112df3d5d20979d22da7cfdff13e10c4b. The intermediate MLPF parquet is produced by
    `python3 -m mlpf.data.colliderml.postprocessing --input <source_dir> --outpath <dir>`
    which this builder consumes from `dl_manager.manual_dir` via tfds's standard manual-dir
    convention.
    """

    BUILDER_CONFIGS = [tfds.core.BuilderConfig(name=str(group)) for group in range(1, NUM_SPLITS + 1)]

    def __init__(self, *args, **kwargs):
        kwargs["file_format"] = tfds.core.FileFormat.ARRAY_RECORD
        super(CollidermlTtbarNopuPf, self).__init__(*args, **kwargs)

    def _info(self) -> tfds.core.DatasetInfo:
        return tfds.core.DatasetInfo(
            builder=self,
            description=self.DESCRIPTION,
            features=tfds.features.FeaturesDict(
                {
                    "X": tfds.features.Tensor(shape=(None, 17), dtype=np.float32),
                    "ytarget": tfds.features.Tensor(shape=(None, 14), dtype=np.float32),
                    "ycand": tfds.features.Tensor(shape=(None, 14), dtype=np.float32),
                    # gen reference of the hard scatter (the *_withpu ones below include pileup)
                    "genmet": tfds.features.Scalar(dtype=np.float32),
                    "genjets": tfds.features.Tensor(shape=(None, 4), dtype=np.float32),
                    "targetjets": tfds.features.Tensor(shape=(None, 4), dtype=np.float32),
                    # pileup truth: release event_id, pileup fraction of each element of X,
                    # gen reference including pileup
                    "event_id": tfds.features.Scalar(dtype=np.int64),
                    "pufrac": tfds.features.Tensor(shape=(None,), dtype=np.float32),
                    "genmet_withpu": tfds.features.Scalar(dtype=np.float32),
                    "genjets_withpu": tfds.features.Tensor(shape=(None, 4), dtype=np.float32),
                }
            ),
            homepage="https://github.com/jpata/particleflow",
            citation=_CITATION,
            metadata=tfds.core.MetadataDict(x_features=_X_FEATURES),
        )

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        expected = TARGET_ASSIGNMENT.get(str(self.version))
        if expected is not None:
            check_target_assignment(Path(dl_manager.manual_dir), expected)
        return split_sample(Path(dl_manager.manual_dir), self.builder_config, num_splits=NUM_SPLITS, gen_fn=self._generate_examples)

    def _generate_examples(self, files):
        return generate_examples(files, stable_event_keys=str(self.version) == "1.6.0")
