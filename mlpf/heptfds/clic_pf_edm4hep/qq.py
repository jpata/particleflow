import os
from pathlib import Path

import numpy as np
from mlpf.heptfds.edm4hep_utils.utils_pf import X_FEATURES_CL, X_FEATURES_TRK, Y_FEATURES, generate_examples, split_sample, NUM_SPLITS

import tensorflow_datasets as tfds

_DESCRIPTION = """
CLIC EDM4HEP dataset with ee -> gamma/Z* -> quarks at 380GeV.
  - X: reconstructed tracks and clusters, variable number N per event
  - ygen: stable generator particles, zero-padded to N per event
  - ycand: baseline particle flow particles, zero-padded to N per event
"""

_CITATION = """
Pata, Joosep, Wulff, Eric, Duarte, Javier, Mokhtar, Farouk, Zhang, Mengke, Girone, Maria, & Southwick, David. (2023).
Simulated datasets for detector and particle flow reconstruction: CLIC detector (1.1) [Data set].
Zenodo. https://doi.org/10.5281/zenodo.8260741
"""


class ClicEdmQqPf(tfds.core.GeneratorBasedBuilder):
    DESCRIPTION = _DESCRIPTION
    PROCESS_NAME = "p8_ee_qq_ecm380"
    VERSION = tfds.core.Version(os.environ.get("TFDS_VERSION", "3.5.0"))
    SUPPORTED_VERSIONS = [tfds.core.Version("3.4.0")]
    RELEASE_NOTES = {
        "3.5.0": "Key4hep v1.4.0 release with 1M events per sample; same schema as 3.4.0.",
        "3.4.0": "Regenerated with key4hep-sim v1.4.0 and stable Key4hep 2026-04-08 for the 50k-event campaign.",
        "1.0.0": "Initial release.",
        "1.1.0": "update stats, move to 380 GeV",
        "1.2.0": "sin cos as separate features",
        "1.3.0": "Update stats to ~1M events",
        "1.3.1": "Update stats to ~2M events",
        "1.4.0": "Fix ycand matching",
        "1.5.0": "Regenerate with ARRAY_RECORD",
        "2.0.0": "Add ispu, genjets, genmet; disable genjet_idx; truth def not based on gp.status==1",
        "2.1.0": "Bump dataset size",
        "2.2.0": "New target definition, fix truth jets, add targetjets and jet idx",
        "2.3.0": "Fix target/truth momentum, st=1 more inclusive: PR352",
        "2.5.0": "Use 10 splits, skip 2.4.0 to unify with CMS datasets",
        "3.0.0": "New generation with v1.2.4_key4hep_2025-05-29_CLIC_819e4e",
        "3.1.0": "New generation with v1.2.5_key4hep_2025-05-29 500k events",
        "3.2.0": "add particle_number to Y_FEATURES",
        "3.2.1": "Updated target and truth definitions and corrected postprocessing energy accounting",
        "3.3.0": "Add num_muon_hits and energy_muon cluster features (#511); input width 17 -> 19, regenerate",
    }
    MANUAL_DOWNLOAD_INSTRUCTIONS = """
    For the raw input files in ROOT EDM4HEP format, please see the citation above.

    The processed tensorflow_dataset can also be downloaded from:
    rsync -r --progress lxplus.cern.ch:/eos/user/j/jpata/mlpf/clic_edm4hep/ ./
    """

    # create configs 1 ... NUM_SPLITS + 1 that allow to parallelize the dataset building
    BUILDER_CONFIGS = [tfds.core.BuilderConfig(name=str(group)) for group in range(1, NUM_SPLITS + 1)]

    def __init__(self, *args, **kwargs):
        kwargs["file_format"] = tfds.core.FileFormat.ARRAY_RECORD
        super(ClicEdmQqPf, self).__init__(*args, **kwargs)

    def _info(self) -> tfds.core.DatasetInfo:
        """Returns the dataset metadata."""
        return tfds.core.DatasetInfo(
            builder=self,
            description=self.DESCRIPTION,
            features=tfds.features.FeaturesDict(
                {
                    "X": tfds.features.Tensor(
                        shape=(
                            None,
                            max(len(X_FEATURES_TRK), len(X_FEATURES_CL)),
                        ),
                        dtype=np.float32,
                    ),
                    "ytarget": tfds.features.Tensor(shape=(None, len(Y_FEATURES)), dtype=np.float32),
                    "ycand": tfds.features.Tensor(shape=(None, len(Y_FEATURES)), dtype=np.float32),
                    "genmet": tfds.features.Scalar(dtype=np.float32),
                    "genjets": tfds.features.Tensor(shape=(None, 4), dtype=np.float32),
                    "targetjets": tfds.features.Tensor(shape=(None, 4), dtype=np.float32),
                }
            ),
            homepage="https://github.com/jpata/particleflow",
            citation=_CITATION,
            metadata=tfds.core.MetadataDict(
                x_features_track=X_FEATURES_TRK,
                x_features_cluster=X_FEATURES_CL,
                y_features=Y_FEATURES,
            ),
        )

    # Abstract method needs to be specified
    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        path = dl_manager.manual_dir
        return split_sample(Path(path / self.PROCESS_NAME), self.builder_config, num_splits=NUM_SPLITS)

    # Abstract method needs to be specified
    def _generate_examples(self, files):
        return generate_examples(files)
