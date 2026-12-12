"""CMS Phase-2 Photon + jet without pileup, truth-graph targets."""

import os

import cms_utils_phase2
import numpy as np

import tensorflow_datasets as tfds

X_FEATURES = cms_utils_phase2.X_FEATURES
Y_FEATURES = cms_utils_phase2.Y_FEATURES

_DESCRIPTION = """
Photon + jet events without pileup in the Phase-2 detector, generated with CMSSW and full detector simulation.

Targets come from the truth-graph postprocessing in mlpf/data/cms/postprocessing_truth.py.
The inputs are tracks, GSF tracks, barrel ECAL and HCAL clusters, HGCal tracksters and HF clusters
with kinematic features only; the remaining Run-3 input columns are zero and ycand is empty.
"""


class CmsPfPhase2PhotonjetNopu(tfds.core.GeneratorBasedBuilder):
    """DatasetBuilder for cms_pf_phase2_photonjet_nopu dataset."""

    VERSION = tfds.core.Version(os.environ.get("TFDS_VERSION", "0.1.0"))
    RELEASE_NOTES = {
        "0.1.0": "First version: CMSSW_20_1_0_pre5 truth-graph NanoAOD with HF, kinematic inputs only",
    }
    MANUAL_DOWNLOAD_INSTRUCTIONS = """
    Run mlpf/data/cms/postprocessing_truth.py on every production chunk and put the pickles in <manual_dir>/photonjet_nopu/.
    """

    BUILDER_CONFIGS = [tfds.core.BuilderConfig(name="1")]

    def __init__(self, *args, **kwargs):
        kwargs["file_format"] = tfds.core.FileFormat.ARRAY_RECORD
        super(CmsPfPhase2PhotonjetNopu, self).__init__(*args, **kwargs)

    def _info(self) -> tfds.core.DatasetInfo:
        """Returns the dataset metadata."""
        return tfds.core.DatasetInfo(
            builder=self,
            description=_DESCRIPTION,
            features=tfds.features.FeaturesDict(
                {
                    "X": tfds.features.Tensor(shape=(None, len(X_FEATURES)), dtype=np.float32),
                    "ytarget": tfds.features.Tensor(shape=(None, len(Y_FEATURES)), dtype=np.float32),
                    "ycand": tfds.features.Tensor(shape=(None, len(Y_FEATURES)), dtype=np.float32),
                    "genmet": tfds.features.Scalar(dtype=np.float32),
                    "genjets": tfds.features.Tensor(shape=(None, 4), dtype=np.float32),
                    "targetjets": tfds.features.Tensor(shape=(None, 4), dtype=np.float32),
                    "pythia": tfds.features.Tensor(shape=(None, 5), dtype=np.float32),
                }
            ),
            homepage="https://github.com/jpata/particleflow",
            metadata=tfds.core.MetadataDict(x_features=X_FEATURES, y_features=Y_FEATURES),
        )

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        """Returns SplitGenerators."""
        return cms_utils_phase2.split_sample(dl_manager.manual_dir / "photonjet_nopu")

    def _generate_examples(self, files):
        return cms_utils_phase2.generate_examples(files)
