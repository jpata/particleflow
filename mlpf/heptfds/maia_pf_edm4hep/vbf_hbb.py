"""MAIA vector-boson-fusion Higgs to bb sample in the shared EDM4hep track/cluster tensor schema."""

import tensorflow_datasets as tfds

from mlpf.heptfds.maia_pf_edm4hep.builder import MaiaPfBuilder


class MaiaEdmVbfHbbPf(MaiaPfBuilder):
    VERSION = tfds.core.Version("1.4.0")
    RELEASE_NOTES = {
        "1.4.0": "First version, in the schema of maia_edm_ttbar_pf 1.4.0 (MuColl v3.2 reconstruction, track dEdx from the tracker hits).",
    }
    DESCRIPTION = (
        "MAIA muon-collider mu+mu- -> H nu nubar (W+W- fusion), H -> bb at 10 TeV: reconstructed tracks/clusters and "
        "particle-flow targets/candidates."
    )
    MANUAL_DOWNLOAD_INSTRUCTIONS = """
    Produce with scripts/go.sh of https://github.com/alexandertuna/maia_mlpf_datasets and
    MAIA_MLPF_PROCESS=vbf_hbb (Pythia8 card config/gen/p8_mumu_vbf_hbb_ecm10000.cmd), which converts the
    MuColl v3.2 reconstruction with mlpf.data.key4hep.postprocessing --detector maia.
    Supply the parquet files directly in manual_dir. Config 10 supports
    two files with disjoint events (one train and one test file).
    """
