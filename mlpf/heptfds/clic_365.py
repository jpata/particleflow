"""Builder bases for the energy-qualified CLIC 365 GeV datasets."""

import tensorflow_datasets as tfds

from mlpf.heptfds.clic_pf_edm4hep.qq import ClicEdmQqPf
from mlpf.heptfds.full_utils.builder import CandidateFullBuilder


class Clic365Pf(ClicEdmQqPf, skip_registration=True):
    VERSION = tfds.core.Version("3.5.0")
    RELEASE_NOTES = {"3.5.0": "365 GeV, Key4hep v1.4.0, detector-specific seeds, 1M-event campaign."}
    MANUAL_DOWNLOAD_INSTRUCTIONS = "Produce the 365 GeV sample with the direct Key4hep workflow."

    def _info(self):
        info = super()._info()
        info.metadata["cms_energy_gev"] = 365
        return info


class Clic365Full(CandidateFullBuilder, skip_registration=True):
    DETECTOR = "clic"
    CMS_ENERGY_GEV = 365
    RELEASE_NOTES = {
        **CandidateFullBuilder.RELEASE_NOTES,
        "1.1.0": "365 GeV, Key4hep v1.4.0, detector-specific seeds, 1M-event campaign.",
    }
