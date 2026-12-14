"""CMS Phase-2 photon + jet, no pileup: tracks and clusters with truth-graph target particles."""

from mlpf.heptfds.full_utils.builder import FullBuilder


class CmsPhase2PhotonjetNopuFull(FullBuilder):
    DETECTOR = "cms"
    PROCESS = "phase2_photonjet_nopu"
