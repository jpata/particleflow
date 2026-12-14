"""CMS Phase-2 Z to tau tau (hadronic), no pileup: tracks and clusters with truth-graph target particles."""

from mlpf.heptfds.full_utils.builder import FullBuilder


class CmsPhase2ZttNopuFull(FullBuilder):
    DETECTOR = "cms"
    PROCESS = "phase2_ztt_nopu"
