"""CMS Phase-2 ttbar, no pileup: tracks and clusters with truth-graph target particles."""

from mlpf.heptfds.full_utils.builder import FullBuilder


class CmsPhase2TtbarNopuFull(FullBuilder):
    DETECTOR = "cms"
    PROCESS = "phase2_ttbar_nopu"
