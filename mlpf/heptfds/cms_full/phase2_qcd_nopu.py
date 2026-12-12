"""CMS Phase-2 QCDForPF, no pileup: tracks and clusters with truth-graph target particles."""

from mlpf.heptfds.full_utils.builder import FullBuilder


class CmsPhase2QcdNopuFull(FullBuilder):
    DETECTOR = "cms"
    PROCESS = "phase2_qcd_nopu"
