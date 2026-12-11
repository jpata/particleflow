"""MAIA vbf_hbb: tracks, clusters, tracker hits and calorimeter hits with truth labels."""

from mlpf.heptfds.full_utils.builder import FullBuilder


class MaiaEdmVbfHbbFull(FullBuilder):
    DETECTOR = "maia"
    PROCESS = "vbf_hbb"
