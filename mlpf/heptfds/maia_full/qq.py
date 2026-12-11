"""MAIA qq: tracks, clusters, tracker hits and calorimeter hits with truth labels."""

from mlpf.heptfds.full_utils.builder import FullBuilder


class MaiaEdmQqFull(FullBuilder):
    DETECTOR = "maia"
    PROCESS = "qq"
