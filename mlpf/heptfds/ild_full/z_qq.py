"""ILD z_qq: tracks, clusters, tracker hits and calorimeter hits with truth labels."""

from mlpf.heptfds.full_utils.builder import CandidateFullBuilder


class IldEdmZQqFull(CandidateFullBuilder):
    DETECTOR = "ild"
    PROCESS = "z_qq"
