"""ILD qq: tracks, clusters, tracker hits and calorimeter hits with truth labels."""

from mlpf.heptfds.full_utils.builder import CandidateFullBuilder


class IldEdmQqFull(CandidateFullBuilder):
    DETECTOR = "ild"
    PROCESS = "qq"
