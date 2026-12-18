"""IDEA z_qq: tracks, clusters, tracker hits and calorimeter hits with truth labels."""

from mlpf.heptfds.full_utils.builder import CandidateFullBuilder


class IdeaEdmZQqFull(CandidateFullBuilder):
    DETECTOR = "idea"
    PROCESS = "z_qq"
