"""IDEA qq: tracks, clusters, tracker hits and calorimeter hits with truth labels."""

from mlpf.heptfds.full_utils.builder import CandidateFullBuilder


class IdeaEdmQqFull(CandidateFullBuilder):
    DETECTOR = "idea"
    PROCESS = "qq"
