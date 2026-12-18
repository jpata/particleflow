"""IDEA z_tautau: tracks, clusters, tracker hits and calorimeter hits with truth labels."""

from mlpf.heptfds.full_utils.builder import CandidateFullBuilder


class IdeaEdmZTautauFull(CandidateFullBuilder):
    DETECTOR = "idea"
    PROCESS = "z_tautau"
