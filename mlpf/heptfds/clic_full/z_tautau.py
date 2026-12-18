"""CLIC z_tautau: tracks, clusters, tracker hits and calorimeter hits with truth labels."""

from mlpf.heptfds.full_utils.builder import CandidateFullBuilder


class ClicEdmZTautauFull(CandidateFullBuilder):
    DETECTOR = "clic"
    PROCESS = "z_tautau"
