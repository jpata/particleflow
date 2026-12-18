"""ILD z_tautau: tracks, clusters, tracker hits and calorimeter hits with truth labels."""

from mlpf.heptfds.full_utils.builder import CandidateFullBuilder


class IldEdmZTautauFull(CandidateFullBuilder):
    DETECTOR = "ild"
    PROCESS = "z_tautau"
