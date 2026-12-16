"""CLD ttbar: tracks, clusters, tracker hits and calorimeter hits with truth labels."""

from mlpf.heptfds.full_utils.builder import CandidateFullBuilder


class CldEdmTtbarFull(CandidateFullBuilder):
    DETECTOR = "cld"
    PROCESS = "ttbar"
