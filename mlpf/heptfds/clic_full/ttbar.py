"""CLIC ttbar: tracks, clusters, tracker hits and calorimeter hits with truth labels."""

from mlpf.heptfds.full_utils.builder import CandidateFullBuilder


class ClicEdmTtbarFull(CandidateFullBuilder):
    DETECTOR = "clic"
    PROCESS = "ttbar"
