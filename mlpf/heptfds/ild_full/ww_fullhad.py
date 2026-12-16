"""ILD ww_fullhad: tracks, clusters, tracker hits and calorimeter hits with truth labels."""

from mlpf.heptfds.full_utils.builder import CandidateFullBuilder


class IldEdmWwFullhadFull(CandidateFullBuilder):
    DETECTOR = "ild"
    PROCESS = "ww_fullhad"
