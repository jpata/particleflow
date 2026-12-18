"""CLD ww_fullhad: tracks, clusters, tracker hits and calorimeter hits with truth labels."""

from mlpf.heptfds.full_utils.builder import CandidateFullBuilder


class CldEdmWwFullhadFull(CandidateFullBuilder):
    DETECTOR = "cld"
    PROCESS = "ww_fullhad"
