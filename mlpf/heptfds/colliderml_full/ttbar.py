"""ColliderML ttbar, no pileup: tracks, clusters, tracker hits and calorimeter hits with truth labels."""

import tensorflow_datasets as tfds

from mlpf.heptfds.full_utils.builder import FullBuilder


class CollidermlTtbarFull(FullBuilder):
    VERSION = tfds.core.Version("1.1.0")
    RELEASE_NOTES = {
        **FullBuilder.RELEASE_NOTES,
        "1.1.0": "Restore particle truth azimuth and recluster the full-view truth jets.",
    }
    DETECTOR = "colliderml"
    PROCESS = "ttbar"
