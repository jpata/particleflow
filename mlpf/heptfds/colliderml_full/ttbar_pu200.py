"""ColliderML ttbar, pileup 200: tracks, clusters, tracker hits and calorimeter hits with truth labels."""

from mlpf.heptfds.colliderml_full.ttbar import CollidermlTtbarFull


class CollidermlTtbarPu200Full(CollidermlTtbarFull):
    PROCESS = "ttbar_pu200"
