# This file contains the structure of the MLPF configuration and some generic defaults.
# Dataset-specific overrides are in particleflow_spec.yaml
from pydantic import BaseModel, Field, ConfigDict, ValidationInfo, model_validator
from typing import List, Optional, Dict, Any, Tuple, Literal
from dataclasses import dataclass, field, fields
import math
import os

import numpy as np
from enum import Enum
from pathlib import Path
import yaml
from mlpf.batching import DeviceMicrobatchPolicy, GPURequirement
from mlpf.utils import (
    resolve_path,
    load_spec,
    parse_extra_args,
    set_nested_dict,
    _resolve_paths_recursive,
)


class Dataset(Enum):
    CMS = "cms"
    CLIC = "clic"
    CLD = "cld"
    IDEA = "idea"
    ILD = "ild"
    MAIA = "maia"
    CLIC_HITS = "clic_hits"
    CLD_HITS = "cld_hits"
    IDEA_HITS = "idea_hits"
    ILD_HITS = "ild_hits"
    MAIA_HITS = "maia_hits"
    COLLIDERML = "colliderml"
    COLLIDERML_HITS = "colliderml_hits"


HIT_TYPE_DATASETS = frozenset({Dataset.CLD_HITS, Dataset.CLIC_HITS, Dataset.ILD_HITS, Dataset.MAIA_HITS, Dataset.IDEA_HITS, Dataset.COLLIDERML_HITS})


class ModelType(Enum):
    ATTENTION = "attention"
    GNNLSH = "gnnlsh"
    LITEPT = "litept"
    HEPT = "hept"
    HEPTV2 = "heptv2"


class InputEncoding(Enum):
    JOINT = "joint"
    SPLIT = "split"


class LearnedRepresentationMode(Enum):
    LAST = "last"
    CONCAT = "concat"


class BackboneMode(Enum):
    SHARED = "shared"
    SPLIT = "split"


class OutputMode(Enum):
    ELEMENTWISE = "elementwise"
    SET = "set"


class SetQueryInit(Enum):
    LEARNED = "learned"
    INPUT_CONDITIONED = "input-conditioned"


class DatasetSamplerMode(Enum):
    SHARD_CONSECUTIVE = "shard-consecutive"
    INTERLEAVED_SHARDS = "interleaved-shards"
    SEQUENTIAL_STREAM = "sequential-stream"


SOURCE_IDS = {
    "unknown": 0,
    Dataset.CMS.value: 1,
    Dataset.CLIC.value: 2,
    Dataset.CLD.value: 3,
    Dataset.IDEA.value: 4,
    Dataset.COLLIDERML.value: 5,
    Dataset.MAIA.value: 6,
    Dataset.ILD.value: 7,
}
SOURCE_LABELS = {source_id: source_name for source_name, source_id in SOURCE_IDS.items()}

INPUT_TYPE_IDS = {
    "unknown": 0,
    "hits": 1,
    "pf": 2,
    "full": 4,
}
INPUT_TYPE_LABELS = {input_type_id: input_type_name for input_type_name, input_type_id in INPUT_TYPE_IDS.items()}


def dataset_source_id(dataset_name: str) -> int:
    for source_name, source_id in SOURCE_IDS.items():
        if source_name != "unknown" and dataset_name.startswith(f"{source_name}_"):
            return source_id
    return SOURCE_IDS["unknown"]


def dataset_input_type_id(dataset_name: str) -> int:
    # General datasets: the loader reports "hits" instead when only hit kinds are selected.
    if dataset_name.endswith("_full") or "_full:" in dataset_name or "_full/" in dataset_name:
        return INPUT_TYPE_IDS["full"]
    return INPUT_TYPE_IDS["pf"]


def dataset_for_sample(sample_name: str, default: "Dataset") -> "Dataset":
    """Return the Dataset a TFDS sample belongs to, e.g. colliderml_ttbar_nopu_pf -> COLLIDERML."""
    source = SOURCE_LABELS.get(dataset_source_id(sample_name), "unknown")
    if source == "unknown":
        return default
    # Full datasets are read by the raw-hit model family (default element selection: hits).
    if dataset_input_type_id(sample_name) == INPUT_TYPE_IDS["full"]:
        source = f"{source}_hits"
    try:
        return Dataset(source)
    except ValueError:
        return default


def parse_data_dir(values):
    """--data-dir values: one PATH, or one SOURCE=PATH per detector (cld=/a clic=/b)."""
    if values is None or isinstance(values, (str, dict)):
        return values
    if len(values) == 1 and "=" not in values[0]:
        return values[0]
    data_dirs = {}
    for value in values:
        source, separator, path = value.partition("=")
        if not separator or not source or not path:
            raise ValueError(f"--data-dir takes one PATH or one SOURCE=PATH per detector, got {values}")
        data_dirs[source] = path
    return data_dirs


class RegressionMode(Enum):
    DIRECT = "direct"
    ADDITIVE = "additive"
    MULTIPLICATIVE = "multiplicative"
    DIRECT_ELEMTYPE = "direct-elemtype"
    DIRECT_ELEMTYPE_SPLIT = "direct-elemtype-split"
    LINEAR = "linear"
    LINEAR_ELEMTYPE = "linear-elemtype"


class Activation(Enum):
    ELU = "elu"
    RELU = "relu"
    RELU6 = "relu6"
    LEAKYRELU = "leakyrelu"
    GELU = "gelu"


class OptimizerType(Enum):
    ADAMW = "adamw"
    LAMB = "lamb"
    SGD = "sgd"


class LRSchedule(Enum):
    CONSTANT = "constant"
    ONECYCLE = "onecycle"
    COSINEDECAY = "cosinedecay"
    REDUCE_LR_ON_PLATEAU = "reduce_lr_on_plateau"
    WSD = "wsd"


class WSDDecayShape(Enum):
    LINEAR = "linear"
    SQRT = "sqrt"  # 1 - sqrt(progress)
    COSINE = "cosine"


class AttentionType(Enum):
    MATH = "math"
    FLASH = "flash"
    SIMPLE = "simple"


class KernelType(Enum):
    GAUSSIAN = "gaussian"
    ATTENTION = "attention"


# Tracker hit collection -> (its reco -> sim hit relation, its SimTrackerHit collection).
# Marlin-based key4hep productions (CLIC, CLD):
KEY4HEP_TRACKER_HITS = {
    "ITrackerHits": ("InnerTrackerBarrelHitsRelations", "InnerTrackerBarrelCollection"),
    "ITrackerEndcapHits": ("InnerTrackerEndcapHitsRelations", "InnerTrackerEndcapCollection"),
    "OTrackerHits": ("OuterTrackerBarrelHitsRelations", "OuterTrackerBarrelCollection"),
    "OTrackerEndcapHits": ("OuterTrackerEndcapHitsRelations", "OuterTrackerEndcapCollection"),
    "VXDEndcapTrackerHits": ("VXDEndcapTrackerHitRelations", "VertexEndcapCollection"),
    "VXDTrackerHits": ("VXDTrackerHitRelations", "VertexBarrelCollection"),
}
# MAIA with MuColl v3.2 (MAIAConfig, Common/tracker_collections.py):
MAIA_TRACKER_HITS = {
    f"{prefix}Hits": (f"{prefix}HitsRelations", sim)
    for prefix, sim in (
        ("VXDBarrel", "VertexBarrelCollection"),
        ("VXDEndcap", "VertexEndcapCollection"),
        ("ITBarrel", "InnerTrackerBarrelCollection"),
        ("ITEndcap", "InnerTrackerEndcapCollection"),
        ("OTBarrel", "OuterTrackerBarrelCollection"),
        ("OTEndcap", "OuterTrackerEndcapCollection"),
    )
}
# MAIA with MuColl v2.9 (Marlin, converted from LCIO):
MAIA_V29_TRACKER_HITS = {
    f"{prefix}TrackerHits": (f"{prefix}TrackerHitsRelations", sim)
    for prefix, sim in (
        ("IB", "InnerTrackerBarrelCollection"),
        ("IE", "InnerTrackerEndcapCollection"),
        ("OB", "OuterTrackerBarrelCollection"),
        ("OE", "OuterTrackerEndcapCollection"),
        ("VB", "VertexBarrelCollection"),
        ("VE", "VertexEndcapCollection"),
    )
}
# MAIA's CalohitMCTruthLink links the digitised calorimeter hits, while the clusters reference the
# reconstructed ones, which are the same cells in the same order.
MAIA_CALO_LINK_COLLECTIONS = {f"{calo}CollectionDigi": f"{calo}CollectionRec" for calo in ("EcalBarrel", "EcalEndcap", "HcalBarrel", "HcalEndcap")}
MAIA_CALO_HITS = [f"{calo}CollectionRec" for calo in ("EcalBarrel", "EcalEndcap", "HcalBarrel", "HcalEndcap")]
# MAIA v3.2 tracker hit collection -> (sensitive silicon thickness in mm, "barrel" or "endcap"), from k4geo
# MuColl/MAIA/compact/MAIA_v0: 50 um in the vertex detector, 100 um in the inner and outer trackers.
MAIA_DEDX_SENSORS = {
    f"{system}{part}Hits": (thickness, part.lower())
    for system, thickness in (("VXD", 0.05), ("IT", 0.1), ("OT", 0.1))
    for part in ("Barrel", "Endcap")
}


class EDM4HEP:
    @dataclass
    class HitFeatures:
        elemtype: Any
        et: Any
        eta: Any
        sin_phi: Any
        cos_phi: Any
        energy: Any
        position_x: Any
        position_y: Any
        position_z: Any
        time: Any
        subdetector: Any
        type: Any
        system: Any
        side: Any
        layer: Any

        @classmethod
        def get_names(cls):
            return [f.name.replace("position_", "position.") for f in fields(cls)]

    @dataclass
    class TrackFeatures:
        elemtype: Any
        pt: Any
        eta: Any
        sin_phi: Any
        cos_phi: Any
        p: Any
        chi2: Any
        ndf: Any
        dEdx: Any
        dEdxError: Any
        radiusOfInnermostHit: Any
        tanLambda: Any
        D0: Any
        omega: Any
        Z0: Any
        time: Any

        @classmethod
        def get_names(cls):
            return [f.name for f in fields(cls)]

    # Track columns a detector can append after TrackFeatures (Detector.track_ecal_entry): the
    # (eta, phi) of the track state at the calorimeter seen from the origin, named as on CMS.
    ECAL_ENTRY_TRACK_FEATURES = ("eta_ecal", "phi_ecal")

    @dataclass
    class ClusterFeatures:
        elemtype: Any
        et: Any
        eta: Any
        sin_phi: Any
        cos_phi: Any
        energy: Any
        position_x: Any
        position_y: Any
        position_z: Any
        iTheta: Any
        energy_ecal: Any
        energy_hcal: Any
        energy_other: Any
        num_hits: Any
        sigma_x: Any
        sigma_y: Any
        sigma_z: Any
        # Muon-system hits in the cluster, selected by collection (Detector.muon_collections).
        # Appended last so the existing columns keep their indices.
        num_muon_hits: Any
        energy_muon: Any

        @classmethod
        def get_names(cls):
            return [f.name.replace("position_", "position.") for f in fields(cls)]

    @dataclass
    class Detector:
        """Detector scenario configuration for key4hep post-processing and validation."""

        name: str
        b_field: float
        hit_collections: List[str]
        # Tracker hits are decoded into system/side/layer from the per-collection
        # CellIDEncoding in the podio metadata, and a missing encoding is an error. Files
        # converted from LCIO carry no collection metadata at all, so detectors produced that
        # way opt out and get zeros for those three fields instead.
        require_cellid_encoding: bool = True
        # Hit collections from the muon system. Cluster muon features count these by
        # collection rather than by subdetector, because subdetector 2 also holds other
        # systems (LumiCal on CLIC).
        muon_collections: Tuple[str, ...] = ()
        # Collection names; the defaults are those of the Marlin-based CLIC and CLD productions.
        mc_collection: str = "MCParticles"
        track_collection: str = "SiTracks_Refitted"
        # A subset of track_collection holding the tracks to use, the ones Pandora used; "" for all.
        track_subset: str = ""
        # Track -> MCParticle links, weighted by the fraction of the track's hits.
        track_truth_collection: str = "SiTracksMCTruthLink"
        # Tracker hit collection -> (reco -> sim relation, SimTrackerHit collection); None for KEY4HEP_TRACKER_HITS.
        tracker_relations: Optional[Dict[str, Tuple[str, str]]] = None
        # dEdx comes from a <track_collection>_dQdx collection; without one it is 0.
        track_has_dqdx: bool = True
        # Collections CalohitMCTruthLink links from -> the index-aligned collections the clusters reference.
        calohit_link_collections: Dict[str, str] = field(default_factory=dict)
        # Tracker hit collection -> (sensor thickness in mm, "barrel" or "endcap"). If set, dEdx and dEdxError
        # are the truncated mean of the track's hit energy per path length through the sensor and its error,
        # instead of a dQdx collection (see track_dedx_from_hits).
        track_dedx_sensors: Dict[str, Tuple[float, str]] = field(default_factory=dict)
        # Reco -> SimCalorimeterHit relations to follow for hit collections that CalohitMCTruthLink
        # does not cover; the sim hits' CaloHitContributions name the MCParticles and their energies.
        hit_truth_relations: Tuple[str, ...] = ()
        # Append the track state at the calorimeter as ECAL_ENTRY_TRACK_FEATURES. In a strong field a
        # track enters the calorimeter, where its clusters are, far from its vertex direction.
        track_ecal_entry: bool = False
        # Cluster eta/phi from the centre of gravity instead of Pandora's iTheta/phi, which is the
        # inertia axis of the hits: a shower direction, not where the cluster is.
        cluster_angles_from_position: bool = False
        # Target-to-track/cluster assignment rule of assign_genparticles_to_obj_and_merge.
        target_assignment: str = "greedy"

        def track_feature_names(self) -> List[str]:
            extra = list(EDM4HEP.ECAL_ENTRY_TRACK_FEATURES) if self.track_ecal_entry else []
            return EDM4HEP.TrackFeatures.get_names() + extra

    # Registry of supported key4hep detector scenarios. Add new detectors here;
    # mlpf/data/key4hep/postprocessing.py and tests/validate_parquet.py pick up
    # the B-field and hit collections from this configuration.
    DETECTORS = {
        "ild": Detector(
            name="ild",
            b_field=2.0,
            hit_collections=[
                "EcalBarrelCollectionRec",
                "EcalBarrelCollectionGapHits",
                "EcalEndcapsCollectionRec",
                "EcalEndcapsCollectionGapHits",
                "EcalEndcapRingCollectionRec",
                "HcalBarrelCollectionRec",
                "HcalEndcapsCollectionRec",
                "HcalEndcapRingCollectionRec",
                "MUON",
                "LCAL",
                "LHCAL",
                "VertexBarrelTrackerHits",
                "VertexEndcapTrackerHits",
                "InnerTrackerBarrelHits",
                "InnerTrackerEndcapHits",
                "TPCTrackerHits",
                "SETSpacePoints",
            ],
            muon_collections=("MUON",),
            track_collection="MarlinTrkTracks",
            track_has_dqdx=False,
            # Wrapped Marlin reconstruction loses collection CellIDEncoding
            # metadata. This qualification exposes PF inputs only.
            require_cellid_encoding=False,
            track_truth_collection="MarlinTrkTracksMCTruthLink",
            tracker_relations={
                "VertexBarrelTrackerHits": (
                    "VertexBarrelTrackerHitRelations",
                    "VertexBarrelCollection",
                ),
                "VertexEndcapTrackerHits": (
                    "VertexEndcapTrackerHitRelations",
                    "VertexEndcapCollection",
                ),
                "InnerTrackerBarrelHits": (
                    "InnerTrackerBarrelHitRelations",
                    "InnerTrackerBarrelCollection",
                ),
                "InnerTrackerEndcapHits": (
                    "InnerTrackerEndcapHitRelations",
                    "InnerTrackerEndcapCollection",
                ),
                "TPCTrackerHits": ("TPCTrackerHitRelations", "TPCCollection"),
                "SETSpacePoints": ("SETSpacePointRelations", "SETCollection"),
            },
        ),
        "idea": Detector(
            name="idea",
            b_field=2.0,
            # The initial IDEA PF proof of concept consumes truth-seeded tracks
            # and topological clusters directly, without storing detector hits.
            hit_collections=[],
        ),
        "clic": Detector(
            name="clic",
            b_field=4.0,
            hit_collections=[
                "ECALBarrel",
                "ECALEndcap",
                "ECALOther",
                "HCALBarrel",
                "HCALEndcap",
                "HCALOther",
                "MUON",
                "LumiCal_Hits",
                "ITrackerHits",
                "ITrackerEndcapHits",
                "OTrackerHits",
                "OTrackerEndcapHits",
                "VXDTrackerHits",
                "VXDEndcapTrackerHits",
            ],
            muon_collections=("MUON",),
        ),
        "cld": Detector(
            name="cld",
            b_field=2.0,
            hit_collections=[
                "ECALBarrel",
                "ECALEndcap",
                "HCALBarrel",
                "HCALEndcap",
                "HCALOther",
                "MUON",
                "ITrackerHits",
                "ITrackerEndcapHits",
                "OTrackerHits",
                "OTrackerEndcapHits",
                "VXDTrackerHits",
                "VXDEndcapTrackerHits",
            ],
            muon_collections=("MUON",),
        ),
        # MuColl v3.2: Gaudi reconstruction (MAIAConfig digi_reco_steer.py) writing EDM4hep directly
        "maia": Detector(
            name="maia",
            b_field=5.0,
            hit_collections=MAIA_CALO_HITS + ["MuonBarrelHits", "MuonEndcapHits"] + list(MAIA_TRACKER_HITS),
            muon_collections=("MuonBarrelHits", "MuonEndcapHits"),
            # CalohitMCTruthLink covers the calorimeters only, so without this the muon-system hits have
            # no truth contributor at all.
            hit_truth_relations=("MuonBarrelHitsRelations", "MuonEndcapHitsRelations"),
            # At 5 T a 5 GeV track reaches the ECAL 0.3 rad in phi from its vertex direction.
            track_ecal_entry=True,
            cluster_angles_from_position=True,
            # Majority-owned tracks, then a bipartite cluster matching, as on ColliderML. The track
            # truth-link weights are hit fractions, which this rule needs.
            target_assignment="majority_energy",
            # AllTracks holds every CKF track; SiTracks, the deduplicated and filtered tracks that
            # Pandora uses and SiTrackRelations links, is a subset of it. There is no refit and no dQdx.
            track_collection="AllTracks",
            track_subset="SiTracks",
            track_truth_collection="SiTrackRelations",
            track_has_dqdx=False,
            tracker_relations=dict(MAIA_TRACKER_HITS),
            calohit_link_collections=dict(MAIA_CALO_LINK_COLLECTIONS),
            # no dQdx collection, so dEdx comes from the hits of each track
            track_dedx_sensors=dict(MAIA_DEDX_SENSORS),
        ),
        # MuColl v2.9: Marlin reconstruction converted from LCIO, as in the datasets up to
        # maia_edm_ttbar_pf 1.2.0
        "maia_v29": Detector(
            name="maia_v29",
            b_field=5.0,
            hit_collections=MAIA_CALO_HITS + ["MUON"] + list(MAIA_V29_TRACKER_HITS),
            # converted from LCIO with an empty podio metadata tree: no CellIDEncoding for any collection
            require_cellid_encoding=False,
            muon_collections=("MUON",),
            hit_truth_relations=("RelationMuonHit",),
            track_ecal_entry=True,
            cluster_angles_from_position=True,
            target_assignment="majority_energy",
            mc_collection="MCParticle",
            tracker_relations=dict(MAIA_V29_TRACKER_HITS),
            calohit_link_collections=dict(MAIA_CALO_LINK_COLLECTIONS),
        ),
        # OpenDataDetector as released by ColliderML release 1; not EDM4hep geometry, but the
        # registry is the single place the B-field comes from for downstream tools, so the
        # entry is included here for the colliderml detector option as well. hit_collections
        # is unused for ColliderML (we read a release parquet that already contains raw
        # positions/energies).
        "colliderml": Detector(
            name="colliderml",
            b_field=3.0,
            hit_collections=[],
        ),
    }


def get_edm4hep_x_features(track_names=None):
    track_names = EDM4HEP.TrackFeatures.get_names() if track_names is None else track_names
    cluster_names = EDM4HEP.ClusterFeatures.get_names()
    max_len = max(len(track_names), len(cluster_names))
    features = []
    for i in range(max_len):
        t = track_names[i] if i < len(track_names) else "Null"
        c = cluster_names[i] if i < len(cluster_names) else "Null"
        if t == "elemtype" and c == "elemtype":
            features.append("type")
        elif t == c:
            features.append(t)
        else:
            features.append(f"{t} | {c}")
    return features


@dataclass
class ParticleFeatures:
    PDG: Any
    charge: Any
    pt: Any
    eta: Any
    sin_phi: Any
    cos_phi: Any
    energy: Any
    ispu: Any
    generatorStatus: Any
    simulatorStatus: Any
    gp_to_track: Any
    gp_to_cluster: Any
    jet_idx: Any
    particle_number: Any

    @classmethod
    def get_names(cls):
        return [f.name for f in fields(cls)]


# All possible PFElement types
# CMS classes from
# https://github.com/ahlinist/cmssw/blob/1df62491f48ef964d198f574cdfcccfd17c70425/DataFormats/ParticleFlowReco/interface/PFBlockElement.h#L33
# https://github.com/cms-sw/cmssw/blob/master/DataFormats/ParticleFlowCandidate/src/PFCandidate.cc#L254
# 0 is placeholder for padded entries (generally only when batching events together)
ELEM_TYPES = {
    Dataset.CMS.value: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    Dataset.CLIC.value: [0, 1, 2],  # 1 - track, 2 - cluster
    Dataset.CLD.value: [0, 1, 2],  # 1 - track, 2 - cluster
    Dataset.IDEA.value: [0, 1, 2],  # 1 - truth-seeded proxy track, 2 - cluster
    Dataset.MAIA.value: [0, 1, 2],  # 1 - track, 2 - cluster
    Dataset.ILD.value: [0, 1, 2],
    Dataset.CLIC_HITS.value: [0, 1, 2],  # 1 - tracker hit, 2 - calorimeter hit
    Dataset.CLD_HITS.value: [0, 1, 2],  # 1 - tracker hit, 2 - calorimeter hit
    Dataset.COLLIDERML.value: [0, 1, 2],  # 1 - track, 2 - cluster
    Dataset.COLLIDERML_HITS.value: [0, 1, 2],  # 1 - track, 2 - calorimeter hit
}

# Some element types are defined, but do not exist in the dataset at all or should be excluded for physics reasons
ELEM_TYPES_NONZERO = {
    Dataset.CMS.value: [1, 4, 5, 6, 8, 9, 10, 11],
    Dataset.CLIC.value: [1, 2],
    Dataset.CLD.value: [1, 2],
    Dataset.IDEA.value: [1, 2],
    Dataset.MAIA.value: [1, 2],
    Dataset.ILD.value: [1, 2],
    Dataset.CLIC_HITS.value: [1, 2],
    Dataset.CLD_HITS.value: [1, 2],
    Dataset.COLLIDERML.value: [1, 2],
    Dataset.COLLIDERML_HITS.value: [1, 2],
}

CLASS_LABELS = {
    Dataset.CMS.value: [
        0,
        211,
        130,
        1,
        2,
        22,
        11,
        13,
        15,
    ],  # we never actually predict 15/taus (not there in targets)
    Dataset.CLIC.value: [0, 211, 130, 22, 11, 13],
    Dataset.CLD.value: [0, 211, 130, 22, 11, 13],
    Dataset.IDEA.value: [0, 211, 130, 22, 11, 13],
    Dataset.ILD.value: [0, 211, 130, 22, 11, 13],
    Dataset.MAIA.value: [0, 211, 130, 22, 11, 13],
    Dataset.CLIC_HITS.value: [0, 211, 130, 22, 11, 13],
    Dataset.CLD_HITS.value: [0, 211, 130, 22, 11, 13],
    Dataset.COLLIDERML.value: [0, 211, 130, 22, 11, 13],
    Dataset.COLLIDERML_HITS.value: [0, 211, 130, 22, 11, 13],
}

CLASS_NAMES_LATEX = {
    Dataset.CMS.value: [
        "none",
        "Charged Hadron",
        "Neutral Hadron",
        "HFEM",
        "HFHAD",
        r"$\gamma$",
        r"$e^\pm$",
        r"$\mu^\pm$",
        r"$\tau$",
    ],
    Dataset.CLIC.value: [
        "none",
        "Charged Hadron",
        "Neutral Hadron",
        r"$\gamma$",
        r"$e^\pm$",
        r"$\mu^\pm$",
    ],
    Dataset.CLD.value: [
        "none",
        "Charged Hadron",
        "Neutral Hadron",
        r"$\gamma$",
        r"$e^\pm$",
        r"$\mu^\pm$",
    ],
    Dataset.IDEA.value: [
        "none",
        "Charged Hadron",
        "Neutral Hadron",
        r"$\gamma$",
        r"$e^\pm$",
        r"$\mu^\pm$",
    ],
    Dataset.CLIC_HITS.value: [
        "none",
        "Charged Hadron",
        "Neutral Hadron",
        r"$\gamma$",
        r"$e^\pm$",
        r"$\mu^\pm$",
    ],
    Dataset.CLD_HITS.value: [
        "none",
        "Charged Hadron",
        "Neutral Hadron",
        r"$\gamma$",
        r"$e^\pm$",
        r"$\mu^\pm$",
    ],
    Dataset.MAIA.value: [
        "none",
        "Charged Hadron",
        "Neutral Hadron",
        r"$\gamma$",
        r"$e^\pm$",
        r"$\mu^\pm$",
    ],
    Dataset.ILD.value: [
        "none",
        "Charged Hadron",
        "Neutral Hadron",
        r"$\gamma$",
        r"$e^\pm$",
        r"$\mu^\pm$",
    ],
    Dataset.COLLIDERML.value: [
        "none",
        "Charged Hadron",
        "Neutral Hadron",
        r"$\gamma$",
        r"$e^\pm$",
        r"$\mu^\pm$",
    ],
    Dataset.COLLIDERML_HITS.value: [
        "none",
        "Charged Hadron",
        "Neutral Hadron",
        r"$\gamma$",
        r"$e^\pm$",
        r"$\mu^\pm$",
    ],
}
CLASS_NAMES = {
    Dataset.CMS.value: [
        "none",
        "chhad",
        "nhad",
        "HFEM",
        "HFHAD",
        "gamma",
        "ele",
        "mu",
        "tau",
    ],
    Dataset.CLIC.value: ["none", "chhad", "nhad", "gamma", "ele", "mu"],
    Dataset.CLD.value: ["none", "chhad", "nhad", "gamma", "ele", "mu"],
    Dataset.IDEA.value: ["none", "chhad", "nhad", "gamma", "ele", "mu"],
    Dataset.MAIA.value: ["none", "chhad", "nhad", "gamma", "ele", "mu"],
    Dataset.ILD.value: ["none", "chhad", "nhad", "gamma", "ele", "mu"],
    Dataset.CLIC_HITS.value: ["none", "chhad", "nhad", "gamma", "ele", "mu"],
    Dataset.CLD_HITS.value: ["none", "chhad", "nhad", "gamma", "ele", "mu"],
    Dataset.COLLIDERML.value: ["none", "chhad", "nhad", "gamma", "ele", "mu"],
    Dataset.COLLIDERML_HITS.value: ["none", "chhad", "nhad", "gamma", "ele", "mu"],
}
CLASS_NAMES_CAPITALIZED = {
    Dataset.CMS.value: [
        "none",
        "Charged hadron",
        "Neutral hadron",
        "HFEM",
        "HFHAD",
        "Photon",
        "Electron",
        "Muon",
        "Tau",
    ],
    Dataset.CLIC.value: [
        "none",
        "Charged hadron",
        "Neutral hadron",
        "Photon",
        "Electron",
        "Muon",
    ],
    Dataset.CLD.value: [
        "none",
        "Charged hadron",
        "Neutral hadron",
        "Photon",
        "Electron",
        "Muon",
    ],
    Dataset.IDEA.value: [
        "none",
        "Charged hadron",
        "Neutral hadron",
        "Photon",
        "Electron",
        "Muon",
    ],
    Dataset.CLIC_HITS.value: [
        "none",
        "Charged hadron",
        "Neutral hadron",
        "Photon",
        "Electron",
        "Muon",
    ],
    Dataset.CLD_HITS.value: [
        "none",
        "Charged hadron",
        "Neutral hadron",
        "Photon",
        "Electron",
        "Muon",
    ],
    Dataset.MAIA.value: [
        "none",
        "Charged hadron",
        "Neutral hadron",
        "Photon",
        "Electron",
        "Muon",
    ],
    Dataset.ILD.value: [
        "none",
        "Charged hadron",
        "Neutral hadron",
        "Photon",
        "Electron",
        "Muon",
    ],
    Dataset.COLLIDERML.value: [
        "none",
        "Charged hadron",
        "Neutral hadron",
        "Photon",
        "Electron",
        "Muon",
    ],
    Dataset.COLLIDERML_HITS.value: [
        "none",
        "Charged hadron",
        "Neutral hadron",
        "Photon",
        "Electron",
        "Muon",
    ],
}

# Feature widths of the element kinds of the general *_full datasets.
FULL_ELEMENT_WIDTHS = {
    "track": len(EDM4HEP.TrackFeatures.get_names()),
    "cluster": len(EDM4HEP.ClusterFeatures.get_names()),
    "hit_tracker": len(EDM4HEP.HitFeatures.get_names()),
    "hit_calo": len(EDM4HEP.HitFeatures.get_names()),
}
FULL_ELEMENT_WIDTHS_BY_SOURCE = {
    # ColliderML writes tracks and clusters in a 17-column union layout.
    "colliderml": {**FULL_ELEMENT_WIDTHS, "track": 17, "cluster": 17},
    "maia": {**FULL_ELEMENT_WIDTHS, "track": len(EDM4HEP.DETECTORS["maia"].track_feature_names())},
}


X_FEATURES = {
    Dataset.CMS.value: [
        "typ_idx",
        "pt",
        "eta",
        "sin_phi",
        "cos_phi",
        "e",
        "layer",
        "depth",
        "charge",
        "trajpoint",
        "eta_ecal",
        "phi_ecal",
        "eta_hcal",
        "phi_hcal",
        "muon_dt_hits",
        "muon_csc_hits",
        "muon_type",
        "px",
        "py",
        "pz",
        "deltap",
        "sigmadeltap",
        "gsf_electronseed_trkorecal",
        "gsf_electronseed_dnn1",
        "gsf_electronseed_dnn2",
        "gsf_electronseed_dnn3",
        "gsf_electronseed_dnn4",
        "gsf_electronseed_dnn5",
        "num_hits",
        "cluster_flags",
        "corr_energy",
        "corr_energy_err",
        "vx",
        "vy",
        "vz",
        "pterror",
        "etaerror",
        "phierror",
        "lambd",
        "lambdaerror",
        "theta",
        "thetaerror",
        "time",
        "timeerror",
        "etaerror1",
        "etaerror2",
        "etaerror3",
        "etaerror4",
        "phierror1",
        "phierror2",
        "phierror3",
        "phierror4",
        "sigma_x",
        "sigma_y",
        "sigma_z",
    ],
    Dataset.CLIC.value: get_edm4hep_x_features(),
    Dataset.CLD.value: get_edm4hep_x_features(),
    Dataset.IDEA.value: get_edm4hep_x_features(),
    Dataset.MAIA.value: get_edm4hep_x_features(EDM4HEP.DETECTORS["maia"].track_feature_names()),
    Dataset.ILD.value: get_edm4hep_x_features(),
    Dataset.CLIC_HITS.value: EDM4HEP.HitFeatures.get_names(),
    Dataset.CLD_HITS.value: EDM4HEP.HitFeatures.get_names(),
    Dataset.COLLIDERML.value: [
        "type | elemtype",
        "pt | et",
        "eta | eta",
        "sin_phi | sin_phi",
        "cos_phi | cos_phi",
        "p | energy",
        "d0 | position.x",
        "z0 | position.y",
        "theta | position.z",
        "qop | iTheta",
        "tanLambda | energy_ecal",
        "omega | energy_hcal",
        "radiusOfInnermostHit | energy_other",
        "n_meas | num_hits",
        "Null | sigma_x",
        "Null | sigma_y",
        "Null | sigma_z",
    ],
    # ColliderML hit inputs use the 15-wide key4hep EDM4hep hit layout.
    Dataset.COLLIDERML_HITS.value: EDM4HEP.HitFeatures.get_names(),
}

# Datasets whose elements are tracks (1) and clusters (2), the sources model.feature_bag supports.
TRACK_CLUSTER_SOURCES = tuple(source for source in SOURCE_IDS if source in X_FEATURES and ELEM_TYPES_NONZERO.get(source) == [1, 2])
# full_elements of the general *_full datasets that read in the X_FEATURES layout of their source's
# track/cluster datasets: tracks as element type 1 and clusters as 2, with the same columns.
TRACK_CLUSTER_FULL_ELEMENTS = ["track", "cluster"]


@dataclass(frozen=True, slots=True)
class JetConfig:
    algorithm: str
    radius: float
    pt_cut: float
    match_dr: float
    match_rel_pt: float
    p: Optional[float] = None


JET_CONFIG = {
    Dataset.ILD.value: JetConfig(
        algorithm="ee_genkt_algorithm",
        radius=0.4,
        p=-1.0,
        pt_cut=5.0,
        match_dr=0.1,
        match_rel_pt=0.5,
    ),
    Dataset.MAIA.value: JetConfig(
        algorithm="ee_genkt_algorithm",
        radius=0.4,
        p=-1.0,
        pt_cut=5.0,
        match_dr=0.1,
        match_rel_pt=0.5,
    ),
    Dataset.CMS.value: JetConfig(
        algorithm="antikt_algorithm",
        radius=0.4,
        pt_cut=3.0,
        match_dr=0.1,
        match_rel_pt=0.5,
    ),
    Dataset.CLIC.value: JetConfig(
        algorithm="ee_genkt_algorithm",
        radius=0.4,
        p=-1.0,
        pt_cut=5.0,
        match_dr=0.1,
        match_rel_pt=0.5,
    ),
    Dataset.CLD.value: JetConfig(
        algorithm="ee_genkt_algorithm",
        radius=0.4,
        p=-1.0,
        pt_cut=5.0,
        match_dr=0.1,
        match_rel_pt=0.5,
    ),
    Dataset.IDEA.value: JetConfig(
        algorithm="ee_genkt_algorithm",
        radius=0.4,
        p=-1.0,
        pt_cut=5.0,
        match_dr=0.1,
        match_rel_pt=0.5,
    ),
    Dataset.CLIC_HITS.value: JetConfig(
        algorithm="ee_genkt_algorithm",
        radius=0.4,
        p=-1.0,
        pt_cut=5.0,
        match_dr=0.1,
        match_rel_pt=0.5,
    ),
    Dataset.CLD_HITS.value: JetConfig(
        algorithm="ee_genkt_algorithm",
        radius=0.4,
        p=-1.0,
        pt_cut=5.0,
        match_dr=0.1,
        match_rel_pt=0.5,
    ),
    Dataset.COLLIDERML.value: JetConfig(
        algorithm="antikt_algorithm",
        radius=0.4,
        pt_cut=3.0,
        match_dr=0.1,
        match_rel_pt=0.5,
    ),
    Dataset.COLLIDERML_HITS.value: JetConfig(
        algorithm="antikt_algorithm",
        radius=0.4,
        pt_cut=3.0,
        match_dr=0.1,
        match_rel_pt=0.5,
    ),
}

# IDEA, ILD and MAIA hit inputs (general *_full datasets): hit-input layout of cld_hits, physics
# conventions (classes, jets) of the detector's track/cluster model.
for _hits, _detector in ((Dataset.IDEA_HITS, Dataset.IDEA), (Dataset.ILD_HITS, Dataset.ILD), (Dataset.MAIA_HITS, Dataset.MAIA)):
    for _table, _source in (
        (ELEM_TYPES, Dataset.CLD_HITS),
        (ELEM_TYPES_NONZERO, Dataset.CLD_HITS),
        (X_FEATURES, Dataset.CLD_HITS),
        (CLASS_LABELS, _detector),
        (CLASS_NAMES_LATEX, _detector),
        (CLASS_NAMES, _detector),
        (CLASS_NAMES_CAPITALIZED, _detector),
        (JET_CONFIG, _detector),
    ):
        _table[_hits.value] = _table[_source.value]


Y_FEATURES = ParticleFeatures.get_names()

# Input normalization statistics (mlpf/model/input_normalization.py). Positive quantities with
# fat-tailed distributions spanning orders of magnitude, by their X_FEATURES names, are standardized
# after log1p(x / scale): the log takes over above the scale. Energies and momenta (GeV) reach down
# to 10 MeV in ColliderML and IDEA clusters; energy_other and energy_muon are mostly 0, else below 10 MeV.
LOG1P_SCALES = {
    "pt": 0.01,
    "e": 0.01,  # CMS energy
    "et": 0.01,
    "p": 0.01,
    "energy": 0.01,
    "energy_ecal": 0.01,  # Also IDEA name for Cherenkov energy
    "energy_hcal": 0.01,  # Also IDEA name for scintillation energy
    "energy_other": 1e-4,
    "energy_muon": 1e-4,
    "chi2": 1.0,
    "radiusOfInnermostHit": 1.0,
    "num_hits": 1.0,
    "pterror": 0.01,  # CMS transverse momentum uncertainty
    "num_muon_hits": 1.0,
    "sigma_x": 1.0,
    "sigma_y": 1.0,
    "sigma_z": 1.0,
}
# Bounds of the raw values, applied before log1p: a few CLD/CLIC tracks have failed fits with
# negative chi2 or tanLambda, omega, D0 and Z0 orders of magnitude beyond any physical track.
CLIP_BOUNDS = {
    "chi2": (0.0, math.inf),
}
# Signed quantities with a narrow core and tails over orders of magnitude are standardized after
# sign(x) * log1p(|x| / scale). Impact parameters (mm) are linear within about their resolution;
# the curvature (1/mm) within that of a track of tens of GeV.
# d0 and z0 are the ColliderML names of D0 and Z0.
SIGNED_LOG1P_SCALES = {"D0": 0.01, "Z0": 0.01, "d0": 0.01, "z0": 0.01, "omega": 1e-4}
# tan(lambda) is sinh of the pseudorapidity: arcsinh makes it linear in it.
ARCSINH_COLUMNS = ("tanLambda",)
# Columns that are 0 for almost every element and measure something for the rest (muon-system activity of
# a cluster). They are scaled by the RMS of their nonzero values and not centred: 0 stays 0 and a measured
# value is of order one, rather than tens of standard deviations of a column that is nearly always 0.
SPARSE_COLUMNS = ("energy_other", "num_muon_hits", "energy_muon")
# Transform of a column, as its statistics record it. A file written before a key existed has its default.
TRANSFORM_DEFAULTS = {"log1p_scale": None, "clip": None, "signed_log1p_scale": None, "arcsinh": False, "sparse": False}
ELEMENT_TYPES = {1: "track", 2: "cluster"}
# Hit columns of the general datasets. A tracker hit deposits keV, not the MeV to GeV of a calorimeter cell:
# its transverse and total deposits (GeV) get a 1 keV scale, where log1p spans about 0 to 10.
HIT_LOG1P_SCALES = {"hit_tracker": {"et": 1e-6, "energy": 1e-6}}
# Hit columns that hold integer codes, not magnitudes. They are never standardized.
HIT_CATEGORICAL_COLUMNS = ("subdetector", "type", "system", "side", "layer")
STATS_DIR = Path(__file__).parent / "model" / "input_normalization_stats"


def column_names(dataset, elemtype):
    """Name of each input column of one element type; X_FEATURES writes "<track> | <cluster>" where they differ.

    "<source>_full" (the tracks and clusters of the general datasets) has the columns of "<source>".
    """
    return [name.split(" | ")[elemtype - 1] if " | " in name else name for name in X_FEATURES[dataset.removesuffix("_full")]]


def column_transform(name):
    """Default transform of an input column before standardization: what newly computed statistics record."""
    return {
        "log1p_scale": LOG1P_SCALES.get(name),
        "clip": list(CLIP_BOUNDS[name]) if name in CLIP_BOUNDS else None,
        "signed_log1p_scale": SIGNED_LOG1P_SCALES.get(name),
        "arcsinh": name in ARCSINH_COLUMNS,
        "sparse": name in SPARSE_COLUMNS,
    }


def recorded_transform(column):
    """Transform recorded with the statistics of one column; this, not the current default, is what the model applies."""
    transform = {key: column.get(key, default) for key, default in TRANSFORM_DEFAULTS.items()}
    if sum([transform["log1p_scale"] is not None, transform["signed_log1p_scale"] is not None, bool(transform["arcsinh"])]) > 1:
        raise ValueError(f"Column {column.get('name')} records more than one of log1p, signed log1p and arcsinh: {transform}")
    return transform


def written_transform(transform):
    """Keys of a transform as a statistics file lists them: log1p_scale and clip always, the others when set."""
    return {key: value for key, value in transform.items() if key in ("log1p_scale", "clip") or value != TRANSFORM_DEFAULTS[key]}


def transform_values(values, transform):
    """Apply the clip and the transform of one column to a NumPy array, before standardization."""
    if transform["clip"] is not None:
        values = np.clip(values, *transform["clip"])
    if transform["log1p_scale"] is not None:
        return np.log1p(values / transform["log1p_scale"])
    if transform["signed_log1p_scale"] is not None:
        return np.sign(values) * np.log1p(np.abs(values) / transform["signed_log1p_scale"])
    if transform["arcsinh"]:
        return np.arcsinh(values)
    return values


def hit_column_transform(kind, name):
    """Transform of a hit column of one hit kind, as recorded in its statistics; categorical columns have none."""
    if name in HIT_CATEGORICAL_COLUMNS:
        return {"categorical": True}
    transform = column_transform(name)
    return {**transform, "log1p_scale": HIT_LOG1P_SCALES.get(kind, {}).get(name, transform["log1p_scale"])}


def stats_path(dataset, version):
    return STATS_DIR / f"{dataset}_{version}.yaml"


def load_stats(dataset, version):
    """Statistics of a dataset version, with the transform each column records.

    The file must list the current column names. The model applies the transforms the file records, so
    statistics computed before a default transform changed stay valid for the models trained with them.
    """
    path = stats_path(dataset, version)
    if not path.exists():
        raise ValueError(f"No input normalization statistics {path}: run scripts/compute_input_normalization_stats.py")
    stats = yaml.safe_load(path.read_text())
    for elemtype, name in ELEMENT_TYPES.items():
        names = column_names(dataset, elemtype)
        for column in stats[name]:
            if not math.isfinite(column["mean"]) or not math.isfinite(column["std"]):
                raise ValueError(f"{path} has a {name} column {column['column']} mean or std that is not finite: {column}")
            if column["name"] != names[column["column"]]:
                raise ValueError(
                    f"{path} has {name} column {column['column']} as {column['name']!r}, not {names[column['column']]!r}: "
                    "recompute it with scripts/compute_input_normalization_stats.py"
                )
            column.update(recorded_transform(column))
    return stats


class GNNLSHConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    embedding_dim: int = 128
    width: int = 128
    num_convs: int = 2
    dropout_ff: float = 0.0
    activation: Activation = Activation.ELU
    layernorm: bool = True
    bin_size: int = 100
    max_num_bins: int = 200
    distance_dim: int = 128
    num_node_messages: int = 2
    num_or_hashes: int = 1
    num_and_hashes: int = 1
    ffn_dist_hidden_dim: int = 128
    ffn_dist_num_layers: int = 2
    kernel_type: KernelType = KernelType.GAUSSIAN
    use_interbin_attention: bool = False
    num_interbin_heads: int = 4
    num_attention_heads: int = 4
    attention_head_dim: int = 32


class AttentionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    num_convs: int = 3
    dropout_ff: float = 0.0
    activation: Activation = Activation.ELU
    layernorm: bool = True
    num_heads: int = 16
    head_dim: int = 16
    width: Optional[int] = Field(default=None, gt=0)  # input encoder and elementwise heads
    ffn_dim: Optional[int] = Field(default=None, gt=0)  # backbone FFN, defaults to the embedding dimension
    mlp_ratio: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    attention_type: AttentionType = AttentionType.FLASH
    dropout_conv_reg_mha: float = 0.0
    dropout_conv_reg_ff: float = 0.0
    dropout_conv_id_mha: float = 0.0
    dropout_conv_id_ff: float = 0.0
    use_pre_layernorm: bool = True
    use_jagged_attention: bool = False  # automatically enabled for native Flash; math attention can use a dense padding mask
    # Legacy alias: true means model.attention_backend="flash_attn".
    use_flash_attn_varlen: bool = False
    export_onnx_fused: bool = False
    save_attention: bool = False


class LitePTConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    embedding_dim: int = 144
    width: int = 144
    num_convs: int = 1
    activation: Activation = Activation.GELU
    dropout_ff: float = 0.0
    order: List[str] = ["z", "z-trans", "hilbert", "hilbert-trans"]
    stride: List[int] = [2, 2, 2, 2]
    enc_depths: List[int] = [2, 2, 2, 6, 2]
    enc_channels: List[int] = [144, 144, 144, 144, 144]
    enc_num_head: List[int] = [8, 8, 8, 8, 8]
    enc_patch_size: List[int] = [1024, 1024, 1024, 1024, 1024]
    enc_conv: List[bool] = [True, True, True, False, False]
    enc_attn: List[bool] = [False, False, False, True, True]
    enc_rope_freq: List[float] = [100.0, 100.0, 100.0, 100.0, 100.0]
    dec_depths: List[int] = [0, 0, 0, 0]
    dec_channels: List[int] = [144, 144, 144, 144]
    dec_num_head: List[int] = [8, 8, 8, 8]
    dec_patch_size: List[int] = [1024, 1024, 1024, 1024]
    dec_conv: List[bool] = [False, False, False, False]
    dec_attn: List[bool] = [False, False, False, False]
    dec_rope_freq: List[float] = [100.0, 100.0, 100.0, 100.0]
    mlp_ratio: int = 4
    qkv_bias: bool = True
    qk_scale: Optional[float] = None
    attn_drop: float = 0.0
    proj_drop: float = 0.0
    drop_path: float = 0.3
    pre_norm: bool = True
    shuffle_orders: bool = True
    enc_mode: bool = False
    coord_indices: List[int] = [2, 3, 4]
    grid_size: float = 0.01


class HEPTConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    embedding_dim: int = 128
    width: int = 512
    num_convs: int = 6
    num_heads: int = 8
    dropout_ff: float = 0.1
    activation: Activation = Activation.ELU
    pos: bool = False
    block_size: int = 100
    n_hashes: int = 3
    num_regions: int = 140
    num_w_per_dist: int = 10


class HEPTv2Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    activation_checkpointing: bool = False
    pack_padding: bool = False
    embedding_dim: int = 128
    width: int = 512
    num_convs: int = 6
    num_heads: int = 8
    dropout_ff: float = 0.1
    activation: Activation = Activation.ELU
    pe_type: str = "learned"
    share_position_embedding: bool = False
    block_size: int = 100
    n_hashes: int = 3
    num_regions: int = 140
    deterministic_hashing: bool = True
    num_w_per_dist: int = 10
    mlp_ratio: float = 4.0
    # Hash tracks at their calorimeter entry point instead of their vertex direction, where their
    # clusters' positions are (mlpf/model/calo_entry.py). Helix-extrapolated for
    # colliderml/clic/cld/idea/maia, read from eta_ecal/phi_ecal for cms. The radius/endcap |z|
    # default to the detector's calorimeter geometry (calo_entry.py; required for maia).
    track_hash_at_calo: bool = False
    track_hash_calo_radius_mm: Optional[float] = Field(default=None, gt=0.0)
    track_hash_calo_endcap_z_mm: Optional[float] = Field(default=None, gt=0.0)
    # Hash clusters at the direction of their centroid position instead of their eta/phi features,
    # which are Pandora's shower-axis direction on the key4hep PF datasets (clic/cld/idea/maia only).
    cluster_hash_at_centroid: bool = False


class BackboneConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: BackboneMode = BackboneMode.SHARED
    num_convs: Optional[int] = None
    num_tracker_layers: Optional[int] = Field(default=None, ge=0)
    num_calo_layers: Optional[int] = Field(default=None, ge=0)
    num_common_layers: Optional[int] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_detector_layer_counts(self):
        counts = (self.num_tracker_layers, self.num_calo_layers, self.num_common_layers)
        if any(count is not None for count in counts) and not all(count is not None for count in counts):
            raise ValueError("num_tracker_layers, num_calo_layers, and num_common_layers must be configured together")
        return self


class HitFeatureEngineeringConfig(BaseModel):
    """Forward-pass feature blocks for hit-level datasets."""

    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    geometry: bool = True
    tracker_neighborhood: bool = False
    tracker_momentum: bool = False
    tracker_doublets: bool = False
    calorimeter_neighborhood: bool = True

    @model_validator(mode="after")
    def validate_tracker_momentum(self):
        if self.tracker_momentum and not self.tracker_neighborhood:
            raise ValueError("tracker_momentum requires tracker_neighborhood")
        return self


class SetMatcherConfig(BaseModel):
    """Dimensionless costs used by set-output Hungarian matching."""

    model_config = ConfigDict(extra="forbid")

    presence: float = Field(default=1.0, ge=0.0)
    pid: float = Field(default=1.0, ge=0.0)
    geometry: float = Field(default=1.0, ge=0.0)
    pt: float = Field(default=1.0, ge=0.0)
    energy: float = Field(default=0.0, ge=0.0)
    dr_scale: float = Field(default=0.1, gt=0.0)
    log_pt_scale: float = Field(default=0.6931471805599453, gt=0.0)
    log_energy_scale: float = Field(default=0.6931471805599453, gt=0.0)


class SetDecoderConfig(BaseModel):
    """Configuration for permutation-invariant particle-set prediction."""

    model_config = ConfigDict(extra="forbid")

    num_slots: int = Field(default=256, gt=0)
    num_layers: int = Field(default=2, gt=0)
    num_heads: int = Field(default=8, gt=0)
    ffn_multiplier: float = Field(default=4.0, gt=0.0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    query_init: SetQueryInit = SetQueryInit.LEARNED
    local_attention_radius: Optional[float] = Field(
        default=None, gt=0.0, description="Legacy name for the per-layer query reference update scale; attention remains unmasked."
    )
    attention_mode: Literal["global-flash", "global-sdpa", "sectorized"] = "global-flash"
    num_sectors: int = Field(default=32, gt=0)
    sector_neighbors: int = Field(default=1, ge=0)
    tracker_query_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    proposal_mode: Literal["topk", "grid-diverse"] = "topk"
    proposal_grid_size: float = Field(default=0.1, gt=0.0)
    use_aggregate_anchors: bool = False
    aggregate_grid_size: float = Field(default=0.1, gt=0.0)
    presence_threshold: float = Field(default=0.5, gt=0.0, lt=1.0)
    no_object_weight: float = Field(default=1.0, gt=0.0)
    cardinality_loss_weight: float = Field(default=0.0, ge=0.0)
    auxiliary_loss_weight: float = Field(default=0.0, ge=0.0)
    momentum_loss: Literal["mse", "huber"] = "mse"
    momentum_huber_delta: float = Field(default=0.2, gt=0.0)
    hit_grouping: bool = False
    hit_grouping_dim: int = Field(default=32, gt=0)
    hit_grouping_chunk_size: int = Field(default=1024, gt=0)
    hit_grouping_checkpointing: bool = True
    hit_grouping_loss_weight: float = Field(default=0.1, ge=0.0)
    hit_grouping_background_weight: float = Field(default=0.1, gt=0.0)
    hit_grouping_detector_balanced: bool = False
    hit_grouping_tracker_particle_balanced: bool = False
    # Full datasets only: element origin codes (mlpf.data.full_targets.ORIGIN_NAMES) that count as
    # members of their particle in the grouping loss. None keeps every labelled element (inclusive).
    # [1] supervises only hits the particle produced itself on its outgoing trajectory.
    hit_grouping_origins: Optional[List[int]] = None
    # How elements of a particle with an excluded origin enter the grouping loss: "ignore" (zero
    # weight) or "background" (supervised as unowned).
    hit_grouping_excluded_as: Literal["ignore", "background"] = "ignore"
    tracker_overlap_loss_weight: float = Field(default=0.0, ge=0.0)
    hit_grouping_sparse: bool = False
    hit_grouping_topk: int = Field(default=4, gt=0)
    hit_grouping_temperature: float = Field(default=1.0, gt=0.0)
    tracker_momentum_readout: bool = False
    tracker_momentum_max_log_correction: float = Field(default=0.4054651081081644, gt=0.0)
    tracker_geometry_loss_weight: float = Field(default=0.0, ge=0.0)
    tracker_curvature_loss_weight: float = Field(default=0.0, ge=0.0)
    tracker_loss_max_hits: int = Field(default=64, ge=4)
    tracker_group_readout: bool = False
    tracker_fit_correction: bool = False
    tracker_fit_max_log_correction: float = Field(default=0.4054651081081644, gt=0.0)  # log(1.5)
    tracker_group_magnetic_field: float = Field(default=2.0, gt=0.0)  # tesla; CLD solenoid
    event_consistency_loss_weight: float = Field(default=0.0, ge=0.0)
    matcher: SetMatcherConfig = Field(default_factory=SetMatcherConfig)

    @model_validator(mode="after")
    def validate_query_locality(self):
        if self.attention_mode == "sectorized" and self.query_init != SetQueryInit.INPUT_CONDITIONED:
            raise ValueError("set decoder sectorized attention requires query_init='input-conditioned'")
        if self.local_attention_radius is not None and self.query_init != SetQueryInit.INPUT_CONDITIONED:
            raise ValueError("set decoder local_attention_radius requires query_init='input-conditioned'")
        if self.proposal_mode != "topk" and self.query_init != SetQueryInit.INPUT_CONDITIONED:
            raise ValueError("set decoder proposal_mode requires query_init='input-conditioned'")
        if self.use_aggregate_anchors and self.query_init != SetQueryInit.INPUT_CONDITIONED:
            raise ValueError("set decoder aggregate anchors require query_init='input-conditioned'")
        if self.hit_grouping and self.query_init != SetQueryInit.INPUT_CONDITIONED:
            raise ValueError("set decoder hit grouping requires query_init='input-conditioned'")
        if self.hit_grouping and self.hit_grouping_loss_weight == 0:
            raise ValueError("set decoder hit grouping requires a positive hit_grouping_loss_weight")
        if (self.tracker_group_readout or self.hit_grouping_detector_balanced) and not self.hit_grouping:
            raise ValueError("tracker group readout and detector balancing require hit_grouping")
        if (self.hit_grouping_tracker_particle_balanced or self.tracker_overlap_loss_weight) and not self.hit_grouping:
            raise ValueError("tracker particle balancing and overlap loss require hit_grouping")
        if (self.tracker_geometry_loss_weight or self.tracker_curvature_loss_weight) and not self.hit_grouping:
            raise ValueError("tracker fit losses require hit_grouping")
        if (self.hit_grouping_sparse or self.tracker_momentum_readout) and not self.hit_grouping:
            raise ValueError("sparse association and tracker momentum readout require hit_grouping")
        if self.hit_grouping_sparse and self.hit_grouping_topk > self.num_slots:
            raise ValueError("hit_grouping_topk must not exceed num_slots")
        if (self.hit_grouping_sparse or self.tracker_momentum_readout) and self.tracker_group_readout:
            raise ValueError("new association/readout cannot be combined with legacy tracker_group_readout")
        if self.tracker_fit_correction and not self.tracker_group_readout:
            raise ValueError("tracker_fit_correction requires tracker_group_readout")
        return self


class ModelArchitectureConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: ModelType
    input_encoding: InputEncoding = InputEncoding.SPLIT
    learned_representation_mode: LearnedRepresentationMode = LearnedRepresentationMode.LAST
    pt_mode: RegressionMode = RegressionMode.DIRECT_ELEMTYPE_SPLIT
    eta_mode: RegressionMode = RegressionMode.LINEAR
    sin_phi_mode: RegressionMode = RegressionMode.LINEAR
    cos_phi_mode: RegressionMode = RegressionMode.LINEAR
    energy_mode: RegressionMode = RegressionMode.DIRECT_ELEMTYPE_SPLIT
    trainable: str = "all"
    task_queries: bool = True
    output_mode: OutputMode = OutputMode.ELEMENTWISE
    # None keeps the standard binary cross-entropy. A non-negative value uses
    # focal loss with this gamma for the elementwise particle-presence head.
    binary_classification_focal_gamma: Optional[float] = Field(default=None, ge=0.0)
    backbone: Optional[BackboneConfig] = None
    hit_feature_engineering: HitFeatureEngineeringConfig = Field(default_factory=HitFeatureEngineeringConfig)
    set_decoder: Optional[SetDecoderConfig] = None
    input_normalization: bool = False
    feature_bag: bool = False
    zero_hit_type: bool = False  # Mask the packed EDM4hep type column on hit rows only.
    # Keep the legacy layout when reading a saved config that predates this field.
    hit_type_encoding: Literal["raw", "categorical"] = "raw"
    quantization: Literal["none", "int8"] = "none"
    # Packed attention kernel for the attention backbone and the set decoder: "torch" = PyTorch's built-in
    # FlashAttention (torch.nn.attention.varlen; NVIDIA, no attention dropout), "flash_attn" = the flash-attn package
    # (NVIDIA or ROCm, dropout), "auto" = "torch" where it can run, else "flash_attn" if installed, else the unpacked
    # fallback.
    attention_backend: Literal["auto", "torch", "flash_attn"] = "auto"

    # Nested configs
    gnnlsh: Optional[GNNLSHConfig] = None
    attention: Optional[AttentionConfig] = None
    litept: Optional[LitePTConfig] = None
    hept: Optional[HEPTConfig] = None
    heptv2: Optional[HEPTv2Config] = None


class TaskLossWeights(BaseModel):
    """Primary task weighting for the training objective."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["fixed", "famo"] = "fixed"
    epsilon: float = Field(default=1e-8, gt=0.0)


class LRFinderConfig(BaseModel):
    """LR range test (`mlpf/pipeline.py lr-find`): exponential lr ramp, loss recorded per step."""

    model_config = ConfigDict(extra="forbid")

    start_lr: float = Field(default=1e-7, gt=0.0)
    end_lr: float = Field(default=1e-1, gt=0.0)
    num_steps: int = Field(default=1000, ge=2)  # ramp length
    smoothing: float = Field(default=0.98, ge=0.0, lt=1.0)  # EMA factor of the recorded loss
    divergence_factor: float = Field(default=4.0, gt=1.0)  # stop once the smoothed loss exceeds this x its minimum

    @model_validator(mode="after")
    def validate_lr_range(self):
        if self.start_lr >= self.end_lr:
            raise ValueError("lr_finder.start_lr must be below lr_finder.end_lr")
        return self


class WSDScheduleConfig(BaseModel):
    """Warmup-stable-decay LR schedule: `lr_schedule: wsd`, settings under `lr_schedule_config.wsd`.

    The LR rises linearly to `lr` over the first warmup_steps steps, stays constant, and decays to min_lr_ratio * lr
    over the last decay_steps (or decay_fraction * num_steps) steps of the run.

    The decay always ends at num_steps. To branch a shorter run off a longer one, resume a checkpoint from its constant
    phase at step S with num_steps = S + decay_steps.
    """

    model_config = ConfigDict(extra="forbid")

    warmup_steps: int = Field(default=0, ge=0)
    decay_steps: Optional[int] = Field(default=None, ge=1)
    decay_fraction: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    decay_shape: WSDDecayShape = WSDDecayShape.SQRT
    min_lr_ratio: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_decay_length(self):
        if (self.decay_steps is None) == (self.decay_fraction is None):
            raise ValueError("lr_schedule_config.wsd needs exactly one of decay_steps and decay_fraction")
        return self

    def num_decay_steps(self, num_steps: int) -> int:
        if self.decay_steps is not None:
            return self.decay_steps
        return max(1, round(self.decay_fraction * num_steps))


class DatasetSample(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str
    splits: List[str]
    batch_size: Optional[int] = None


class PhysicalDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    batch_size: int = 1
    weight: Optional[float] = Field(default=None, gt=0.0)
    train_fraction: Optional[float] = Field(
        default=None, gt=0.0, le=1.0, description="Fraction of each training configuration of this group to keep; None uses the global train_fraction"
    )
    samples: Dict[str, DatasetSample]


class TestDatasetEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Optional[str] = None
    splits: List[str] = ["test"]
    batch_size: int = 1


_MODEL_DATASET_KEYS = {"architecture", "train_datasets", "validation_datasets", "test_datasets"}
_DATASET_SECTIONS = ("train_dataset", "valid_dataset", "test_dataset")
_ACTION_FLAGS = ("train", "test", "compile", "make_plots", "gpus", "load")
_BACKBONE_TYPES = ("gnnlsh", "attention", "litept", "hept", "heptv2")


@dataclass(frozen=True, slots=True)
class _PipelineDatasetOverride:
    physical_name: str
    sample_name: str
    version: str
    gpu_batch_multiplier: Optional[int] = None


_PIPELINE_DATASETS = {
    "cms": _PipelineDatasetOverride("physical_pu", "cms_pf_ttbar", "3.2.0"),
    "cld": _PipelineDatasetOverride("physical", "cld_edm_ttbar_pf", "3.4.0", gpu_batch_multiplier=8),
    "clic": _PipelineDatasetOverride("physical", "clic_edm_ttbar_pf", "3.4.0"),
    "colliderml": _PipelineDatasetOverride("physical", "colliderml_ttbar_nopu_pf", "1.6.0", gpu_batch_multiplier=8),
    "maia": _PipelineDatasetOverride("physical", "maia_edm_ttbar_pf", "1.4.0", gpu_batch_multiplier=1),
    "colliderml_hits": _PipelineDatasetOverride("physical", "colliderml_ttbar_full", "1.0.0"),
    "cld_hits": _PipelineDatasetOverride("physical", "cld_edm_ttbar_full", "1.0.0"),
}


def _tfds_dir(spec, production_config):
    return os.path.join(resolve_path(production_config["workspace_dir"], spec), "tfds")


def _build_base_config(spec, model_config, production_config):
    config = {}
    for key, value in spec["models"].get("defaults", {}).items():
        config[key] = resolve_path(value, spec) if isinstance(value, str) else value
    for key, value in model_config.items():
        if key not in _MODEL_DATASET_KEYS:
            config[key] = resolve_path(value, spec) if isinstance(value, str) else value
    config.update(model_config.get("hyperparameters", {}))

    config["model"] = model_config["architecture"]
    config["conv_type"] = config["model"]["type"]
    config["dataset"] = Dataset(model_config.get("dataset", production_config.get("type")))
    # A production of several detectors reads each detector's samples from that detector's production.
    source_productions = production_config.get("source_productions")
    if source_productions:
        config["data_dir"] = {source: _tfds_dir(spec, spec["productions"][name]) for source, name in source_productions.items()}
    else:
        config["data_dir"] = _tfds_dir(spec, production_config)

    dataset_name = config["dataset"].value
    # input_dim and elemtypes_nonzero are derived in MLPFConfig.populate_defaults, which also
    # accounts for the element kinds selected from general *_full datasets.
    config["num_classes"] = len(CLASS_LABELS[dataset_name])
    return config, dataset_name


def _apply_namespace_overrides(config, args, valid_fields):
    if not args:
        return
    for name, value in vars(args).items():
        if value is not None and (name in config or name in valid_fields):
            config[name] = value
    for name in _ACTION_FLAGS:
        if hasattr(args, name) and getattr(args, name) is not None:
            config[name] = getattr(args, name)

    if getattr(args, "attention_type", None) is not None:
        set_nested_dict(config, "model.attention.attention_type", args.attention_type)
    if getattr(args, "num_convs", None) is not None:
        for model_type in _BACKBONE_TYPES:
            if model_type in config["model"]:
                set_nested_dict(config, f"model.{model_type}.num_convs", args.num_convs)
        set_nested_dict(config, "model.backbone.num_convs", args.num_convs)


def _apply_extra_arg_overrides(config, extra_args):
    """Dot-notation overrides, except of the dataset sections: _apply_dataset_overrides applies those once they are built."""
    if not extra_args:
        return
    for key, value in parse_extra_args(extra_args).items():
        if key.split(".", 1)[0] not in _DATASET_SECTIONS:
            set_nested_dict(config, key, value)

    index = 0
    while index < len(extra_args):
        arg = extra_args[index]
        if arg.startswith("--"):
            has_value = index + 1 < len(extra_args) and not extra_args[index + 1].startswith("--") and "=" not in extra_args[index + 1]
            index += 2 if has_value else 1
        elif "=" in arg:
            index += 1
        else:
            raise ValueError(f"Could not parse extra argument: {arg}")


def _apply_dataset_overrides(config, extra_args):
    """Dot-notation overrides of the dataset sections that _build_dataset_configs built from the model spec
    (e.g. --train_dataset.clic.physical.batch_size 2, or a sample version). Every key but the last must already exist,
    so that a misspelled detector, group or sample raises instead of adding a dataset."""
    if not extra_args:
        return
    for key, value in parse_extra_args(extra_args).items():
        if key.split(".", 1)[0] not in _DATASET_SECTIONS:
            continue
        node = config
        path = key.split(".")[:-1]
        for depth, name in enumerate(path):
            if not isinstance(node, dict) or name not in node:
                raise ValueError(f"--{key}: the model spec defines no {'.'.join(path[: depth + 1])}")
            node = node[name]
        set_nested_dict(config, key, value)


def _normalize_data_config(config):
    value = config.get("data_config")
    if value is None:
        return
    if isinstance(value, str):
        value = value.split(",")
    elif not isinstance(value, list):
        value = [value]
    config["data_config"] = [str(item).strip() for item in value]


def _filter_splits(splits, data_config):
    if not data_config:
        return splits
    return [split for split in splits if split in data_config]


def _build_physical_dataset_config(dataset_input, dataset_name, config):
    dataset_config = {dataset_name: {}}
    for physical_name, physical_config in dataset_input.items():
        samples = {}
        for sample in physical_config["samples"]:
            entry = {
                "version": sample.get("version"),
                "splits": _filter_splits(sample.get("splits"), config.get("data_config")),
            }
            if "batch_size" in sample:
                entry["batch_size"] = sample["batch_size"]
            samples[sample["name"]] = entry
        dataset_config[dataset_name][physical_name] = {
            "batch_size": physical_config.get("batch_size", config.get("batch_size", 1)),
            "weight": physical_config.get("weight"),
            "train_fraction": physical_config.get("train_fraction"),
            "samples": samples,
        }
    return dataset_config


def _build_test_dataset_config(dataset_input, data_config):
    datasets = {}
    for sample in dataset_input:
        datasets[sample["name"]] = {
            "version": sample.get("version"),
            "splits": _filter_splits(sample.get("splits", ["test"]), data_config),
            "batch_size": sample.get("batch_size", 1),
        }
    return datasets


def _build_dataset_configs(config, model_config, dataset_name):
    if "train_datasets" in model_config:
        config["train_dataset"] = _build_physical_dataset_config(model_config["train_datasets"], dataset_name, config)
    if "validation_datasets" in model_config:
        config["valid_dataset"] = _build_physical_dataset_config(model_config["validation_datasets"], dataset_name, config)
    if "test_datasets" in model_config:
        config["test_dataset"] = _build_test_dataset_config(model_config["test_datasets"], config.get("data_config"))


def _apply_pipeline_overrides(config, dataset_name):
    model = config["model"]
    model.setdefault("gnnlsh", {}).update(num_convs=1, width=32, embedding_dim=32)
    model.setdefault("attention", {}).update(num_convs=1, num_heads=2, head_dim=2)

    override = _PIPELINE_DATASETS.get(dataset_name)
    if override is None:
        return
    if override.gpu_batch_multiplier is not None:
        config["gpu_batch_multiplier"] = override.gpu_batch_multiplier

    for config_name in ("train_dataset", "valid_dataset"):
        if config_name in config:
            batch_size = config[config_name][dataset_name][override.physical_name]["batch_size"]
            config[config_name][dataset_name] = {
                override.physical_name: {
                    "batch_size": batch_size,
                    "samples": {override.sample_name: {"splits": ["10"], "version": override.version}},
                }
            }
    if override.sample_name in config.get("test_dataset", {}):
        config["test_dataset"] = {override.sample_name: config["test_dataset"][override.sample_name]}
        config["test_dataset"][override.sample_name].update(splits=["10"], version=override.version)


class BenchmarkConfig(BaseModel):
    """Low-overhead per-rank benchmark evidence, independent of TensorBoard."""

    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    sample_interval_seconds: float = Field(default=1.0, ge=0.1, allow_inf_nan=False)
    warmup_steps: int = Field(default=100, ge=0)
    gpu_timing_interval: int = Field(default=10, ge=0)


class MLPFConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: Dataset
    data_dir: str | Dict[str, str]  # One TFDS directory, or {source: directory} for trainings on several detectors (data_dir_for).
    model: ModelArchitectureConfig
    conv_type: ModelType

    batch_size: Optional[int] = None
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)

    # Missing fields from spec
    backend: Optional[str] = None
    threads: Optional[int] = None
    gpu_type: Optional[str] = None
    mem_per_gpu_mb: Optional[int] = None
    slurm_partition: Optional[str] = None
    slurm_runtime: Optional[str] = None

    # Model dimensions (derived from dataset)
    input_dim: Optional[int] = None
    num_classes: Optional[int] = None
    elemtypes_nonzero: Optional[List[int]] = None

    # Training parameters
    seed: int = Field(default=12345, ge=0)
    num_steps: int = 100000
    stop_after_step: Optional[int] = Field(default=None, gt=0, description="Stop this segment at a global step without changing the LR schedule")
    durable_training_dir: Optional[str] = None  # optional single-worker checkpoint and telemetry location
    max_training_seconds: Optional[float] = Field(
        default=None, gt=0, description="Soft training deadline, followed by final validation; with several ranks, rank 0's clock decides for all"
    )
    patience: int = Field(default=10000, ge=0, description="Consecutive validation cycles without loss improvement before early stopping")
    checkpoint_freq: int = 10000
    checkpoint_steps: List[int] = Field(
        default_factory=list,
        description="Steps that always get a checkpoint, kept regardless of checkpoint cleanup (e.g. the decay starts of WSD branches)",
    )
    checkpoint_keep: Optional[int] = Field(default=None, ge=1, description="Number of rolling checkpoints to retain; defaults to patience")
    val_freq: int = 10000
    test_freq: Optional[int] = Field(
        default=None, gt=0, description="Steps between periodic test inference and plots in all mode. Defaults to every validation cycle."
    )
    num_workers: int = 8
    num_workers_total: Optional[int] = Field(
        default=None,
        ge=1,
        description="Per-rank worker budget of the training loaders, split across the train groups (each gets max(1, total // groups)); "
        "unset: num_workers per group",
    )
    prefetch_factor: int = 2
    max_open_readers: Optional[int] = 64  # cap on open array_record shard readers per worker; excess are closed to bound FD usage
    gpu_batch_multiplier: int = 1
    gradient_accumulation_steps: int = Field(default=1, gt=0)
    # Also use effective-batch normalization when an opted-in job fits in one pass.
    normalize_effective_batch: bool = False
    device_microbatch_policy: DeviceMicrobatchPolicy | None = None
    gpu_requirement: GPURequirement | None = None
    dtype: str = "float32"
    lr: float = 0.0001
    weight_decay: float = 0.01
    optimizer: OptimizerType = OptimizerType.ADAMW
    lr_schedule: LRSchedule = LRSchedule.COSINEDECAY
    lr_schedule_config: Dict[str, Any] = Field(default_factory=dict)
    task_loss_weights: TaskLossWeights = Field(default_factory=TaskLossWeights)
    lr_finder: LRFinderConfig = Field(default_factory=LRFinderConfig)
    pad_to_multiple_elements: Optional[int] = None  # pad the dataset to multiples of this value
    # Element kinds read from general *_full datasets, in element-type order (type = position + 1).
    # Kinds: track, cluster, hit_tracker, hit_calo. Only used for datasets whose name ends in _full.
    full_elements: List[str] = Field(default_factory=lambda: ["hit_tracker", "hit_calo"])
    validation_diagnostics_batches: int = 0  # batches per rank for domain, momentum, and hit-grouping diagnostics; 0 disables extras

    validation_linear_probe: bool = False  # frozen hit-instance ARI and calo continuation probes on diagnostic batches
    validation_linear_probe_max_events: int = Field(default=16, ge=8)  # per rank; every fourth event is held out
    validation_particle_metrics: bool = True  # matched-particle metrics (metrics/particle/*) in validation; slow on large (pu200) events
    validation_particle_metrics_max_events: int = Field(default=128, ge=0)  # per rank, sampled across validation; 0 matches every event

    # Flags
    train: bool = False
    lr_find: bool = False  # run the LR range test instead of the training loop (set by the lr-find command)
    test: bool = False
    compile: bool = False
    make_plots: bool = True
    validation_test_mode: Literal["all", "final", "disabled"] = "all"
    sort_data: bool = False
    sampler_mode: DatasetSamplerMode = DatasetSamplerMode.SHARD_CONSECUTIVE  # use interleaved-shards for groups of several samples
    train_webdav_url: str | None = None  # optional HTTPS mirror for sequential-stream training; metadata and validation remain local
    load: Optional[str] = None  # path to model and optimizer checkpoint to load
    relaxed_load: bool = False  # if enabled, skip layer mismatch and optimizer in loading
    load_weights_only: bool = False  # load only the model weights from --load; optimizer, LR schedule, RNG, sampler and step start fresh
    sampler_from_scratch: bool = False  # start the sampler from scratch (without resuming the sampler state)

    # Logging
    comet: bool = False
    comet_offline: bool = False
    comet_name: str = "particleflow"
    tensorboard_step_freq: int = 100
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)

    raytune: Dict[str, Any] = Field(default_factory=dict)

    # Dataset specific
    train_dataset: Optional[Dict[str, Dict[str, PhysicalDataset]]] = None
    valid_dataset: Optional[Dict[str, Dict[str, PhysicalDataset]]] = None
    test_dataset: Dict[str, TestDatasetEntry] = Field(default_factory=dict)
    enabled_test_datasets: List[str] = Field(default_factory=list)

    # Sample limits
    ntrain: Optional[int] = None  # number of training events
    train_fraction: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        description="Fraction of each training configuration to keep after sample limits, unless the train group sets its own",
    )
    nvalid: Optional[int] = None  # number of validation events, ran at periodic intervals during training
    ntest: Optional[int] = None  # number of testing events, ran at the end of the training
    # Split the held-out TFDS "test" split of every configuration by event index: even events validate, odd events test.
    # Off: validation and testing both read every held-out event. nvalid/ntest take the first events of their half.
    valid_test_split: bool = False
    data_config: Optional[List[str]] = None  # used to limit the data loading to the specified configurations (e.g. config split 1 only)

    # Multi-GPU
    gpus: int = 0

    @model_validator(mode="after")
    def populate_defaults(self, info: ValidationInfo) -> "MLPFConfig":
        self._validate_training_options()
        self.conv_type = ModelType(self.model.type)
        if self.model.backbone is None:
            self.model.backbone = BackboneConfig()
        if self.model.backbone.num_convs is None:
            sub_config = getattr(self.model, self.conv_type.value)
            if sub_config is not None and hasattr(sub_config, "num_convs"):
                self.model.backbone.num_convs = sub_config.num_convs
        if self.uses_full_datasets():
            self._populate_full_defaults(allow_legacy_zero_hit_features=bool((info.context or {}).get("allow_legacy_zero_hit_features")))
        if self.dataset.value in X_FEATURES:
            if self.input_dim is None:
                self.input_dim = len(X_FEATURES[self.dataset.value])
            if self.num_classes is None:
                self.num_classes = len(CLASS_LABELS[self.dataset.value])
            if self.elemtypes_nonzero is None:
                self.elemtypes_nonzero = ELEM_TYPES_NONZERO[self.dataset.value]
        if self.model.output_mode == OutputMode.SET:
            if self.dataset not in HIT_TYPE_DATASETS:
                raise ValueError("model.output_mode='set' is supported only for the hit datasets (*_hits)")
            if self.model.set_decoder is None:
                self.model.set_decoder = SetDecoderConfig()
            if self.model.backbone.mode != BackboneMode.SHARED:
                raise ValueError("model.output_mode='set' currently requires model.backbone.mode='shared'")
        if self.model.feature_bag:
            if self.model.input_encoding != InputEncoding.SPLIT:
                raise ValueError("model.feature_bag requires model.input_encoding='split': the element type is not a feature")
            if not self.model.input_normalization:
                raise ValueError("model.feature_bag requires model.input_normalization")
            unsupported = sorted(
                name
                for name, _ in self._samples()
                if not self._is_track_cluster(name) or SOURCE_LABELS.get(dataset_source_id(name)) not in TRACK_CLUSTER_SOURCES
            )
            if unsupported:
                raise ValueError(
                    f"model.feature_bag supports track/cluster samples of {list(TRACK_CLUSTER_SOURCES)} "
                    f"(*_full samples with full_elements={TRACK_CLUSTER_FULL_ELEMENTS}), not {unsupported}"
                )
        if self.model.input_normalization:
            hits = sorted(name for name, _ in self._samples() if not self._is_track_cluster(name))
            if hits:
                raise ValueError(
                    f"model.input_normalization supports track/cluster samples (*_full samples with full_elements={TRACK_CLUSTER_FULL_ELEMENTS}), "
                    f"not {hits} with full_elements={self.full_elements}"
                )
            for dataset, version in self.normalization_versions().items():
                load_stats(dataset, version)
        if isinstance(self.data_dir, dict):
            missing = sorted(name for name, _ in self._samples() if SOURCE_LABELS[dataset_source_id(name)] not in self.data_dir)
            if missing:
                raise ValueError(f"data_dir has directories for {sorted(self.data_dir)}, but not for the samples {missing}")
        return self

    def _validate_training_options(self):
        if self.device_microbatch_policy is not None and not self.normalize_effective_batch:
            raise ValueError("A device microbatch policy requires effective-batch loss normalization")
        if self.normalize_effective_batch or self.gradient_accumulation_steps > 1:
            if self.lr_find:
                raise ValueError("Learning-rate finding does not support effective-batch accumulation")
            if self.task_loss_weights.method == "famo":
                raise ValueError("FAMO does not support effective-batch accumulation")
        if self.test_freq is not None and (self.val_freq <= 0 or self.test_freq % self.val_freq):
            raise ValueError("test_freq must be a multiple of a positive val_freq")

    def _populate_full_defaults(self, *, allow_legacy_zero_hit_features):
        """Input layout of the general *_full datasets, which support only the set output."""
        if self.model.output_mode != OutputMode.SET:
            raise ValueError("the general *_full datasets support only model.output_mode='set'")
        # General *_full datasets: the selected element kinds define the input layout
        # (element type = position in full_elements + 1, width = widest selected kind).
        unknown = set(self.full_elements) - set(FULL_ELEMENT_WIDTHS)
        if not self.full_elements or unknown or len(set(self.full_elements)) != len(self.full_elements):
            raise ValueError(f"full_elements must be distinct kinds from {sorted(FULL_ELEMENT_WIDTHS)}, got {self.full_elements}")
        widths = FULL_ELEMENT_WIDTHS_BY_SOURCE.get(self.dataset.value.split("_")[0], FULL_ELEMENT_WIDTHS)
        if self.input_dim is None:
            self.input_dim = max(widths[kind] for kind in self.full_elements)
        # Hit features exist only on hit rows: selections without hits would get only all-zero columns.
        if self.model.hit_feature_engineering.enabled and not set(self.full_elements) & {"hit_tracker", "hit_calo"}:
            if not allow_legacy_zero_hit_features:
                raise ValueError(
                    f"full_elements={self.full_elements} has no hits, so the engineered hit features would be all zeros: "
                    "set model.hit_feature_engineering.enabled false"
                )
            # Saved input projections can still contain the zero columns. The checkpoint loader trims those weights.
            self.model.hit_feature_engineering.enabled = False
        if self.elemtypes_nonzero is None:
            self.elemtypes_nonzero = list(range(1, len(self.full_elements) + 1))

    def data_dir_for(self, sample_name):
        """TFDS directory of a sample: data_dir, or its detector's entry when data_dir is {source: directory}."""
        if isinstance(self.data_dir, str):
            return self.data_dir
        return self.data_dir[SOURCE_LABELS[dataset_source_id(sample_name)]]

    def uses_full_datasets(self):
        """True if any train/validation/test sample is a general *_full dataset."""
        return any(name.endswith("_full") for name, _ in self._samples())

    def hit_element_codes(self) -> dict[int, int]:
        """Map legacy tracker/calo hit codes to the selected input layout."""
        if self.dataset not in HIT_TYPE_DATASETS:
            return {}
        elements = self.full_elements if self.uses_full_datasets() else ("hit_tracker", "hit_calo")
        return {legacy: elements.index(kind) + 1 for legacy, kind in ((1, "hit_tracker"), (2, "hit_calo")) if kind in elements}

    def _samples(self):
        """{(name, version)} of the train, validation and test samples."""
        samples = {(name, entry.version) for name, entry in self.test_dataset.items()}
        for groups in (self.train_dataset or {}, self.valid_dataset or {}):
            for by_type in groups.values():
                for physical in by_type.values():
                    samples.update((name, sample.version) for name, sample in physical.samples.items())
        return samples

    def _is_track_cluster(self, sample_name):
        """True for track/cluster samples, and for general *_full samples read as tracks and clusters only."""
        input_type = dataset_input_type_id(sample_name)
        return input_type == INPUT_TYPE_IDS["pf"] or (input_type == INPUT_TYPE_IDS["full"] and self.full_elements == TRACK_CLUSTER_FULL_ELEMENTS)

    def normalization_versions(self):
        """{statistics dataset: version} of the samples, e.g. {"cld": "3.4.0"} or {"cld_full": "1.0.0"}, the statistics of the general datasets."""
        datasets = {}
        for name, _ in self._samples():
            source = SOURCE_LABELS[dataset_source_id(name)]
            dataset = f"{source}_full" if dataset_input_type_id(name) == INPUT_TYPE_IDS["full"] else source
            if datasets.setdefault(source, dataset) != dataset:
                raise ValueError(f"input normalization takes the {source} samples from either the *_pf or the *_full datasets, not both")
        return {datasets[source]: version for source, version in self.dataset_versions().items()}

    def dataset_versions(self):
        """{dataset: version} of the samples, e.g. {"cld": "3.2.1"}; the samples of a dataset share one version."""
        versions = {}
        for name, version in self._samples():
            dataset = SOURCE_LABELS[dataset_source_id(name)]
            if version is not None and versions.setdefault(dataset, version) != version:
                raise ValueError(f"{dataset} samples have versions {versions[dataset]} and {version}")
        return versions

    @model_validator(mode="after")
    def validate_wsd_schedule(self) -> "MLPFConfig":
        if self.lr_schedule == LRSchedule.WSD:
            wsd = WSDScheduleConfig(**self.lr_schedule_config.get("wsd", {}))
            decay_steps = wsd.num_decay_steps(self.num_steps)
            if self.num_steps - decay_steps < wsd.warmup_steps:
                raise ValueError(
                    f"the wsd warmup ({wsd.warmup_steps} steps) and decay ({decay_steps} steps) do not fit in num_steps={self.num_steps}"
                )
        return self

    @model_validator(mode="after")
    def validate_dataset_weights(self) -> "MLPFConfig":
        """Step weights go on every train group of a detector or on none; weights and train fractions never go on validation groups."""
        for detector, groups in (self.train_dataset or {}).items():
            weights = {name: group.weight for name, group in groups.items()}
            if len({weight is None for weight in weights.values()}) > 1:
                raise ValueError(f"set weight on every train_dataset.{detector} group or on none, got {weights}")
        for detector, groups in (self.valid_dataset or {}).items():
            weighted = [name for name, group in groups.items() if group.weight is not None]
            if weighted:
                raise ValueError(f"weight only applies to train groups, but valid_dataset.{detector} sets it on {weighted}")
            subsampled = [name for name, group in groups.items() if group.train_fraction is not None]
            if subsampled:
                raise ValueError(f"train_fraction only applies to train groups, but valid_dataset.{detector} sets it on {subsampled}")
        return self

    def flatten_config(self, prefix=""):
        """Flatten the nested configuration into a dot-separated path dictionary."""
        d = self.model_dump()
        items = {}

        def _flatten(d, prefix=""):
            for k, v in d.items():
                new_key = f"{prefix}.{k}" if prefix else k
                if isinstance(v, dict):
                    _flatten(v, new_key)
                elif isinstance(v, Enum):
                    items[new_key] = v.value
                else:
                    items[new_key] = v

        _flatten(d, prefix)
        return items

    @classmethod
    def from_saved(cls, config: dict):
        """Load archived metadata without reviving retired losses or all-zero hit features."""
        config = dict(config)
        config.pop("reset_task_loss_weights", None)
        task_weights = config.get("task_loss_weights")
        if isinstance(task_weights, dict):
            task_weights = {key: value for key, value in task_weights.items() if key not in {"calibration_steps", "min_weight", "max_weight"}}
            if task_weights.get("method") == "calibrated":
                task_weights["method"] = "fixed"
            config["task_loss_weights"] = task_weights
        return cls.model_validate(config, context={"allow_legacy_zero_hit_features": True})

    @staticmethod
    def from_spec(
        spec_file: str,
        model_name: str,
        production_name: str,
        args=None,
        extra_args=None,
    ):
        spec = load_spec(spec_file)

        if model_name not in spec["models"]:
            raise ValueError(f"Model {model_name} not found in spec")
        if production_name not in spec["productions"]:
            raise ValueError(f"Production {production_name} not found in spec")

        model_config = spec["models"][model_name]
        production_config = spec["productions"][production_name]
        config_dict, dataset_name = _build_base_config(spec, model_config, production_config)
        _apply_namespace_overrides(config_dict, args, MLPFConfig.model_fields)
        config_dict["data_dir"] = parse_data_dir(config_dict["data_dir"])
        _apply_extra_arg_overrides(config_dict, extra_args)
        _normalize_data_config(config_dict)
        _build_dataset_configs(config_dict, model_config, dataset_name)
        # Dataset defaults are generated after ordinary overrides so data_config
        # can filter splits. Validate and apply explicit dataset overrides to those defaults.
        _apply_dataset_overrides(config_dict, extra_args)
        if getattr(args, "pipeline", False):
            _apply_pipeline_overrides(config_dict, dataset_name)

        if "test_dataset" in config_dict:
            config_dict["enabled_test_datasets"] = list(config_dict["test_dataset"].keys())
        if getattr(args, "test_datasets", None):
            config_dict["enabled_test_datasets"] = args.test_datasets
        config_dict = _resolve_paths_recursive(config_dict, spec)
        config = MLPFConfig.model_validate(config_dict)
        # Fresh recipes choose the representation from the input layout, not the backbone.
        # Saved configs are deserialized separately and retain their original widths.
        if "hit_type_encoding" not in config.model.model_fields_set and not config.model.zero_hit_type and config.hit_element_codes():
            config.model.hit_type_encoding = "categorical"
        return config
