import os
import hashlib
from pathlib import Path


from mlpf.conf import EDM4HEP, KEY4HEP_TRACKER_HITS, ParticleFeatures as GenFeatures

from mlpf.data.target_building import (  # noqa: F401  (re-exported for existing key4hep callers)
    SparseMatrixCOO,
    EventData,
    map_pdgid_to_candid,
    map_charged_to_neutral,
    map_neutral_to_charged,
    represented_pid,
    sanitize,
    weighted_avg_and_std,
    filter_adj,
    assign_to_recoobj,
    get_particle_feature_matrix,
    get_feature_matrix,
    compute_met,
    assign_genparticles_to_obj_and_merge,
    visibility_mask,
)
from mlpf.data.full_targets import TruthLinks, build_full_targets, parents_from_daughters

# Set these before importing numerical libraries to avoid OpenBLAS thread-init failures.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import glob
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import awkward
import fastjet
import numpy as np
import tqdm
import uproot
import vector
from scipy.sparse import coo_matrix

from mlpf.data.key4hep.idea_tracks import (
    TRACK_PT_PER_TESLA_MM,
    TRACK_SOURCE,
    PROXY_TRACK_SOURCE,
    TRACK_COLLECTION,
    TRACK_QUALITY_POLICY,
    TRACK_TRUTH_POLICY,
    TRACK_TRUTH_MIN_PURITY,
    TRACK_HIT_COLLECTIONS,
    TRACK_HIT_LINKS,
    fitted_track_selection,
    fitted_track_truth,
    preferred_track_representatives,
    validate_track_provenance,
)
from mlpf.data.key4hep.ild import PROVENANCE as ILD_PROVENANCE, pfo_representatives, track_truth as ild_track_truth

# Type aliases for clarity


@dataclass
class HitCollections:
    ECALOther: Optional[awkward.Array] = None
    ECALBarrel: Optional[awkward.Array] = None
    ECALEndcap: Optional[awkward.Array] = None
    HCALBarrel: Optional[awkward.Array] = None
    HCALEndcap: Optional[awkward.Array] = None
    HCALOther: Optional[awkward.Array] = None
    MUON: Optional[awkward.Array] = None
    LumiCalHits: Optional[awkward.Array] = None
    ITrackerHits: Optional[awkward.Array] = None
    ITrackerEndcapHits: Optional[awkward.Array] = None
    OTrackerHits: Optional[awkward.Array] = None
    OTrackerEndcapHits: Optional[awkward.Array] = None
    VXDTrackerHits: Optional[awkward.Array] = None
    VXDEndcapTrackerHits: Optional[awkward.Array] = None


@dataclass
class EventRecord:
    X_track: np.ndarray
    X_cluster: np.ndarray
    X_hit_tracker: np.ndarray
    X_hit_calo: np.ndarray
    ytarget_track: np.ndarray
    ytarget_cluster: np.ndarray
    ycand_track: np.ndarray
    ycand_cluster: np.ndarray
    genmet: float
    genjet: np.ndarray
    targetjet: np.ndarray
    # per ytarget row: the target's class changed charge to fit its element (see represented_pid)
    ytarget_track_charge_flip: np.ndarray
    ytarget_cluster_charge_flip: np.ndarray

    def keys(self):
        return self.__dataclass_fields__.keys()


jetdef = fastjet.JetDefinition(fastjet.ee_genkt_algorithm, 0.4, -1.0)
jet_ptcut = 5

# A status-1 genparticle enters the target if it deposits at least this fraction of its energy in
# reconstructed hits, or at least this absolute amount. The absolute term is what keeps MIPs, whose
# deposit is roughly independent of momentum.
#
# The absolute term is a detector-dependent scale: it has to sit below the MIP peak and above the
# noise, and the MIP peak scales with calorimeter depth. Median muon deposit is ~4 GeV on MAIA but
# only ~2 GeV on CLD, so set to 0.5 GeV
visible_energy_fraction = 0.10
visible_energy_deposit = 0.5  # GeV

# PR #490: Let a long-lived neutral parent that decayed outside the
# detector stand in for its status-1 daughters, which the simulation never propagated, since the
# parent is what the detector actually saw.
#
# This has to apply to BOTH sides or it biases the comparison. In the target it admits the parent
# (find_surrogate_ancestors, decided on deposited hits); in the truth reference it admits the same
# parent in place of the daughters that the propagated-bit filter removes
# (find_surrogate_ancestors_from_record, decided on the simulator endpoint bits, since the hit
# adjacency does not exist yet at that point). Enabling it on the target alone pushes the response
# above 1, because the reference no longer contains the energy the target just gained.
#
# Set False to recover the previous behaviour on both sides.
use_surrogate_ancestors = True

track_coll = "SiTracks_Refitted"
mc_coll = "MCParticles"

# CLIC/CLD names, for the tools that read them from here; process_one_file takes each
# detector's names from its EDM4HEP.Detector
tracker_hit_relations = {hits: relation for hits, (relation, _) in KEY4HEP_TRACKER_HITS.items()}
tracker_hit_sim = {hits: sim for hits, (_, sim) in KEY4HEP_TRACKER_HITS.items()}

# the feature matrices will be saved in this order
particle_feature_order = GenFeatures.get_names()

# arrange track and cluster features such that pt (et), eta, phi, p (energy) are in the same spot
# so we can easily use them in skip connections
track_feature_order = EDM4HEP.TrackFeatures.get_names()
cluster_feature_order = EDM4HEP.ClusterFeatures.get_names()
hit_feature_order = EDM4HEP.HitFeatures.get_names()


def parse_cellid_encoding(encoding: str) -> Dict[str, Tuple[int, int]]:
    """Parse a DD4hep CellIDEncoding string into bit offsets and widths.

    A negative width denotes a signed field. Offsets may be explicit, as in
    ``layer:7:6``, or implicit, as in ``system:5,side:-2,layer:6``.
    """
    fields = {}
    next_offset = 0
    for item in encoding.split(","):
        parts = [part.strip() for part in item.split(":")]
        if len(parts) == 2:
            name, width_string = parts
            offset = next_offset
        elif len(parts) == 3:
            name, offset_string, width_string = parts
            offset = int(offset_string)
        else:
            raise ValueError(f"Invalid CellIDEncoding field {item!r} in {encoding!r}")

        width = int(width_string)
        if width == 0:
            raise ValueError(f"Zero-width CellIDEncoding field {name!r} in {encoding!r}")
        fields[name] = (offset, width)
        next_offset = offset + abs(width)
    return fields


def decode_cellid_field(cellids: np.ndarray, encoding: str, field: str) -> np.ndarray:
    """Decode one integer field from an array of DD4hep cell IDs."""
    fields = parse_cellid_encoding(encoding)
    if field not in fields:
        raise KeyError(f"CellIDEncoding {encoding!r} does not contain field {field!r}")

    offset, encoded_width = fields[field]
    width = abs(encoded_width)
    unsigned_cellids = np.asarray(cellids, dtype=np.uint64)
    values = ((unsigned_cellids >> np.uint64(offset)) & np.uint64((1 << width) - 1)).astype(np.int64)
    if encoded_width < 0:
        sign_bit = 1 << (width - 1)
        values = np.where(values >= sign_bit, values - (1 << width), values)
    return values.astype(np.int32)


def get_cellid_encodings(root_file) -> Dict[str, str]:
    """Read per-collection CellIDEncoding strings from podio metadata."""
    metadata = root_file.get("metadata")
    if metadata is None:
        return {}

    arrays = metadata.arrays(["GPStringKeys", "GPStringValues"], library="ak")
    keys = awkward.to_list(arrays["GPStringKeys"][0])
    values = awkward.to_list(arrays["GPStringValues"][0])
    suffix = "__CellIDEncoding"
    encodings = {}
    for key, value in zip(keys, values):
        if key.endswith(suffix) and len(value) == 1:
            encodings[key[: -len(suffix)]] = value[0]
    return encodings


def deltaphi(phi1: float, phi2: float) -> float:
    diff = phi1 - phi2
    return np.arctan2(np.sin(diff), np.cos(diff))


def deltar(eta1: float, phi1: float, eta2: float, phi2: float) -> float:
    deta = eta1 - eta2
    dphi = deltaphi(phi1, phi2)
    return np.sqrt(deta**2 + dphi**2)


# https://stackoverflow.com/questions/2413522/weighted-standard-deviation-in-numpy


def track_pt(omega: np.ndarray, b_field: float) -> np.ndarray:
    return TRACK_PT_PER_TESLA_MM * np.abs(b_field / omega)


_warned_missing_cellid_encoding = set()


def hits_to_features(
    hit_data: awkward.Array,
    iev: int,
    coll: str,
    feats: List[str],
    cellid_encoding: Optional[str] = None,
    require_cellid_encoding: bool = True,
    is_tracker: bool = False,
) -> awkward.Record:
    available_fields = hit_data.fields
    feat_arr = {}
    n_hits = 0
    # first find the number of hits from any available field
    for field in available_fields:
        if field.startswith(coll + "."):
            n_hits = len(hit_data[field][iev])
            break

    for f in feats:
        full_f = coll + "." + f
        if full_f in available_fields:
            feat_arr[f] = hit_data[full_f][iev]
        elif f == "energy" and coll + ".eDep" in available_fields:
            feat_arr[f] = hit_data[coll + ".eDep"][iev]
        elif f == "energyError" and coll + ".eDepError" in available_fields:
            feat_arr[f] = hit_data[coll + ".eDepError"][iev]
        else:
            print(f"feature {full_f} not available in {coll}")
            feat_arr[f] = np.zeros(n_hits, dtype=np.float32)

    # set the subdetector type. Match the calorimeter prefix case-insensitively: CLIC and CLD
    # name their collections ECAL*/HCAL*, but MAIA uses Ecal*/Hcal*, which a case-sensitive
    # match sends to the "other" bucket along with the muon system.
    sdcoll = "subdetector"
    feat_arr[sdcoll] = np.zeros(n_hits, dtype=np.int32)
    if coll.lower().startswith("ecal"):
        feat_arr[sdcoll][:] = 0
    elif coll.lower().startswith("hcal"):
        feat_arr[sdcoll][:] = 1
    elif is_tracker or "Tracker" in coll or "VXD" in coll or coll == "SETSpacePoints":
        # is_tracker for the collections the names miss, such as MAIA's ITBarrelHits/OTBarrelHits
        feat_arr[sdcoll][:] = 3
    else:
        feat_arr[sdcoll][:] = 2

    # Keep tracker and calorimeter hits on their respective model input branches.
    feat_arr["elemtype"] = np.where(feat_arr[sdcoll] == 3, 1, 2).astype(np.int32)

    # Preserve the exact DD4hep detector surface identity. Layer numbers are
    # local to a detector system, so system and signed side must be retained as
    # well. Hit-based models require these fields in CellIDEncoding metadata.
    # MAIA's legacy sample omits this metadata and uses track/cluster inputs;
    # its explicit opt-out leaves unknown surface fields zero rather than
    # guessing an encoding. Collections without a side field (for example
    # LumiCal) use the neutral value zero.
    cellids = np.asarray(feat_arr["cellID"], dtype=np.uint64)
    # Older Marlin conversions can persist an empty string for absent metadata.
    if not require_cellid_encoding and cellid_encoding is not None and not cellid_encoding.strip():
        cellid_encoding = None
    cellid_fields = parse_cellid_encoding(cellid_encoding) if cellid_encoding is not None else {}
    if np.any(feat_arr[sdcoll] == 3) and not {"system", "side", "layer"}.issubset(cellid_fields):
        if require_cellid_encoding:
            raise RuntimeError(f"Tracker collection {coll!r} has no valid system/side/layer CellIDEncoding")
        if coll not in _warned_missing_cellid_encoding:
            print(f"WARNING: tracker collection {coll!r} has no system/side/layer CellIDEncoding, setting those fields to zero")
            _warned_missing_cellid_encoding.add(coll)
    for field in ("system", "side", "layer"):
        if field in cellid_fields:
            feat_arr[field] = decode_cellid_field(cellids, cellid_encoding, field)
        else:
            feat_arr[field] = np.zeros(n_hits, dtype=np.int32)

    # precompute some approximate et, eta, phi
    if n_hits > 0:
        pos_mag = np.sqrt(feat_arr["position.x"] ** 2 + feat_arr["position.y"] ** 2 + feat_arr["position.z"] ** 2)
        px = (feat_arr["position.x"] / pos_mag) * feat_arr["energy"]
        py = (feat_arr["position.y"] / pos_mag) * feat_arr["energy"]
        pz = (feat_arr["position.z"] / pos_mag) * feat_arr["energy"]
        feat_arr["et"] = np.sqrt(px**2 + py**2)
        # add small epsilon to energy to avoid division by zero or log of zero
        eps = 1e-12
        feat_arr["eta"] = 0.5 * np.log((feat_arr["energy"] + pz + eps) / (feat_arr["energy"] - pz + eps))
        feat_arr["sin_phi"] = py / (feat_arr["energy"] + eps)
        feat_arr["cos_phi"] = px / (feat_arr["energy"] + eps)
    else:
        feat_arr["et"] = np.zeros(0, dtype=np.float32)
        feat_arr["eta"] = np.zeros(0, dtype=np.float32)
        feat_arr["sin_phi"] = np.zeros(0, dtype=np.float32)
        feat_arr["cos_phi"] = np.zeros(0, dtype=np.float32)

    return awkward.Record(feat_arr)


def get_hit_matrix_and_genadj(
    hit_data: Dict[str, awkward.Array],
    calohit_links: awkward.Record,
    tracker_links: awkward.Record,
    iev: int,
    collectionIDs: Dict[str, int],
    mcp_id: int,
    cellid_encodings: Optional[Dict[str, str]] = None,
    require_cellid_encoding: bool = True,
    tracker_relations: Optional[Dict[str, Tuple[str, str]]] = None,
    sim_info: Optional[Dict[str, Any]] = None,
) -> Tuple[awkward.Record, SparseMatrixCOO, Dict[Tuple[int, int], int]]:
    """Hit features and direct MC-particle-to-hit links.

    If ``sim_info`` is a dict, it is filled with per-hit SimTrackerHit truth for the
    full dataset view: ``momentum`` [n_hit, 3] (GeV, zero for calorimeter hits or
    when the momentum branches were not loaded) and ``unsaved_secondary`` [n_hit]
    (SimTrackerHit quality bit 30, produced by an MC particle that was not stored).
    """
    # tracker hit collection -> (reco -> sim hit relation, SimTrackerHit collection)
    relations = KEY4HEP_TRACKER_HITS if tracker_relations is None else tracker_relations
    feats = [
        "type",
        "cellID",
        "energy",
        "energyError",
        "time",
        "position.x",
        "position.y",
        "position.z",
    ]

    hit_idx_global = 0
    hit_idx_global_to_local = {}
    hit_feature_matrix = []

    # add all edges from genparticle to hit
    genparticle_to_hit_matrix_coo0 = []
    genparticle_to_hit_matrix_coo1 = []
    genparticle_to_hit_matrix_w = []
    sim_momentum = []
    sim_unsaved = []

    for col in sorted(hit_data.keys()):
        icol = collectionIDs[col]
        encoding = cellid_encodings.get(col) if cellid_encodings is not None else None
        if encoding is None and cellid_encodings is not None and col in relations:
            # digitised tracker hits keep the cellID of their sim hits; MAIA stores the encoding
            # for the sim collections only
            encoding = cellid_encodings.get(relations[col][1])
        hit_features = hits_to_features(hit_data[col], iev, col, feats, encoding, require_cellid_encoding, col in relations)
        n_hits = len(hit_features["energy"])
        # keep the source collection of every hit, so later steps can select a detector system
        # by collection; subdetector alone cannot tell the muon system from LumiCal on CLIC.
        # Rebuilt from a dict because awkward.with_field broadcasts on a Record, nesting every field.
        hit_features = awkward.Record({**{k: hit_features[k] for k in hit_features.fields}, "collectionID": np.full(n_hits, icol, dtype=np.int64)})
        hit_feature_matrix.append(hit_features)

        if col in relations:
            rel_name, sim_name = relations[col]

            # Reco -> Sim mapping
            rel_from = tracker_links[f"_{rel_name}_from/_{rel_name}_from.index"][iev]
            rel_to = tracker_links[f"_{rel_name}_to/_{rel_name}_to.index"][iev]
            reco_to_sim = {f: t for f, t in zip(rel_from, rel_to)}

            # Sim -> MCParticle mapping
            sim_mcp_idx = tracker_links[f"_{sim_name}_particle/_{sim_name}_particle.index"][iev]
            sim_mcp_cid = tracker_links[f"_{sim_name}_particle/_{sim_name}_particle.collectionID"][iev]
            sim_fields = tracker_links.fields
            momentum_keys = [f"{sim_name}/{sim_name}.momentum.{axis}" for axis in "xyz"]
            sim_p = (
                np.stack([np.asarray(tracker_links[key][iev], dtype=np.float32) for key in momentum_keys], axis=-1)
                if all(key in sim_fields for key in momentum_keys)
                else None
            )
            quality_key = f"{sim_name}/{sim_name}.quality"
            sim_quality = np.asarray(tracker_links[quality_key][iev], dtype=np.int64) if quality_key in sim_fields else None
        else:
            reco_to_sim = None

        for ihit in range(n_hits):
            hit_idx_global_to_local[hit_idx_global] = (icol, ihit)
            hit_momentum = (0.0, 0.0, 0.0)
            hit_unsaved = False

            if reco_to_sim and ihit in reco_to_sim:
                isim = reco_to_sim[ihit]
                if sim_p is not None and isim < len(sim_p):
                    hit_momentum = tuple(sim_p[isim])
                if sim_quality is not None and isim < len(sim_quality):
                    hit_unsaved = bool(sim_quality[isim] & (1 << 30))
                if isim < len(sim_mcp_idx) and sim_mcp_cid[isim] == mcp_id:
                    mcp_idx = sim_mcp_idx[isim]
                    genparticle_to_hit_matrix_coo0.append(mcp_idx)
                    genparticle_to_hit_matrix_coo1.append(hit_idx_global)
                    # the genparticle is the sole contributor to this tracker hit, so it
                    # gets the full deposited energy. Weights are energies in GeV
                    # throughout this matrix, see the calorimeter branch below.
                    genparticle_to_hit_matrix_w.append(hit_features["energy"][ihit])

            sim_momentum.append(hit_momentum)
            sim_unsaved.append(hit_unsaved)
            hit_idx_global += 1

    hit_idx_local_to_global = {v: k for k, v in hit_idx_global_to_local.items()}
    hit_feature_matrix = awkward.Record(
        {k: awkward.concatenate([hit_feature_matrix[i][k] for i in range(len(hit_feature_matrix))]) for k in hit_feature_matrix[0].fields}
    )

    if "CalohitMCTruthLink.weight" in calohit_links.fields:
        calohit_to_gen_weight = calohit_links["CalohitMCTruthLink.weight"][iev]
        calohit_to_gen_calo_colid = calohit_links["_CalohitMCTruthLink_from/_CalohitMCTruthLink_from.collectionID"][iev]
        calohit_to_gen_gen_colid = calohit_links["_CalohitMCTruthLink_to/_CalohitMCTruthLink_to.collectionID"][iev]
        calohit_to_gen_calo_idx = calohit_links["_CalohitMCTruthLink_from/_CalohitMCTruthLink_from.index"][iev]
        calohit_to_gen_gen_idx = calohit_links["_CalohitMCTruthLink_to/_CalohitMCTruthLink_to.index"][iev]

        # The link weights are proportional to the energy the genparticle deposited in the
        # hit, but the constant of proportionality differs per subdetector (it absorbs the
        # sampling fraction), so the raw weights cannot be summed across collections. Take
        # each genparticle's *share* of the total weight on its hit and scale that by the
        # calibrated hit energy instead: that is its contribution in GeV, independent of
        # whatever convention the weights follow.
        hit_energy = awkward.to_numpy(hit_feature_matrix["energy"])
        link_gen_idx, link_hit_idx, link_w = [], [], []
        for calo_colid, calo_idx, gen_colid, gen_idx, w in zip(
            calohit_to_gen_calo_colid,
            calohit_to_gen_calo_idx,
            calohit_to_gen_gen_colid,
            calohit_to_gen_gen_idx,
            calohit_to_gen_weight,
        ):
            if (calo_colid, calo_idx) in hit_idx_local_to_global:
                link_gen_idx.append(gen_idx)
                link_hit_idx.append(hit_idx_local_to_global[(calo_colid, calo_idx)])
                link_w.append(w)

        if len(link_w) > 0:
            link_hit_idx = np.array(link_hit_idx, dtype=np.int64)
            link_w = np.array(link_w, dtype=np.float64)
            w_per_hit = np.bincount(link_hit_idx, weights=link_w, minlength=len(hit_energy))[link_hit_idx]
            share = np.divide(link_w, w_per_hit, out=np.zeros_like(link_w), where=w_per_hit > 0)
            genparticle_to_hit_matrix_coo0.extend(link_gen_idx)
            genparticle_to_hit_matrix_coo1.extend(link_hit_idx.tolist())
            genparticle_to_hit_matrix_w.extend((share * hit_energy[link_hit_idx]).tolist())

    if sim_info is not None:
        sim_info["momentum"] = np.asarray(sim_momentum, dtype=np.float32).reshape(-1, 3)
        sim_info["unsaved_secondary"] = np.asarray(sim_unsaved, dtype=bool)

    return (
        hit_feature_matrix,
        (
            np.array(genparticle_to_hit_matrix_coo0, dtype=np.int32),
            np.array(genparticle_to_hit_matrix_coo1, dtype=np.int32),
            np.array(genparticle_to_hit_matrix_w, dtype=np.float32),
        ),
        hit_idx_local_to_global,
    )


CALOHIT_LINK_FIELDS = (
    "CalohitMCTruthLink.weight",
    "_CalohitMCTruthLink_to/_CalohitMCTruthLink_to.collectionID",
    "_CalohitMCTruthLink_to/_CalohitMCTruthLink_to.index",
    "_CalohitMCTruthLink_from/_CalohitMCTruthLink_from.collectionID",
    "_CalohitMCTruthLink_from/_CalohitMCTruthLink_from.index",
)


def append_relation_truth_links(calohit_links: awkward.Array, arrs: Any, relation: str, collectionIDs: Dict[str, int], mcp_id: int) -> awkward.Array:
    """Add CalohitMCTruthLink-style hit -> MCParticle links for hits whose only route to truth is a
    reco -> SimCalorimeterHit relation, following each sim hit to its CaloHitContributions.

    Each MCParticle is linked with the energy it contributed to the sim hit. get_hit_matrix_and_genadj
    turns the weights into per-hit shares, so a hit must not get links from both sources: the two
    weight conventions differ.
    """
    names = {v: k for k, v in collectionIDs.items()}

    def flat_ids(arr):
        return {names[int(c)] for c in np.unique(awkward.to_numpy(awkward.flatten(arr)))}

    rel_keys = [f"_{relation}_{end}/_{relation}_{end}.{field}" for end in ("from", "to") for field in ("collectionID", "index")]
    rel = arrs.arrays(rel_keys)
    sim_names = flat_ids(rel[rel_keys[2]])
    sim = {
        n: arrs.arrays(
            [
                f"{n}.contributions_begin",
                f"{n}.contributions_end",
                f"_{n}_contributions/_{n}_contributions.collectionID",
                f"_{n}_contributions/_{n}_contributions.index",
            ]
        )
        for n in sim_names
    }
    contrib_names = set().union(*(flat_ids(sim[n][f"_{n}_contributions/_{n}_contributions.collectionID"]) for n in sim_names))
    contrib = {
        n: arrs.arrays([f"{n}.energy", f"_{n}_particle/_{n}_particle.collectionID", f"_{n}_particle/_{n}_particle.index"]) for n in contrib_names
    }

    already_linked = flat_ids(calohit_links["_CalohitMCTruthLink_from/_CalohitMCTruthLink_from.collectionID"])
    overlap = flat_ids(rel[rel_keys[0]]) & already_linked
    if overlap:
        raise ValueError(f"{relation} would add truth links to {sorted(overlap)}, which CalohitMCTruthLink already links")

    links = {k: [] for k in CALOHIT_LINK_FIELDS}
    counts = []
    for iev in range(len(rel)):
        ev_sim = {n: [awkward.to_numpy(sim[n][k][iev]) for k in sim[n].fields] for n in sim_names}
        ev_contrib = {n: [awkward.to_numpy(contrib[n][k][iev]) for k in contrib[n].fields] for n in contrib_names}
        n_links = 0
        for hit_cid, hit_idx, sim_cid, sim_idx in zip(*(awkward.to_numpy(rel[k][iev]) for k in rel_keys)):
            begin, end, contrib_cid, contrib_idx = ev_sim[names[int(sim_cid)]]
            for k in range(begin[sim_idx], end[sim_idx]):
                energy, particle_cid, particle_idx = ev_contrib[names[int(contrib_cid[k])]]
                ic = contrib_idx[k]
                if particle_cid[ic] != mcp_id:
                    continue
                for key, value in zip(CALOHIT_LINK_FIELDS, (energy[ic], particle_cid[ic], particle_idx[ic], hit_cid, hit_idx)):
                    links[key].append(value)
                n_links += 1
        counts.append(n_links)

    merged = {}
    for k in CALOHIT_LINK_FIELDS:
        dtype = awkward.to_numpy(awkward.flatten(calohit_links[k])).dtype
        merged[k] = awkward.concatenate([calohit_links[k], awkward.unflatten(np.asarray(links[k], dtype=dtype), counts)], axis=1)
    return awkward.Array(merged)


def hit_cluster_adj(
    prop_data: awkward.Record,
    hit_idx_local_to_global: Dict[Tuple[int, int], int],
    iev: int,
    collectionIDs_reverse: Dict[int, str],
) -> SparseMatrixCOO:
    coll_arr = prop_data["_PandoraClusters_hits/_PandoraClusters_hits.collectionID"][iev]
    idx_arr = prop_data["_PandoraClusters_hits/_PandoraClusters_hits.index"][iev]
    hits_begin = prop_data["PandoraClusters"]["PandoraClusters.hits_begin"][iev]
    hits_end = prop_data["PandoraClusters"]["PandoraClusters.hits_end"][iev]

    # index in the array of all hits
    hit_to_cluster_matrix_coo0 = []
    # index in the cluster array
    hit_to_cluster_matrix_coo1 = []

    # weight
    hit_to_cluster_matrix_w = []

    # loop over all clusters
    for icluster in range(len(hits_begin)):
        # get the slice in the hit array corresponding to this cluster
        hbeg = hits_begin[icluster]
        hend = hits_end[icluster]
        idx_range = idx_arr[hbeg:hend]
        coll_range = coll_arr[hbeg:hend]

        # add edges from hit to cluster
        try:
            for icol, idx in zip(coll_range, idx_range):
                hit_to_cluster_matrix_coo0.append(hit_idx_local_to_global[(icol, idx)])
                hit_to_cluster_matrix_coo1.append(icluster)
                hit_to_cluster_matrix_w.append(1.0)
        except KeyError as e:
            coll_name = collectionIDs_reverse.get(icol, "unknown")
            print(f"Could not find {icol} ({coll_name}) in hit_idx_local_to_global, probably the hit collection is missing.")
            raise (e)

    return (
        np.array(hit_to_cluster_matrix_coo0),
        np.array(hit_to_cluster_matrix_coo1),
        np.array(hit_to_cluster_matrix_w),
    )


def gen_to_features(prop_data: awkward.Record, iev: int, mc_collection: Optional[str] = None) -> GenFeatures:
    mc = mc_coll if mc_collection is None else mc_collection

    gen_arr = prop_data[mc][iev]

    gen_arr = {k.replace(mc + ".", ""): gen_arr[k] for k in gen_arr.fields}

    MCParticles_p4 = vector.awk(
        awkward.zip(
            {
                "mass": gen_arr["mass"],
                "x": gen_arr["momentum.x"],
                "y": gen_arr["momentum.y"],
                "z": gen_arr["momentum.z"],
            }
        )
    )
    gen_arr["pt"] = MCParticles_p4.pt
    gen_arr["eta"] = MCParticles_p4.eta
    gen_arr["phi"] = MCParticles_p4.phi
    gen_arr["energy"] = MCParticles_p4.energy
    gen_arr["sin_phi"] = np.sin(gen_arr["phi"])
    gen_arr["cos_phi"] = np.cos(gen_arr["phi"])

    # placeholder flag
    gen_arr["ispu"] = np.zeros_like(gen_arr["phi"])

    ret: GenFeatures = {
        "PDG": gen_arr["PDG"],
        "generatorStatus": gen_arr["generatorStatus"],
        "charge": gen_arr["charge"],
        "pt": gen_arr["pt"],
        "eta": gen_arr["eta"],
        "phi": gen_arr["phi"],
        "sin_phi": gen_arr["sin_phi"],
        "cos_phi": gen_arr["cos_phi"],
        "energy": gen_arr["energy"],
        "ispu": gen_arr["ispu"],
        "simulatorStatus": gen_arr["simulatorStatus"],
        "gp_to_track": np.zeros(len(gen_arr["PDG"]), dtype=np.float64),
        "gp_to_cluster": np.zeros(len(gen_arr["PDG"]), dtype=np.float64),
        "jet_idx": np.zeros(len(gen_arr["PDG"]), dtype=np.int64),
        "daughters_begin": gen_arr["daughters_begin"],
        "daughters_end": gen_arr["daughters_end"],
        "index": prop_data[f"_{mc}_daughters/_{mc}_daughters.index"][iev],
    }

    return ret


def genparticle_track_adj(sitrack_links: Any, iev: int, track_position: Optional[np.ndarray] = None) -> SparseMatrixCOO:
    """(genparticle, track, weight) of the track truth links. track_position maps the linked
    collection's track indices to the tracks used (-1 for the others, whose links are dropped)."""
    trk_to_gen_trkidx = sitrack_links["_SiTracksMCTruthLink_from/_SiTracksMCTruthLink_from.index"][iev]
    trk_to_gen_genidx = sitrack_links["_SiTracksMCTruthLink_to/_SiTracksMCTruthLink_to.index"][iev]
    trk_to_gen_w = sitrack_links["SiTracksMCTruthLink.weight"][iev]

    genparticle_to_track_matrix_coo0 = awkward.to_numpy(trk_to_gen_genidx)
    genparticle_to_track_matrix_coo1 = awkward.to_numpy(trk_to_gen_trkidx)
    genparticle_to_track_matrix_w = awkward.to_numpy(trk_to_gen_w)
    if track_position is not None:
        genparticle_to_track_matrix_coo1 = track_position[genparticle_to_track_matrix_coo1]
        used = genparticle_to_track_matrix_coo1 >= 0
        genparticle_to_track_matrix_coo0 = genparticle_to_track_matrix_coo0[used]
        genparticle_to_track_matrix_coo1 = genparticle_to_track_matrix_coo1[used]
        genparticle_to_track_matrix_w = genparticle_to_track_matrix_w[used]

    return (
        genparticle_to_track_matrix_coo0,
        genparticle_to_track_matrix_coo1,
        genparticle_to_track_matrix_w,
    )


def cluster_to_features(
    prop_data: Any,
    hit_features: awkward.Record,
    hit_to_cluster: SparseMatrixCOO,
    iev: int,
    muon_collection_ids: Tuple[int, ...] = (),
    angles_from_position: bool = False,
) -> awkward.Record:
    cluster_arr = prop_data["PandoraClusters"][iev]
    feats = [
        "type",
        "position.x",
        "position.y",
        "position.z",
        "iTheta",
        "phi",
        "energy",
    ]
    ret = {
        feat: cluster_arr[f"PandoraClusters.{('iPhi' if feat == 'phi' and 'PandoraClusters.phi' not in cluster_arr.fields else feat)}"]
        for feat in feats
    }

    hit_idx = np.array(hit_to_cluster[0])
    cluster_idx = np.array(hit_to_cluster[1])
    cl_energy_ecal = []
    cl_energy_hcal = []
    cl_energy_other = []
    num_hits = []
    cl_sigma_x = []
    cl_sigma_y = []
    cl_sigma_z = []
    cl_num_muon_hits = []
    cl_energy_muon = []

    # Muon-system hits are picked by source collection rather than subdetector, which would also
    # catch LumiCal on CLIC. Their energies are tiny (~0.1 MeV), so the count carries the signal.
    if len(muon_collection_ids) > 0:
        is_muon_hit = np.isin(awkward.to_numpy(hit_features["collectionID"]), list(muon_collection_ids))
    else:
        is_muon_hit = np.zeros(len(hit_features["energy"]), dtype=bool)

    n_cl = len(ret["energy"])
    for cl in range(n_cl):
        msk_cl = cluster_idx == cl
        hits = hit_idx[msk_cl]

        num_hits.append(len(hits))

        subdets = hit_features["subdetector"][hits]

        hits_energy = hit_features["energy"][hits]

        hits_posx = hit_features["position.x"][hits]
        hits_posy = hit_features["position.y"][hits]
        hits_posz = hit_features["position.z"][hits]

        energy_ecal = np.sum(hits_energy[subdets == 0])
        energy_hcal = np.sum(hits_energy[subdets == 1])
        energy_other = np.sum(hits_energy[subdets == 2])

        cl_energy_ecal.append(energy_ecal)
        cl_energy_hcal.append(energy_hcal)
        cl_energy_other.append(energy_other)

        is_muon = is_muon_hit[hits]
        cl_num_muon_hits.append(int(np.sum(is_muon)))
        cl_energy_muon.append(np.sum(hits_energy[is_muon]))

        # weighted standard deviation of cluster hits
        sigma_x = weighted_avg_and_std(hits_posx, hits_energy)[1]
        sigma_y = weighted_avg_and_std(hits_posy, hits_energy)[1]
        sigma_z = weighted_avg_and_std(hits_posz, hits_energy)[1]
        cl_sigma_x.append(sigma_x)
        cl_sigma_y.append(sigma_y)
        cl_sigma_z.append(sigma_z)

    ret["energy_ecal"] = np.array(cl_energy_ecal)
    ret["energy_hcal"] = np.array(cl_energy_hcal)
    ret["energy_other"] = np.array(cl_energy_other)
    ret["num_hits"] = np.array(num_hits)
    ret["sigma_x"] = np.array(cl_sigma_x)
    ret["sigma_y"] = np.array(cl_sigma_y)
    ret["sigma_z"] = np.array(cl_sigma_z)
    ret["num_muon_hits"] = np.array(cl_num_muon_hits)
    ret["energy_muon"] = np.array(cl_energy_muon)

    # iTheta/phi are the inertia axis of the hits (DDMarlinPandora ClusterShapes), a shower
    # direction rather than where the cluster sits; iTheta stays a feature either way
    if angles_from_position:
        x, y, z = (awkward.to_numpy(ret[f"position.{axis}"]) for axis in "xyz")
        theta = np.arctan2(np.hypot(x, y), z)
        phi = np.arctan2(y, x)
    else:
        theta = awkward.to_numpy(ret["iTheta"])
        phi = awkward.to_numpy(ret["phi"])

    tt = np.tan(theta / 2.0)
    eta = -np.log(tt, where=tt > 0)
    eta[tt <= 0] = 0.0
    ret["eta"] = eta

    costheta = np.cos(theta)
    ez = ret["energy"] * costheta
    ret["et"] = np.sqrt(ret["energy"] ** 2 - ez**2)

    # cluster is always type 2
    ret["elemtype"] = 2 * np.ones(n_cl, dtype=np.float32)

    ret["sin_phi"] = np.sin(phi)
    ret["cos_phi"] = np.cos(phi)

    return awkward.Record(ret)


def track_to_features(
    prop_data: Any,
    iev: int,
    b_field: float,
    track_coll: str = track_coll,
    track_has_dqdx: bool = True,
    *,
    ecal_entry: bool = False,
    selection: Optional[np.ndarray] = None,
    dedx: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> awkward.Record:
    """Features of the tracks in track_coll, or of the ones at the indices in selection. dedx is
    (dEdx, dEdxError) of every track in track_coll, see track_dedx_from_hits; without it they come from
    the track_coll_dQdx collection, or are 0 if there is none."""
    track_arr = prop_data[track_coll][iev]
    # the following are needed since they are no longer defined under SiTracks_Refitted
    track_arr_trackStates = prop_data[f"_{track_coll}_trackStates"][iev]

    feats_from_track = ["type", "chi2", "ndf"]
    ret = {feat: track_arr[f"{track_coll}.{feat}"] for feat in feats_from_track}

    if dedx is not None:
        ret["dEdx"], ret["dEdxError"] = (np.asarray(x, dtype=np.float32) for x in dedx)
    elif track_has_dqdx:
        track_arr_dQdx = prop_data[f"{track_coll}_dQdx"][iev]
        ret["dEdx"] = track_arr_dQdx[f"{track_coll}_dQdx.dQdx.value"]
        ret["dEdxError"] = track_arr_dQdx[f"{track_coll}_dQdx.dQdx.error"]
    else:
        # Upstream ILD explicitly drops RecDqdx collections from its EDM4hep
        # output. Zero marks missing measurements, without a truth estimator.
        # The MAIA v3.2 reconstruction has no dQdx either.
        ret["dEdx"] = np.zeros(len(ret["type"]), dtype=np.float32)
        ret["dEdxError"] = np.zeros(len(ret["type"]), dtype=np.float32)

    # build the radiusOfInnermostHit variable
    num_tracks = len(ret["dEdx"])
    innermost_radius = []
    ip_indices = []
    # (eta, phi) of the state AtCalorimeter seen from the origin; 0 for tracks without one, as on CMS
    eta_ecal = np.zeros(num_tracks)
    phi_ecal = np.zeros(num_tracks)
    for itrack in range(num_tracks):
        # select the track states corresponding to itrack
        # pick the state AtFirstHit
        # https://github.com/key4hep/EDM4hep/blob/fe5a54046a91a7e648d0b588960db7841aebc670/edm4hep.yaml#L220
        ibegin = track_arr[f"{track_coll}.trackStates_begin"][itrack]
        iend = track_arr[f"{track_coll}.trackStates_end"][itrack]

        refX = track_arr_trackStates[f"_{track_coll}_trackStates.referencePoint.x"][ibegin:iend]
        refY = track_arr_trackStates[f"_{track_coll}_trackStates.referencePoint.y"][ibegin:iend]
        location = track_arr_trackStates[f"_{track_coll}_trackStates.location"][ibegin:iend]

        if track_coll == "MarlinTrkTracks":
            ip = np.flatnonzero(location == 1)
            first_hit = np.flatnonzero(location == 2)
            if len(ip) != 1 or len(first_hit) != 1:
                raise ValueError(f"ILD track {itrack} needs exactly one IP and AtFirstHit state")
            if not np.isfinite(ret["chi2"][itrack]) or ret["chi2"][itrack] < 0 or ret["ndf"][itrack] <= 0:
                raise ValueError(f"ILD track {itrack} has invalid fit quality")
            ip_indices.append(int(ibegin + ip[0]))
            istate = first_hit[0]
        else:
            istate = np.argmax(location == 2)  # 2 refers to AtFirstHit

        innermost_radius.append(math.sqrt(refX[istate] ** 2 + refY[istate] ** 2))

        icalo = np.flatnonzero(awkward.to_numpy(location) == 4) if ecal_entry else []  # 4 refers to AtCalorimeter
        if len(icalo) > 0:
            istate_calo = ibegin + icalo[0]

            def state(name):
                return track_arr_trackStates[f"_{track_coll}_trackStates.{name}"][istate_calo]

            # the helix point closest to the reference point, see the EDM4hep TrackState definition
            phi, d0 = state("phi"), state("D0")
            x = state("referencePoint.x") - d0 * math.sin(phi)
            y = state("referencePoint.y") + d0 * math.cos(phi)
            z = state("referencePoint.z") + state("Z0")
            eta_ecal[itrack] = math.asinh(z / max(math.hypot(x, y), 1e-6))
            phi_ecal[itrack] = math.atan2(y, x)

    ret["radiusOfInnermostHit"] = np.array(innermost_radius)
    if ecal_entry:
        ret["eta_ecal"] = eta_ecal
        ret["phi_ecal"] = phi_ecal

    n_tr = len(ret["type"])

    # get the index of the first track state
    trackstate_idx = prop_data[track_coll][f"{track_coll}.trackStates_begin"][iev]
    if track_coll == "MarlinTrkTracks":
        trackstate_idx = np.asarray(ip_indices, dtype=np.int64)
    # get the properties of the track at the first track state (at the origin)
    for k in ["tanLambda", "D0", "phi", "omega", "Z0", "time"]:
        ret[k] = awkward.to_numpy(prop_data[f"_{track_coll}_trackStates"][f"_{track_coll}_trackStates.{k}"][iev][trackstate_idx])

    if track_coll == "MarlinTrkTracks":
        if any(not np.all(np.isfinite(ret[k])) for k in ("tanLambda", "D0", "phi", "omega", "Z0", "time")) or np.any(ret["omega"] == 0):
            raise ValueError("ILD track has nonfinite or zero-curvature IP parameters")

    ret["pt"] = awkward.to_numpy(track_pt(ret["omega"], b_field))
    ret["px"] = awkward.to_numpy(np.cos(ret["phi"])) * ret["pt"]
    ret["py"] = awkward.to_numpy(np.sin(ret["phi"])) * ret["pt"]
    ret["pz"] = awkward.to_numpy(ret["tanLambda"]) * ret["pt"]
    ret["p"] = np.sqrt(ret["px"] ** 2 + ret["py"] ** 2 + ret["pz"] ** 2)
    cos_theta = np.divide(ret["pz"], ret["p"], where=ret["p"] > 0)
    theta = np.arccos(cos_theta)
    tt = np.tan(theta / 2.0)
    eta = awkward.to_numpy(-np.log(tt, where=tt > 0))
    eta[tt <= 0] = 0.0
    ret["eta"] = eta

    ret["sin_phi"] = np.sin(ret["phi"])
    ret["cos_phi"] = np.cos(ret["phi"])

    # track is always type 1
    ret["elemtype"] = 1 * np.ones(n_tr, dtype=np.float32)

    if selection is not None:
        ret = {k: awkward.to_numpy(v)[selection] for k, v in ret.items()}
    return awkward.Record(ret)


# Fraction of a track's hits, lowest dE/dx first, averaged into its dE/dx: drops the Landau tail.
DEDX_TRUNCATION = 0.7
# Hits crossed at a smaller cosine to the sensor normal than this are left out: the path length, and the
# straight-line approximation behind it, are unreliable for a track running along the sensor.
DEDX_MIN_COS_INCIDENCE = 0.1


def track_dedx_from_hits(
    prop_data: Any,
    hit_data: Dict[str, awkward.Array],
    iev: int,
    track_coll: str,
    collectionIDs: Dict[str, int],
    sensors: Dict[str, Tuple[float, str]],
) -> Tuple[np.ndarray, np.ndarray]:
    """dE/dx in MeV/cm of every track in track_coll from its tracker hits, and its error.

    Each hit's energy deposit is divided by its path length through the sensor, thickness / cos(alpha), where
    alpha is the angle between the track and the sensor normal: radial in the barrel, along z in the endcaps.
    The track direction is that of the helix from the first (IP) track state: its polar angle, and in the
    barrel the angle asin(r * omega / 2) at which a helix from the IP crosses radius r. dEdx is the mean of
    the lowest DEDX_TRUNCATION of the hits and dEdxError its standard error. A track with no hit in the
    sensors gets 0 for both, as a track without a measurement.

    sensors maps the tracker hit collections to (sensor thickness in mm, "barrel" or "endcap").
    """
    track_arr = prop_data[track_coll][iev]
    begin = np.asarray(track_arr[f"{track_coll}.trackerHits_begin"], dtype=np.int64)
    end = np.asarray(track_arr[f"{track_coll}.trackerHits_end"], dtype=np.int64)
    refs = f"_{track_coll}_trackerHits/_{track_coll}_trackerHits"
    hit_index = np.asarray(prop_data[f"{refs}.index"][iev], dtype=np.int64)
    hit_colid = np.asarray(prop_data[f"{refs}.collectionID"][iev], dtype=np.int64)

    states = prop_data[f"_{track_coll}_trackStates"][iev]
    first_state = np.asarray(track_arr[f"{track_coll}.trackStates_begin"], dtype=np.int64)
    tan_lambda = np.asarray(states[f"_{track_coll}_trackStates.tanLambda"], dtype=np.float64)[first_state]
    omega = np.abs(np.asarray(states[f"_{track_coll}_trackStates.omega"], dtype=np.float64)[first_state])
    sin_theta = 1.0 / np.sqrt(1.0 + tan_lambda**2)
    cos_theta = np.abs(tan_lambda) * sin_theta

    # collection ID -> (eDep in GeV, transverse radius in mm, thickness in cm, is barrel) of its hits
    sensor_hits = {}
    for coll, (thickness, orientation) in sensors.items():
        hits = hit_data[coll]
        edep = np.asarray(hits[f"{coll}.eDep"][iev], dtype=np.float64)
        radius = np.hypot(
            np.asarray(hits[f"{coll}.position.x"][iev], dtype=np.float64), np.asarray(hits[f"{coll}.position.y"][iev], dtype=np.float64)
        )
        sensor_hits[collectionIDs[coll]] = (edep, radius, 0.1 * thickness, orientation == "barrel")

    dedx = np.zeros(len(begin), dtype=np.float32)
    dedx_error = np.zeros(len(begin), dtype=np.float32)
    for itrack in range(len(begin)):
        values = []
        for iref in range(begin[itrack], end[itrack]):
            sensor = sensor_hits.get(int(hit_colid[iref]))
            if sensor is None:
                continue
            edep, radius, thickness_cm, barrel = sensor
            ihit = hit_index[iref]
            if barrel:
                crossing = 0.5 * radius[ihit] * omega[itrack]
                cos_alpha = sin_theta[itrack] * np.sqrt(max(1.0 - crossing**2, 0.0))
            else:
                cos_alpha = cos_theta[itrack]
            if cos_alpha >= DEDX_MIN_COS_INCIDENCE:
                values.append(1e3 * edep[ihit] * cos_alpha / thickness_cm)
        if values:
            kept = np.sort(values)[: max(1, int(round(DEDX_TRUNCATION * len(values))))]
            dedx[itrack] = kept.mean()
            dedx_error[itrack] = kept.std(ddof=1) / np.sqrt(len(kept)) if len(kept) > 1 else 0.0
    return dedx, dedx_error


# loop over status 1 particles and collect the links of all their descendants
# since we want to process status 1 particles even if they don't leave hits directly, but only through their daughters
def first_parents(daughters_begin: np.ndarray, daughters_end: np.ndarray, daughters_index: np.ndarray, n_gp: int) -> np.ndarray:
    """Each particle's first parent in the daughters relation (-1 if none): the parent that a walk
    over the particles in order meets first, as parent_of.setdefault(daughter, parent) would keep."""
    # podio stores begin/end as uint32, which numpy promotes to float when mixed with signed indices
    daughters_begin = np.asarray(daughters_begin, dtype=np.int64)
    lengths = np.asarray(daughters_end, dtype=np.int64) - daughters_begin
    owner = np.repeat(np.arange(n_gp), lengths)
    flat = np.repeat(daughters_begin, lengths) + np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    daughters, first = np.unique(daughters_index[flat], return_index=True)
    parent = np.full(n_gp, -1, dtype=np.int64)
    inside = daughters < n_gp
    parent[daughters[inside]] = owner[first[inside]]
    return parent


def add_daughters_to_status1(
    gen_features: GenFeatures,
    genparticle_to_hit: SparseMatrixCOO,
    genparticle_to_trk: SparseMatrixCOO,
) -> Tuple[SparseMatrixCOO, SparseMatrixCOO]:
    mask_status1 = gen_features["generatorStatus"] == 1
    # numpy, not awkward: the walk below slices these once per descendant, which with every shower
    # particle in the record (MAIA v3.2) is millions of times per event
    dau_beg = np.asarray(awkward.to_numpy(gen_features["daughters_begin"]))
    dau_end = np.asarray(awkward.to_numpy(gen_features["daughters_end"]))
    dau_ind = None if gen_features["index"] is None else np.asarray(awkward.to_numpy(gen_features["index"]))
    pdg_abs = np.abs(np.asarray(awkward.to_numpy(gen_features["PDG"])))

    # Pre-index for faster lookup
    hit_map = {}
    for gp, hit, w in zip(genparticle_to_hit[0], genparticle_to_hit[1], genparticle_to_hit[2]):
        if gp not in hit_map:
            hit_map[gp] = []
        hit_map[gp].append((hit, w))

    trk_map = {}
    for gp, trk, w in zip(genparticle_to_trk[0], genparticle_to_trk[1], genparticle_to_trk[2]):
        if gp not in trk_map:
            trk_map[gp] = []
        trk_map[gp].append((trk, w))

    genparticle_to_hit_additional_gp = []
    genparticle_to_hit_additional_hit = []
    genparticle_to_hit_additional_w = []
    genparticle_to_trk_additional_gp = []
    genparticle_to_trk_additional_trk = []
    genparticle_to_trk_additional_w = []

    for idx_st1 in np.where(mask_status1)[0]:
        pdg = pdg_abs[idx_st1]
        # in case the particle was a neutrino, don't go further
        if pdg not in [12, 14, 16]:
            stack = []
            db = dau_beg[idx_st1]
            de = dau_end[idx_st1]
            if dau_ind is not None:
                stack.extend(dau_ind[db:de])

            visited = set()
            while stack:
                dau_idx = stack.pop()
                if dau_idx in visited:
                    continue
                visited.add(dau_idx)

                # Add hits of this descendant to the status 1 particle
                if dau_idx in hit_map:
                    for hit, w in hit_map[dau_idx]:
                        genparticle_to_hit_additional_gp.append(idx_st1)
                        genparticle_to_hit_additional_hit.append(hit)
                        genparticle_to_hit_additional_w.append(w)

                # Add tracks of this descendant to the status 1 particle
                if dau_idx in trk_map:
                    for trk, w in trk_map[dau_idx]:
                        genparticle_to_trk_additional_gp.append(idx_st1)
                        genparticle_to_trk_additional_trk.append(trk)
                        genparticle_to_trk_additional_w.append(w)

                # Add grand-daughters to the stack
                db_dau = dau_beg[dau_idx]
                de_dau = dau_end[dau_idx]
                if dau_ind is not None:
                    stack.extend(dau_ind[db_dau:de_dau])

    if len(genparticle_to_hit_additional_gp) > 0:
        genparticle_to_hit = (
            np.concatenate([genparticle_to_hit[0], genparticle_to_hit_additional_gp]),
            np.concatenate([genparticle_to_hit[1], genparticle_to_hit_additional_hit]),
            np.concatenate([genparticle_to_hit[2], genparticle_to_hit_additional_w]),
        )

    if len(genparticle_to_trk_additional_gp) > 0:
        genparticle_to_trk = (
            np.concatenate([genparticle_to_trk[0], genparticle_to_trk_additional_gp]),
            np.concatenate([genparticle_to_trk[1], genparticle_to_trk_additional_trk]),
            np.concatenate([genparticle_to_trk[2], genparticle_to_trk_additional_w]),
        )

    return genparticle_to_hit, genparticle_to_trk


def idea_cluster_energy_by_genparticle(cluster_weights: np.ndarray, cluster_energy: np.ndarray) -> np.ndarray:
    """Convert IDEA cluster truth fractions to attributed energy per MCParticle.

    ``ClusterMCParticleLinks.weight`` is already the fraction of the cluster
    energy attributed to the linked particle.  Descendant-link propagation can
    intentionally make a column sum exceed one because both the original link
    and its status-1 ancestor copy are present.  Renormalizing such a column
    would therefore dilute the status-1 particle's valid energy contribution.
    """
    return cluster_weights @ cluster_energy


def find_surrogate_ancestors_from_record(prop_data: awkward.Record, mc_coll: str, max_depth: int = 8) -> awkward.Array:
    """Same idea as find_surrogate_ancestors, but decided from the MCParticle record alone.

    The truth jets are built before the per-event loop, so the hit adjacency is not available
    there. "Was propagated" (an endpoint bit set) stands in for "deposited hits": a parent the
    simulation tracked to an endpoint is the object the detector had a chance to measure, whereas
    its status-1 daughters, created outside the world volume, were never tracked at all.

    Returns a jagged boolean mask over MCParticles, one list per event.
    """
    PROPAGATED = 0x0F000000
    gs_all = prop_data[f"{mc_coll}.generatorStatus"]
    ss_all = prop_data[f"{mc_coll}.simulatorStatus"]
    pdg_all = prop_data[f"{mc_coll}.PDG"]
    db_all = prop_data[f"{mc_coll}.daughters_begin"]
    de_all = prop_data[f"{mc_coll}.daughters_end"]
    di_all = prop_data[f"_{mc_coll}_daughters/_{mc_coll}_daughters.index"]

    out = []
    for iev in range(len(gs_all)):
        gs = np.asarray(awkward.to_numpy(gs_all[iev]))
        ss = np.asarray(awkward.to_numpy(ss_all[iev])).astype(np.int64) & 0xFFFFFFFF
        pdg = np.abs(np.asarray(awkward.to_numpy(pdg_all[iev])))
        db = np.asarray(awkward.to_numpy(db_all[iev]))
        de = np.asarray(awkward.to_numpy(de_all[iev]))
        di = np.asarray(awkward.to_numpy(di_all[iev]))
        n_gp = len(gs)
        surrogate = np.zeros(n_gp, dtype=bool)

        st1 = (gs == 1) & (pdg != 12) & (pdg != 14) & (pdg != 16)
        propagated = (ss & PROPAGATED) != 0

        parent = first_parents(db, de, di, n_gp)

        candidates = set()
        for idx in np.where(st1 & ~propagated)[0]:
            cur, depth, seen = int(idx), 0, set()
            while depth < max_depth:
                nxt = int(parent[cur])
                if nxt < 0 or nxt in seen:
                    break
                cur, depth = nxt, depth + 1
                seen.add(cur)
                if propagated[cur] and not st1[cur]:
                    candidates.add(cur)
                    break

        def status1_descendants_propagated(root: int) -> bool:
            stack, seen = [root], {root}
            while stack:
                cur = stack.pop()
                for d in di[db[cur] : de[cur]]:
                    d = int(d)
                    if d in seen:
                        continue
                    seen.add(d)
                    if st1[d] and propagated[d]:
                        return True
                    stack.append(d)
            return False

        candidates = {c for c in candidates if not status1_descendants_propagated(c)}
        for c in list(candidates):
            cur, depth = c, 0
            while depth < max_depth:
                nxt = int(parent[cur])
                if nxt < 0:
                    break
                cur, depth = nxt, depth + 1
                candidates.discard(cur)

        for c in candidates:
            surrogate[c] = True
        out.append(surrogate)

    return awkward.Array(out)


def find_surrogate_ancestors(gen_features: GenFeatures, genparticle_to_hit: SparseMatrixCOO, max_depth: int = 8) -> np.ndarray:
    """Mark long-lived parents that should enter the target in place of their status-1 daughters.

    At a 10 TeV muon collider, neutral hadrons such as K0S and Lambda are boosted enough to be
    tracked through the entire detector by the simulation and then decay far outside it.
    The parent deposits the energy but is not status 1; its status-1 daughters are never propagated,
    carry no hits, and so fail the visibility mask and drop out of the target, while remaining in
    the truth jets, which biases the response low.

    A parent is only used if *none* of its status-1 descendants deposited anything, otherwise
    taking both the parent and the depositing daughter would double count. Nested candidates are
    reduced to the deepest one for the same reason.
    """
    mask_status1 = np.asarray(awkward.to_numpy(gen_features["generatorStatus"])) == 1
    surrogate = np.zeros(len(mask_status1), dtype=bool)
    if gen_features["index"] is None:
        return surrogate
    dau_beg = np.asarray(awkward.to_numpy(gen_features["daughters_begin"]))
    dau_end = np.asarray(awkward.to_numpy(gen_features["daughters_end"]))
    dau_ind = np.asarray(awkward.to_numpy(gen_features["index"]))

    n_gp = len(dau_beg)
    parent = first_parents(dau_beg, dau_end, dau_ind, n_gp)

    has_hits = set(int(gp) for gp in genparticle_to_hit[0])

    # for each status-1 particle with no hits, the nearest non-status-1 ancestor that has some
    candidates = set()
    for idx_st1 in np.where(mask_status1)[0]:
        idx_st1 = int(idx_st1)
        if idx_st1 in has_hits:
            continue
        cur, depth, seen = idx_st1, 0, set()
        while depth < max_depth:
            nxt = int(parent[cur])
            if nxt < 0 or nxt in seen:
                break
            cur, depth = nxt, depth + 1
            seen.add(cur)
            # a status-1 ancestor is a target particle in its own right, leave it alone
            if cur in has_hits and not mask_status1[cur]:
                candidates.add(cur)
                break

    # drop a candidate if any status-1 descendant of it did deposit: that daughter is already in
    # the target on its own, and adding the parent as well would count the energy twice
    def status1_descendants_deposited(root: int) -> bool:
        stack, seen = [root], {root}
        while stack:
            cur = stack.pop()
            for d in dau_ind[dau_beg[cur] : dau_end[cur]]:
                d = int(d)
                if d in seen:
                    continue
                seen.add(d)
                if mask_status1[d] and d in has_hits:
                    return True
                stack.append(d)
        return False

    candidates = {c for c in candidates if not status1_descendants_deposited(c)}

    # if two candidates are nested, keep only the deeper one
    for c in list(candidates):
        cur, depth = c, 0
        while depth < max_depth:
            nxt = int(parent[cur])
            if nxt < 0:
                break
            cur, depth = nxt, depth + 1
            candidates.discard(cur)

    for c in candidates:
        surrogate[c] = True
    return surrogate


def track_selection(prop_data: Any, iev: int, track_collection: str, track_subset: str = "") -> Tuple[np.ndarray, np.ndarray]:
    """Indices into track_collection of the tracks to use (the subset's, or all), and the position of
    each track_collection track among them (-1 if unused)."""
    n_tracks = len(prop_data[track_collection][iev][f"{track_collection}.type"])
    if track_subset:
        selection = awkward.to_numpy(prop_data[f"{track_subset}_objIdx"][iev][f"{track_subset}_objIdx.index"]).astype(np.int64)
    else:
        selection = np.arange(n_tracks)
    position = np.full(n_tracks, -1, dtype=np.int64)
    position[selection] = np.arange(len(selection))
    return selection, position


def get_genparticles_and_adjacencies(
    prop_data: awkward.Record,
    hit_data: Dict[str, awkward.Array],
    calohit_links: awkward.Record,
    sitrack_links: awkward.Record,
    tracker_links: awkward.Record,
    iev: int,
    collectionIDs: Dict[str, int],
    collectionIDs_reverse: Dict[int, str],
    mcp_id: int,
    b_field: float,
    cellid_encodings: Optional[Dict[str, str]] = None,
    require_cellid_encoding: bool = True,
    muon_collection_ids: Tuple[int, ...] = (),
    track_collection: str = track_coll,
    tracker_relations=None,
    track_has_dqdx: bool = True,
    direct_track_truth: bool = False,
    *,
    track_ecal_entry: bool = False,
    cluster_angles_from_position: bool = False,
    mc_collection: Optional[str] = None,
    track_subset: str = "",
    track_dedx_sensors: Optional[Dict[str, Tuple[float, str]]] = None,
) -> EventData:
    gen_features = gen_to_features(prop_data, iev, mc_collection)
    sim_info: Dict[str, Any] = {}
    hit_features, genparticle_to_hit, hit_idx_local_to_global = get_hit_matrix_and_genadj(
        hit_data,
        calohit_links,
        tracker_links,
        iev,
        collectionIDs,
        mcp_id,
        cellid_encodings,
        require_cellid_encoding,
        tracker_relations,
        sim_info,
    )
    hit_to_cluster = hit_cluster_adj(prop_data, hit_idx_local_to_global, iev, collectionIDs_reverse)
    cluster_features = cluster_to_features(prop_data, hit_features, hit_to_cluster, iev, muon_collection_ids, cluster_angles_from_position)
    # with a subset, the track inputs are its tracks, and the truth links are renumbered to them
    selection, position = track_selection(prop_data, iev, track_collection, track_subset) if track_subset else (None, None)
    dedx = track_dedx_from_hits(prop_data, hit_data, iev, track_collection, collectionIDs, track_dedx_sensors) if track_dedx_sensors else None
    track_features = track_to_features(
        prop_data, iev, b_field, track_collection, track_has_dqdx, ecal_entry=track_ecal_entry, selection=selection, dedx=dedx
    )
    genparticle_to_trk = genparticle_track_adj(sitrack_links, iev, position)
    if direct_track_truth:
        genparticle_to_trk = ild_track_truth(prop_data, tracker_links, iev, collectionIDs, tracker_relations, gen_features)

    # The full dataset view needs the producing particle of every element, so keep the
    # direct links before descendants are folded into their status-1 ancestor.
    direct_genparticle_to_hit = tuple(np.asarray(x).copy() for x in genparticle_to_hit)
    direct_genparticle_to_trk = tuple(np.asarray(x).copy() for x in genparticle_to_trk)

    # collect hits of st=1 direct daughters to the st=1 particles
    propagated_hit, propagated_track = add_daughters_to_status1(gen_features, genparticle_to_hit, genparticle_to_trk)
    genparticle_to_hit = propagated_hit
    if not direct_track_truth:
        genparticle_to_trk = propagated_track

    # long-lived parents that decayed outside the detector and stand in for st=1 daughters the
    # simulation never propagated (see find_surrogate_ancestors)
    if use_surrogate_ancestors:
        mask_surrogate = find_surrogate_ancestors(gen_features, genparticle_to_hit)
    else:
        mask_surrogate = np.zeros(awkward.count(gen_features["PDG"]), dtype=bool)

    n_gp = awkward.count(gen_features["PDG"])
    n_track = awkward.count(track_features["type"])
    n_hit = awkward.count(hit_features["type"])
    n_cluster = awkward.count(cluster_features["type"])
    n_hit_tracker = np.sum(hit_features["subdetector"] == 3)
    n_hit_calo = np.sum(hit_features["subdetector"] != 3)
    print(
        f"debug_counts: iev={iev} n_gp={n_gp} n_track={n_track} n_hit={n_hit} "
        f"n_hit_tracker={n_hit_tracker} n_hit_calo={n_hit_calo} n_cluster={n_cluster} "
        f"n_gp_to_hit={len(genparticle_to_hit[1])}"
    )

    mask_status1 = gen_features["generatorStatus"] == 1
    print(f"debug_status1: iev={iev} n_st1={np.sum(mask_status1)}")
    for idx in np.where(mask_status1)[0]:
        print(f"  st1_particle: pdg={gen_features['PDG'][idx]} pt={gen_features['pt'][idx]:.4f} energy={gen_features['energy'][idx]:.4f}")

    if len(genparticle_to_trk[0]) > 0:
        gp_to_track = (
            coo_matrix(
                (genparticle_to_trk[2], (genparticle_to_trk[0], genparticle_to_trk[1])),
                shape=(n_gp, n_track),
            )
            .max(axis=1)
            .todense()
        )
    else:
        gp_to_track = np.zeros((n_gp, 1))

    gp_to_hit = coo_matrix(
        (genparticle_to_hit[2], (genparticle_to_hit[0], genparticle_to_hit[1])),
        shape=(n_gp, n_hit),
    )
    # check that gp_to_hit contains both tracker hits (subdetector 3) and calorimeter hits (subdetector 0, 1, or 2)
    # if they are present in the event. This confirms that it indeed contains all hits.
    # Some low-multiplicity events may not have any tracker or calorimeter hits.
    if len(genparticle_to_hit[1]) > 0:
        if np.any(hit_features["subdetector"] == 3):
            if not np.any(hit_features["subdetector"][genparticle_to_hit[1]] == 3):
                print(
                    f"WARNING: No tracker hits linked to genparticles in event {iev}. All hit subdetectors: {hit_features['subdetector']}, linked hit subdetectors: {hit_features['subdetector'][genparticle_to_hit[1]]}"
                )
            # assert np.any(hit_features["subdetector"][genparticle_to_hit[1]] == 3)
        if np.any(hit_features["subdetector"] != 3):
            if not np.any(hit_features["subdetector"][genparticle_to_hit[1]] != 3):
                print(
                    f"WARNING: No calo hits linked to genparticles in event {iev}. All hit subdetectors: {hit_features['subdetector']}, linked hit subdetectors: {hit_features['subdetector'][genparticle_to_hit[1]]}"
                )
            # assert np.any(hit_features["subdetector"][genparticle_to_hit[1]] != 3)

    calohit_to_cluster = coo_matrix(
        (hit_to_cluster[2], (hit_to_cluster[0], hit_to_cluster[1])),
        shape=(n_hit, n_cluster),
    )
    gp_to_cluster = (gp_to_hit * calohit_to_cluster).sum(axis=1)

    # 20% of the hits of a track must come from the genparticle
    gp_in_tracker = np.array(gp_to_track >= 0.2)[:, 0]

    # at least 5% of the energy of the genparticle should be matched to a calorimeter cluster.
    # gp_to_cluster is in GeV, since the gp_to_hit weights are calibrated hit energies
    # (see get_hit_matrix_and_genadj), so this really is an energy fraction.
    gp_in_calo = (np.array(gp_to_cluster)[:, 0] / gen_features["energy"]) > 0.05

    # Hit-based visibility mask (#463). The gp_to_hit weights are calibrated hit energies in GeV,
    # so gp_energy_in_hits is what the genparticle actually deposited and the first term below is
    # a true energy fraction.
    #
    # The fractional term alone is a shower-containment criterion and so misses MIPs: a muon
    # deposits a roughly constant few GeV whatever its momentum, so its fraction falls with energy
    # The absolute term recovers these. The track term does not help the muons (none have a track linked above
    # the 20% threshold), but it does recover charged hadrons whose calorimeter deposit falls
    # below the absolute threshold (e.g. low-momentum pions and kaons decaying in the tracker):
    # their momentum is measured by the tracker even though their shower is sub-threshold.
    #
    # The absolute term exists to catch MIPs, which are charged by definition, so restrict it to
    # charged particles. A neutral that deposits more than the threshold but less than the
    # fractional cut is one that leaked: nothing measured its momentum and it has no track to
    # supply it, so asking the model to predict its energy is asking for something unlearnable.
    gp_charged = np.abs(np.asarray(awkward.to_numpy(gen_features["charge"]), dtype=float)) > 0
    gp_energy_in_hits = np.array(gp_to_hit.sum(axis=1))[:, 0]
    mask_visible_hit = (
        ((gp_energy_in_hits / gen_features["energy"]) > visible_energy_fraction)
        | ((gp_energy_in_hits > visible_energy_deposit) & gp_charged)
        | gp_in_tracker
    )

    # temporary logging to debug visibility logic
    mask_status1 = gen_features["generatorStatus"] == 1
    print(f"debug_visibility: iev={iev} n_gp={n_gp} n_st1={np.sum(mask_status1)}")
    print(f"debug_visibility:  gp_in_tracker (st1): {np.sum(mask_status1 & gp_in_tracker)}")
    print(f"debug_visibility:  gp_in_calo (st1): {np.sum(mask_status1 & gp_in_calo)}")
    print(f"debug_visibility:  mask_visible_hit (st1): {np.sum(mask_status1 & mask_visible_hit)}")

    gen_features["gp_to_track"] = np.asarray(gp_to_track)[:, 0]
    gen_features["gp_to_cluster"] = np.asarray(gp_to_cluster)[:, 0]

    mask_visible = awkward.to_numpy(mask_status1 & mask_visible_hit) | mask_surrogate

    idx_all_masked = np.where(mask_visible)[0]
    genpart_idx_all_to_filtered = {idx_all: idx_filtered for idx_filtered, idx_all in enumerate(idx_all_masked)}

    if np.array(mask_visible).sum() == 0:
        print("st1={} hit={}".format(np.sum(mask_status1), np.sum(mask_visible_hit)))
        for idx in np.where(mask_status1)[0]:
            print("st1 particles", gen_features["PDG"][idx], gen_features["pt"][idx])
        raise ValueError(f"Event {iev} does not have even one 'visible' particle.")

    # The daughter index is a flattened relation table, not a per-particle feature.
    # Its length can differ from the number of MC particles, so it cannot be sliced
    # with the visibility mask. It is only needed above to traverse the decay tree.
    gen_features_record = {feat: values[mask_visible] for feat, values in gen_features.items() if feat != "index"}  # type: ignore

    genparticle_to_hit = filter_adj(genparticle_to_hit, genpart_idx_all_to_filtered)
    genparticle_to_trk = filter_adj(genparticle_to_trk, genpart_idx_all_to_filtered)

    truth = full_truth_links(
        prop_data,
        iev,
        gen_features,
        idx_all_masked,
        direct_genparticle_to_hit,
        direct_genparticle_to_trk,
        hit_to_cluster,
        hit_features,
        sim_info,
        mc_collection=mc_collection,
    )

    return EventData(
        awkward.Record(gen_features_record),
        hit_features,
        cluster_features,
        track_features,
        genparticle_to_hit,
        genparticle_to_trk,
        hit_to_cluster,
        ([], []),
        truth,
    )


def full_truth_links(
    prop_data: awkward.Record,
    iev: int,
    gen_features: GenFeatures,
    target_indices: np.ndarray,
    mc_to_hit: SparseMatrixCOO,
    mc_to_track: SparseMatrixCOO,
    hit_to_cluster: SparseMatrixCOO,
    hit_features: awkward.Record,
    sim_info: Dict[str, Any],
    *,
    mc_collection: Optional[str] = None,
) -> TruthLinks:
    """Collect the unfiltered MC table and direct links used by the full dataset labels."""
    mc = mc_coll if mc_collection is None else mc_collection
    gen_arr = prop_data[mc][iev]
    fields = set(gen_arr.fields)

    def mc_field(name: str) -> np.ndarray:
        key = f"{mc}.{name}"
        if key not in fields:
            return np.zeros(len(gen_features["PDG"]), dtype=np.float64)
        return np.asarray(awkward.to_numpy(gen_arr[key]), dtype=np.float64)

    n_mc = len(gen_features["PDG"])
    momentum = np.stack([mc_field(f"momentum.{axis}") for axis in "xyz"], axis=-1)
    mass = mc_field("mass")
    mc_table = {
        "PDG": np.asarray(awkward.to_numpy(gen_features["PDG"]), dtype=np.float64),
        "charge": np.asarray(awkward.to_numpy(gen_features["charge"]), dtype=np.float64),
        "simulatorStatus": np.asarray(awkward.to_numpy(gen_features["simulatorStatus"]), dtype=np.int64),
        "px": momentum[:, 0],
        "py": momentum[:, 1],
        "pz": momentum[:, 2],
        "energy": np.sqrt(np.square(momentum).sum(axis=-1) + np.square(mass)),
        "vertex_x": mc_field("vertex.x"),
        "vertex_y": mc_field("vertex.y"),
        "vertex_z": mc_field("vertex.z"),
    }
    parent = parents_from_daughters(n_mc, gen_features["daughters_begin"], gen_features["daughters_end"], gen_features["index"])
    n_hit = len(hit_features["type"])
    positions = np.stack([np.asarray(awkward.to_numpy(hit_features[f"position.{axis}"]), dtype=np.float64) for axis in "xyz"], axis=-1)
    return TruthLinks(
        mc=mc_table,
        parent=parent,
        targets=np.asarray(target_indices, dtype=np.int64),
        mc_to_hit=mc_to_hit,
        mc_to_track=mc_to_track,
        hit_to_cluster=hit_to_cluster,
        tracker_momentum=sim_info.get("momentum", np.zeros((n_hit, 3), dtype=np.float32)),
        tracker_unsaved_secondary=sim_info.get("unsaved_secondary", np.zeros(n_hit, dtype=bool)),
        is_tracker_hit=np.asarray(awkward.to_numpy(hit_features["subdetector"])) == 3,
        hit_positions=positions,
    )


# for each PF element (track, cluster), get the index of the best-matched particle (gen or reco)
# if the PF element has no best-matched particle, returns -1


def get_recoptcl_to_obj(
    n_rps: int,
    reco_arr: awkward.Record,
    idx_rp_to_track: np.ndarray,
    idx_rp_to_cluster: np.ndarray,
) -> Tuple[Dict[int, int], Dict[int, int]]:
    track_to_rp = {}
    cluster_to_rp = {}

    # loop over the reco particles
    for irp in range(n_rps):
        assigned = False

        # find and loop over tracks associated to the reco particle
        trks_begin = reco_arr["tracks_begin"][irp]
        trks_end = reco_arr["tracks_end"][irp]
        for itrk in range(trks_begin, trks_end):
            # get the index of the track in the track collection
            itrk_real = idx_rp_to_track[itrk]
            assert itrk_real not in track_to_rp
            track_to_rp[itrk_real] = irp
            assigned = True

        # only look for clusters if tracks were not found
        if not assigned:
            # find and loop over clusters associated to the reco particle
            cls_begin = reco_arr["clusters_begin"][irp]
            cls_end = reco_arr["clusters_end"][irp]
            for icls in range(cls_begin, cls_end):
                # get the index of the cluster in the cluster collection
                icls_real = idx_rp_to_cluster[icls]
                assert icls_real not in cluster_to_rp
                cluster_to_rp[icls_real] = irp
    return track_to_rp, cluster_to_rp


def get_reco_properties(prop_data: Any, iev: int) -> awkward.Record:
    reco_arr = prop_data["PandoraPFOs"][iev]
    reco_arr = {k.replace("PandoraPFOs.", ""): reco_arr[k] for k in reco_arr.fields}

    reco_p4 = vector.awk(
        awkward.zip(
            {
                "mass": reco_arr["mass"],
                "x": reco_arr["momentum.x"],
                "y": reco_arr["momentum.y"],
                "z": reco_arr["momentum.z"],
            }
        )
    )
    reco_arr["pt"] = reco_p4.pt
    reco_arr["eta"] = reco_p4.eta
    reco_arr["phi"] = reco_p4.phi
    reco_arr["energy"] = reco_p4.energy

    msk = reco_arr["PDG"] != 0

    reco_arr = awkward.Record({k: reco_arr[k][msk] for k in reco_arr.keys()})
    return reco_arr


def get_p4(part: Any, prefix: str = "MCParticles") -> Any:
    p4_x = part[prefix + ".momentum.x"]
    p4_y = part[prefix + ".momentum.y"]
    p4_z = part[prefix + ".momentum.z"]
    p4_mass = part[prefix + ".mass"]

    p4 = vector.awk(
        awkward.zip(
            {
                "mass": p4_mass,
                "px": p4_x,
                "py": p4_y,
                "pz": p4_z,
            }
        )
    )

    return p4


def compute_jets(particles_p4: Any, min_pt: float = jet_ptcut, with_indices: bool = False) -> Any:
    cluster = fastjet.ClusterSequence(particles_p4, jetdef)
    jets = vector.awk(cluster.inclusive_jets(min_pt=min_pt))
    jets = vector.awk(awkward.zip({"energy": jets["t"], "px": jets["x"], "py": jets["y"], "pz": jets["z"]}))
    jets = awkward.Array({"pt": jets.pt, "eta": jets.eta, "phi": jets.phi, "energy": jets.energy})
    ret = jets
    if with_indices:
        indices = cluster.constituent_index(min_pt=min_pt)
        ret = jets, indices
    return ret


def perigee_at_origin(
    ref_x: np.ndarray, ref_y: np.ndarray, ref_z: np.ndarray, phi: np.ndarray, omega: np.ndarray, tan_lambda: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a track described at some point on its helix into the standard perigee parameters (D0, phi0, Z0).

    Inputs: a point on the helix (ref_x, ref_y, ref_z) [mm], the direction phi at that point, the signed
    curvature omega [1/mm] and tan_lambda = pz / pt.

    Outputs (EDM4hep/LCIO convention, reference point at the origin): the perigee lies at
    (-D0 sin phi0, D0 cos phi0, Z0), phi0 is the direction there, and the direction turns by -omega per unit
    transverse arc length. Z0 is taken on the helix turn nearest the given point.
    """
    ref_x, ref_y, ref_z, phi, omega, tan_lambda = (np.asarray(a, dtype=np.float64) for a in (ref_x, ref_y, ref_z, phi, omega, tan_lambda))
    curved = np.abs(omega) > 1e-12
    safe_omega = np.where(curved, omega, 1.0)
    # circle centre, and the point on the circle closest to the origin
    centre_x, centre_y = ref_x + np.sin(phi) / safe_omega, ref_y - np.cos(phi) / safe_omega
    centre_r = np.hypot(centre_x, centre_y)
    scale = 1 - (1 / np.abs(safe_omega)) / np.where(centre_r > 0, centre_r, 1.0)
    perigee_x, perigee_y = centre_x * scale, centre_y * scale
    phi0 = np.arctan2(safe_omega * (centre_x - perigee_x), -safe_omega * (centre_y - perigee_y))
    arc = ((phi0 - phi + np.pi) % (2 * np.pi) - np.pi) / safe_omega  # transverse arc from the perigee to the point
    # straight track (or a circle centred on the beam axis, where every point is a perigee): keep the direction
    along = ref_x * np.cos(phi) + ref_y * np.sin(phi)
    straight = ~curved | (centre_r == 0)
    phi0 = np.where(straight, phi, phi0)
    arc = np.where(~curved, along, np.where(centre_r == 0, 0.0, arc))
    perigee_x = np.where(straight, ref_x - np.where(curved, 0.0, along) * np.cos(phi), perigee_x)
    perigee_y = np.where(straight, ref_y - np.where(curved, 0.0, along) * np.sin(phi), perigee_y)
    d0 = -perigee_x * np.sin(phi0) + perigee_y * np.cos(phi0)
    return d0, phi0, ref_z - arc * tan_lambda


def idea_track_to_features(prop_data: Any, iev: int, b_field: float, coll: str = TRACK_COLLECTION, selection=None) -> awkward.Record:
    """Read fitted IP parameters, or origin-referenced legacy proxy parameters."""
    states_coll = f"_{coll}_trackStates"
    tracks = prop_data[coll][iev]
    states = prop_data[states_coll][iev]
    if selection is None:
        if coll == TRACK_COLLECTION:
            selection = fitted_track_selection(prop_data, iev, b_field)
        else:
            selection = (np.arange(len(tracks[f"{coll}.type"])), awkward.to_numpy(tracks[f"{coll}.trackStates_begin"]))
    track_idx, state_idx = selection
    n_tracks = len(track_idx)

    ret = {name: awkward.to_numpy(tracks[f"{coll}.{name}"])[track_idx] for name in ["type", "chi2", "ndf"]}
    for name in ["tanLambda", "D0", "phi", "omega", "Z0", "time"]:
        ret[name] = np.asarray(awkward.to_numpy(states[f"{states_coll}.{name}"])[state_idx], dtype=np.float64)

    refx = awkward.to_numpy(states[f"{states_coll}.referencePoint.x"])[state_idx]
    refy = awkward.to_numpy(states[f"{states_coll}.referencePoint.y"])[state_idx]
    ret["radiusOfInnermostHit"] = np.hypot(refx, refy)
    if coll != TRACK_COLLECTION:
        # Proxy AtIP phi is at production; fitted AtIP parameters already describe the perigee.
        state_end = awkward.to_numpy(tracks[f"{coll}.trackStates_end"])[track_idx]
        refx, refy, refz = (awkward.to_numpy(states[f"{states_coll}.referencePoint.{c}"]) for c in "xyz")
        inputs = (refx[state_idx], refy[state_idx], refz[state_idx], ret["phi"], ret["omega"], ret["tanLambda"])
        # tracks with a non-finite input (e.g. omega = inf for a zero-pt particle) keep their stored values
        finite = np.logical_and.reduce([np.isfinite(a) for a in inputs])
        d0, phi0, z0 = perigee_at_origin(*(a[finite] for a in inputs))
        for name, value in (("D0", d0), ("phi", phi0), ("Z0", z0)):
            ret[name] = ret[name].astype(np.float32)
            ret[name][finite] = value

        # AtFirstHit (location 2); a track without one keeps its AtIP reference point (production vertex)
        location = awkward.to_numpy(states[f"{states_coll}.location"])
        first_hit = state_idx.copy()
        for itrack, (begin, end) in enumerate(zip(state_idx, state_end)):
            at_first_hit = np.flatnonzero(location[begin:end] == 2)
            if len(at_first_hit):
                first_hit[itrack] = begin + at_first_hit[0]
        ret["radiusOfInnermostHit"] = np.hypot(refx[first_hit], refy[first_hit])
    # Neither collection provides a measured PID estimator in this chain.
    ret["dEdx"] = np.zeros(n_tracks, dtype=np.float32)
    ret["dEdxError"] = np.zeros(n_tracks, dtype=np.float32)

    ret["pt"] = track_pt(ret["omega"], b_field)
    ret["p"] = ret["pt"] * np.hypot(1.0, ret["tanLambda"])
    ret["eta"] = np.arcsinh(ret["tanLambda"])
    ret["sin_phi"] = np.sin(ret["phi"])
    ret["cos_phi"] = np.cos(ret["phi"])
    ret["elemtype"] = np.ones(n_tracks, dtype=np.float32)
    return awkward.Record(ret)


def _idea_dual_readout_cluster_energies(prop_data: Any, clusters: Any, iev: int) -> Tuple[np.ndarray, np.ndarray]:
    """Read IDEA Cherenkov/scintillation energies from cluster shape parameters.

    The local IDEA reconstruction writes shape parameters in the metadata order
    ``dR_over_E, energy_cherenkov, energy_scintillation``. Legacy files contain
    only ``dR_over_E`` and therefore return zero channel energies.
    """
    coll = "TopoClusterAll"
    begin = awkward.to_numpy(clusters[f"{coll}.shapeParameters_begin"]).astype(np.int64)
    end = awkward.to_numpy(clusters[f"{coll}.shapeParameters_end"]).astype(np.int64)
    counts = end - begin
    n_clusters = len(begin)
    if n_clusters == 0:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty
    if np.all(counts == 1):
        zeros = np.zeros(n_clusters, dtype=np.float32)
        return zeros, zeros
    if not np.all(counts == 3):
        raise ValueError(f"Unexpected IDEA cluster shape-parameter counts: {np.unique(counts).tolist()}")

    flat = awkward.to_numpy(prop_data[f"_{coll}_shapeParameters"][iev])
    cherenkov = np.asarray([flat[idx + 1] for idx in begin], dtype=np.float32)
    scintillation = np.asarray([flat[idx + 2] for idx in begin], dtype=np.float32)
    return cherenkov, scintillation


def idea_cluster_to_features(prop_data: Any, iev: int, cell_collection_id: int) -> awkward.Record:
    """Map IDEA dual-readout topological clusters to the common PF schema.

    IDEA's two signal components occupy the common schema's component slots:
    ``energy_ecal`` stores Cherenkov energy and ``energy_hcal`` stores
    scintillation energy. These names are detector-independent legacy names;
    for IDEA they denote readout channels rather than detector subsystems.
    """
    coll = "TopoClusterAll"
    clusters = prop_data[coll][iev]

    def get(name):
        return awkward.to_numpy(clusters[f"{coll}.{name}"])

    energy = get("energy")
    posx, posy, posz = get("position.x"), get("position.y"), get("position.z")
    phi = np.arctan2(posy, posx)
    rho = np.hypot(posx, posy)
    eta = np.arcsinh(np.divide(posz, rho, out=np.zeros_like(posz), where=rho > 0))
    theta = np.arctan2(rho, posz)
    num_hits = get("hits_end") - get("hits_begin")
    n_clusters = len(energy)
    cells = prop_data["TopoClusterAllCells"][iev]
    cell_energy = awkward.to_numpy(cells["TopoClusterAllCells.energy"])
    cell_positions = [awkward.to_numpy(cells[f"TopoClusterAllCells.position.{axis}"]) for axis in "xyz"]
    hit_indices = awkward.to_numpy(prop_data["_TopoClusterAll_hits/_TopoClusterAll_hits.index"][iev])
    hit_collection_ids = awkward.to_numpy(prop_data["_TopoClusterAll_hits/_TopoClusterAll_hits.collectionID"][iev])
    if len(hit_indices) != len(hit_collection_ids) or np.any(hit_collection_ids != cell_collection_id):
        raise ValueError("IDEA cluster hits do not all refer to TopoClusterAllCells")
    if np.any((hit_indices < 0) | (hit_indices >= len(cell_energy))):
        raise ValueError("IDEA cluster hit index is outside TopoClusterAllCells")
    begins, ends = get("hits_begin"), get("hits_end")
    if (
        np.any(ends < begins)
        or np.any(begins[1:] != ends[:-1])
        or (n_clusters and (begins[0] != 0 or ends[-1] != len(hit_indices)))
        or (not n_clusters and len(hit_indices))
    ):
        raise ValueError("IDEA cluster hit ranges do not cover the hit associations")
    widths = np.zeros((n_clusters, 3), dtype=np.float32)
    cluster_indices = np.repeat(np.arange(n_clusters), num_hits)
    weights = cell_energy[hit_indices].astype(np.float64)
    weight_sum = np.bincount(cluster_indices, weights=weights, minlength=n_clusters)
    positive = weight_sum > 0
    for axis, positions in enumerate(cell_positions):
        coordinates = positions[hit_indices].astype(np.float64)
        centroid = np.divide(
            np.bincount(cluster_indices, weights=weights * coordinates, minlength=n_clusters),
            weight_sum,
            out=np.zeros(n_clusters, dtype=np.float64),
            where=positive,
        )
        variance = np.bincount(cluster_indices, weights=weights * (coordinates - centroid[cluster_indices]) ** 2, minlength=n_clusters)
        widths[positive, axis] = np.sqrt(variance[positive] / weight_sum[positive])
    energy_cherenkov, energy_scintillation = _idea_dual_readout_cluster_energies(prop_data, clusters, iev)
    has_dual_readout = np.any(energy_cherenkov != 0) or np.any(energy_scintillation != 0)
    return awkward.Record(
        {
            "elemtype": 2 * np.ones(n_clusters, dtype=np.float32),
            "et": np.divide(
                energy * rho,
                np.hypot(rho, posz),
                out=np.zeros_like(energy),
                where=np.hypot(rho, posz) > 0,
            ),
            "eta": eta,
            "sin_phi": np.sin(phi),
            "cos_phi": np.cos(phi),
            "energy": energy,
            "position.x": posx,
            "position.y": posy,
            "position.z": posz,
            "iTheta": theta,
            "energy_ecal": energy_cherenkov,
            "energy_hcal": energy_scintillation,
            # Preserve backward compatibility for legacy IDEA files that have
            # no per-channel shape parameters.
            "energy_other": (np.zeros(n_clusters, dtype=np.float32) if has_dual_readout else energy),
            "num_hits": num_hits,
            "sigma_x": widths[:, 0],
            "sigma_y": widths[:, 1],
            "sigma_z": widths[:, 2],
            # The dual-readout topological clusters are built from calorimeter cells only.
            "num_muon_hits": np.zeros(n_clusters, dtype=np.float32),
            "energy_muon": np.zeros(n_clusters, dtype=np.float32),
        }
    )


def _idea_relation(prop_data: Any, name: str, iev: int) -> SparseMatrixCOO:
    """Return an IDEA MCParticle -> reconstructed-object relation."""
    obj = awkward.to_numpy(prop_data[f"_{name}_from/_{name}_from.index"][iev])
    gp = awkward.to_numpy(prop_data[f"_{name}_to/_{name}_to.index"][iev])
    weight = awkward.to_numpy(prop_data[f"{name}.weight"][iev])
    return gp.astype(np.int32), obj.astype(np.int32), weight.astype(np.float32)


def process_one_file_idea(fn: str, ofn: str, first_event: int = 0, num_events: int = -1, track_source: str = "fitted") -> None:
    events = read_idea_events(fn, first_event, num_events, track_source)
    if events:
        started = time.monotonic()
        print(f"idea_postprocessing: writing {len(events)} events to {ofn}", flush=True)
        awkward.to_parquet(events_to_record([event for _, event in events]), ofn)
        print(f"idea_postprocessing: parquet write completed in {time.monotonic() - started:.1f}s", flush=True)


def read_idea_events(fn: str, first_event: int = 0, num_events: int = -1, track_source: str = "fitted"):
    """Convert IDEA events to the track/cluster view and the general (full) view.

    Tracks are the fitted tracks; the legacy truth-seeded proxies require an explicit option.
    """
    from mlpf.data.key4hep.idea_full import build_idea_full, required_branches, tracker_digis

    if track_source not in {"fitted", "truth_seeded"}:
        raise ValueError(f"Unknown IDEA track source: {track_source}")
    fitted = track_source == "fitted"
    track_collection = TRACK_COLLECTION if fitted else "TracksFromGenParticles"
    print(f"idea_postprocessing: opening input={fn}", flush=True)
    # The default multithreaded local-file source can spend minutes waiting in
    # constrained batch environments. IDEA files are local production outputs;
    # memory mapping avoids that thread-pool overhead and makes branch reads
    # deterministic (about 10 ms versus minutes for the event-0 MC PDG branch).
    root_file = uproot.open(fn, handler=uproot.source.file.MemmapSource)
    tree = root_file["events"]
    metadata = root_file["podio_metadata"]
    prefix = "events___CollectionTypeInfo/events___CollectionTypeInfo."
    names = metadata[prefix + "name"].array()[0]
    ids = metadata[prefix + "collectionID"].array()[0]
    collection_ids = dict(zip(names, ids))
    cell_collection_id = collection_ids["TopoClusterAllCells"]
    if track_collection not in collection_ids:
        raise ValueError(
            f"IDEA input has no {track_collection}. Regenerate reconstruction with GGTF/GenFit, or explicitly use --idea-track-source truth_seeded for legacy files."
        )
    digis = tracker_digis(collection_ids)
    stop = tree.num_entries if num_events == -1 else min(tree.num_entries, first_event + num_events)
    if first_event < 0 or first_event >= tree.num_entries or stop <= first_event:
        raise ValueError(f"Invalid IDEA event range [{first_event}, {stop}) for input with {tree.num_entries} events")
    print(
        f"idea_postprocessing: selected events [{first_event}, {stop}) ({stop - first_event}/{tree.num_entries})",
        flush=True,
    )
    branches = [
        mc_coll,
        f"{mc_coll}.PDG",
        f"{mc_coll}.momentum.x",
        f"{mc_coll}.momentum.y",
        f"{mc_coll}.momentum.z",
        f"{mc_coll}.mass",
        f"{mc_coll}.charge",
        f"{mc_coll}.generatorStatus",
        f"{mc_coll}.simulatorStatus",
        f"{mc_coll}.daughters_begin",
        f"{mc_coll}.daughters_end",
        f"_{mc_coll}_daughters/_{mc_coll}_daughters.index",
        "TopoClusterAll",
        "TopoClusterAllCells",
        "_TopoClusterAll_hits/_TopoClusterAll_hits.index",
        "_TopoClusterAll_hits/_TopoClusterAll_hits.collectionID",
        "_TopoClusterAll_shapeParameters",
        "ClusterMCParticleLinks.weight",
        "_ClusterMCParticleLinks_from/_ClusterMCParticleLinks_from.index",
        "_ClusterMCParticleLinks_to/_ClusterMCParticleLinks_to.index",
    ]
    branches += [track_collection, f"_{track_collection}_trackStates"]
    if fitted:
        branches += [f"_{track_collection}_trackerHits/_{track_collection}_trackerHits.{field}" for field in ["index", "collectionID"]]
        for links, simulation in TRACK_HIT_LINKS.items():
            branches.append(links + ".weight")
            branches += [f"_{links}_{direction}/_{links}_{direction}.{field}" for direction in ["from", "to"] for field in ["index", "collectionID"]]
            branches += [f"_{simulation}_particle/_{simulation}_particle.{field}" for field in ["index", "collectionID"]]
        branches += [f"{collection}.position.{axis}" for collection in TRACK_HIT_COLLECTIONS for axis in "xyz"]
    else:
        branches += [
            "TracksFromGenParticlesAssociation.weight",
            "_TracksFromGenParticlesAssociation_from/_TracksFromGenParticlesAssociation_from.index",
            "_TracksFromGenParticlesAssociation_to/_TracksFromGenParticlesAssociation_to.index",
        ]
    # Hit inputs and direct truth links of the general view; some are shared with the fitted-track truth.
    branches = list(dict.fromkeys(branches + required_branches(digis)))
    load_started = time.monotonic()
    print(f"idea_postprocessing: source={track_collection}; loading {len(branches)} ROOT branch groups", flush=True)
    # Apply the event selection while uproot reads the ROOT file. Previously
    # --first-event/--num-events only limited the later Python loop, so even a
    # one-event diagnostic unnecessarily materialized the complete file.
    prop_data = tree.arrays(branches, entry_start=first_event, entry_stop=stop)
    print(
        f"idea_postprocessing: ROOT load completed in {time.monotonic() - load_started:.1f}s",
        flush=True,
    )
    b_field = EDM4HEP.DETECTORS["idea"].b_field
    ret = []

    # Truth reference uses the same propagated-particle definition as the
    # established CLIC/CLD path.
    pdg_abs = np.abs(prop_data[f"{mc_coll}.PDG"])
    truth_mask = (
        (prop_data[f"{mc_coll}.generatorStatus"] == 1)
        & (pdg_abs != 12)
        & (pdg_abs != 14)
        & (pdg_abs != 16)
        & ((prop_data[f"{mc_coll}.simulatorStatus"] & 0x0F000000) != 0)
    )
    truth_p4 = vector.awk(
        awkward.zip(
            {
                "px": prop_data[f"{mc_coll}.momentum.x"][truth_mask],
                "py": prop_data[f"{mc_coll}.momentum.y"][truth_mask],
                "pz": prop_data[f"{mc_coll}.momentum.z"][truth_mask],
                "mass": prop_data[f"{mc_coll}.mass"][truth_mask],
            }
        )
    )
    genmet = compute_met(truth_p4)
    genjets = compute_jets(truth_p4)

    print(
        f"idea_postprocessing: truth preparation completed in {time.monotonic() - load_started:.1f}s",
        flush=True,
    )
    for local_iev, iev in enumerate(range(first_event, stop)):
        event_started = time.monotonic()
        print(f"idea_postprocessing: event {iev} started", flush=True)
        gen = gen_to_features(prop_data, local_iev)
        if fitted:
            selection = fitted_track_selection(prop_data, local_iev, b_field)
            tracks = idea_track_to_features(prop_data, local_iev, b_field, selection=selection)
            gp_to_track, radii, hit_counts = fitted_track_truth(prop_data, local_iev, collection_ids, selection[0])
            tracks = awkward.Record({name: radii if name == "radiusOfInnermostHit" else tracks[name] for name in tracks.fields})
            preferred_tracks = preferred_track_representatives(gp_to_track, tracks, hit_counts)
            raw_track_count = len(prop_data[track_collection][local_iev][f"{track_collection}.type"])
        else:
            tracks = idea_track_to_features(prop_data, local_iev, b_field, coll=track_collection)
            gp_to_track = _idea_relation(prop_data, "TracksFromGenParticlesAssociation", local_iev)
            raw_track_count = len(tracks["type"])
            preferred_tracks = None
        clusters = idea_cluster_to_features(prop_data, local_iev, cell_collection_id)
        gp_to_cluster = _idea_relation(prop_data, "ClusterMCParticleLinks", local_iev)
        # General view from the direct (not ancestor-propagated) links.
        full_view = build_idea_full(
            prop_data,
            local_iev,
            collection_ids,
            gen,
            len(tracks["type"]),
            len(clusters["elemtype"]),
            gp_to_track,
            gp_to_cluster,
            awkward.to_numpy(clusters["energy"]),
            float(awkward.sum(truth_p4[local_iev].energy)),
            jetdef,
            jet_ptcut,
            digis,
        )
        # Shower descendants can belong to a primary calorimeter target. A fitted
        # secondary track must not acquire an ancestor's charge or four-momentum.
        if fitted:
            empty_relation = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0))
            gp_to_cluster, _ = add_daughters_to_status1(gen, gp_to_cluster, empty_relation)
        else:
            # Preserve historical proxy target semantics only in explicit legacy mode.
            gp_to_cluster, gp_to_track = add_daughters_to_status1(gen, gp_to_cluster, gp_to_track)

        n_gp, n_track, n_cluster = (
            len(gen["PDG"]),
            len(tracks["type"]),
            len(clusters["elemtype"]),
        )
        trk_weights = np.asarray(
            coo_matrix(
                (gp_to_track[2], (gp_to_track[0], gp_to_track[1])),
                shape=(n_gp, n_track),
            ).todense()
        )
        cl_weights = np.asarray(
            coo_matrix(
                (gp_to_cluster[2], (gp_to_cluster[0], gp_to_cluster[1])),
                shape=(n_gp, n_cluster),
            ).todense()
        )
        gp_track_measurement = np.max(trk_weights, axis=1) if n_track else np.zeros(n_gp)
        if n_cluster:
            gp_cluster_measurement = idea_cluster_energy_by_genparticle(cl_weights, awkward.to_numpy(clusters["energy"]))
        else:
            gp_cluster_measurement = np.zeros(n_gp)

        # Give every object to its largest contributor, then retain only
        # visible status-1 particles. Tracks take precedence over clusters.
        trk_to_gp = np.argmax(trk_weights, axis=0) if n_gp and n_track else np.empty(0, dtype=np.int32)
        cl_to_gp = np.argmax(cl_weights, axis=0) if n_gp and n_cluster else np.empty(0, dtype=np.int32)
        if n_track:
            trk_to_gp[np.max(trk_weights, axis=0) <= 0] = -1
        if n_cluster:
            cl_to_gp[np.max(cl_weights, axis=0) <= 0] = -1

        status1 = awkward.to_numpy(gen["generatorStatus"] == 1)
        nonnu = ~np.isin(np.abs(awkward.to_numpy(gen["PDG"])), [12, 14, 16])
        represented = np.zeros(n_gp, dtype=bool)
        represented[trk_to_gp[trk_to_gp >= 0]] = True
        represented[cl_to_gp[cl_to_gp >= 0]] = True
        keep = status1 & nonnu & represented
        print(
            f"idea_counts: iev={iev} gen={n_gp} tracks={n_track} clusters={n_cluster} "
            f"status1_visible={np.sum(status1 & nonnu)} represented={np.sum(keep)} "
            f"track_links={len(gp_to_track[0])} cluster_links={len(gp_to_cluster[0])}",
            flush=True,
        )
        kept_gp = np.where(keep)[0]
        old_to_new = {old: new for new, old in enumerate(kept_gp)}
        gen_for_matrix = {feat: gen[feat] for feat in particle_feature_order if feat != "particle_number"}
        gen_for_matrix["gp_to_track"] = gp_track_measurement
        gen_for_matrix["gp_to_cluster"] = gp_cluster_measurement
        gen_for_matrix["particle_number"] = np.zeros(n_gp, dtype=np.float32)
        gen_matrix = get_feature_matrix(gen_for_matrix, particle_feature_order)
        gen_matrix = gen_matrix[kept_gp]
        gen_matrix[:, particle_feature_order.index("particle_number")] = np.arange(1, len(kept_gp) + 1)
        # Representatives not captured by a target jet must use the schema's
        # explicit "not in a jet" value.  Starting from zero incorrectly
        # assigned them to jet 0, including when an event had no target jets.
        gen_matrix[:, particle_feature_order.index("jet_idx")] = -1

        ytrack = np.zeros((n_track, len(particle_feature_order)), dtype=np.float32)
        ycluster = np.zeros((n_cluster, len(particle_feature_order)), dtype=np.float32)
        used = set()
        # Exactly one representative carries each target particle's kinematics;
        # other associated elements carry only the shared particle number.
        for it, old_gp in enumerate(trk_to_gp):
            if old_gp not in old_to_new:
                continue
            new_gp = old_to_new[int(old_gp)]
            pn = gen_matrix[new_gp, particle_feature_order.index("particle_number")]
            ytrack[it, particle_feature_order.index("particle_number")] = pn
            if old_gp not in used and (preferred_tracks is None or preferred_tracks.get(int(old_gp)) == it):
                ytrack[it] = gen_matrix[new_gp]
                ytrack[it, 0] = map_neutral_to_charged(map_pdgid_to_candid(ytrack[it, 0], ytrack[it, 1]))
                used.add(int(old_gp))
        for ic, old_gp in enumerate(cl_to_gp):
            if old_gp not in old_to_new:
                continue
            new_gp = old_to_new[int(old_gp)]
            pn = gen_matrix[new_gp, particle_feature_order.index("particle_number")]
            ycluster[ic, particle_feature_order.index("particle_number")] = pn
            if old_gp not in used:
                ycluster[ic] = gen_matrix[new_gp]
                ycluster[ic, 0] = map_charged_to_neutral(map_pdgid_to_candid(ycluster[ic, 0], ycluster[ic, 1]))
                ycluster[ic, 1] = 0
                used.add(int(old_gp))

        # Drop a target that lost its representative due to relation conflicts.
        valid_pn = set(ytrack[ytrack[:, 0] > 0, -1].astype(int)) | set(ycluster[ycluster[:, 0] > 0, -1].astype(int))
        for y in (ytrack, ycluster):
            y[~np.isin(y[:, -1].astype(int), list(valid_pn))] = 0

        ytarget = np.concatenate([ytrack, ycluster])
        reps = ytarget[ytarget[:, 0] != 0]
        if len(reps):
            target_p4 = vector.awk(
                awkward.zip(
                    {
                        "pt": reps[:, 2],
                        "eta": reps[:, 3],
                        "phi": np.arctan2(reps[:, 4], reps[:, 5]),
                        "energy": reps[:, 6],
                    }
                )
            )
            targetjets, constituents = compute_jets(target_p4, with_indices=True)
            rep_indices = np.where(ytarget[:, 0] != 0)[0]
            for jet_idx, indices in enumerate(constituents.to_list()):
                ytarget[rep_indices[indices], particle_feature_order.index("jet_idx")] = jet_idx
            ytrack = ytarget[:n_track]
            ycluster = ytarget[n_track:]
        else:
            targetjets = awkward.Array({"pt": [], "eta": [], "phi": [], "energy": []})

        xtrack = get_feature_matrix(tracks, track_feature_order).astype(np.float32)
        xcluster = get_feature_matrix(clusters, cluster_feature_order).astype(np.float32)
        for arr in (xtrack, xcluster, ytrack, ycluster):
            sanitize(arr)
        ret.append(
            (
                iev,
                {
                    **full_view,
                    "X_track": xtrack,
                    "X_cluster": xcluster,
                    "metadata_track_source": TRACK_SOURCE if fitted else PROXY_TRACK_SOURCE,
                    "metadata_track_collection": track_collection,
                    "metadata_track_quality_policy": TRACK_QUALITY_POLICY if fitted else "legacy_proxy",
                    "metadata_track_truth_policy": TRACK_TRUTH_POLICY if fitted else "legacy_proxy",
                    "metadata_track_truth_min_purity": TRACK_TRUTH_MIN_PURITY if fitted else 0.0,
                    "metadata_tracks_raw": raw_track_count,
                    "metadata_tracks_rejected_quality": raw_track_count - n_track,
                    "metadata_tracks_truth_matched": len(gp_to_track[0]),
                    "metadata_candidate_source": "target_oracle",
                    "metadata_suitable_for_physics": False,
                    "ytarget_track": ytrack,
                    "ytarget_cluster": ycluster,
                    # IDEA_o1_v03 does not produce reconstructed PFOs.
                    "genmet": float(genmet[local_iev]),
                    "genjet": get_feature_matrix(genjets[local_iev], ["pt", "eta", "phi", "energy"]),
                    "targetjet": get_feature_matrix(targetjets, ["pt", "eta", "phi", "energy"]),
                },
            )
        )
        print(
            f"idea_postprocessing: event {iev} completed in {time.monotonic() - event_started:.1f}s",
            flush=True,
        )

    root_file.close()
    return ret


FULL_VIEW_FIELDS = {
    "ylabel_track",
    "ylabel_cluster",
    "ylabel_hit_tracker",
    "ylabel_hit_calo",
    "target_particles",
    "target_instances",
    "target_energy_accounting",
    "targetjet_full",
}


def _has_full_targets(ofn: str) -> bool:
    try:
        fields = set(awkward.metadata_from_parquet(ofn)["form"].fields)
    except Exception:
        return False
    return FULL_VIEW_FIELDS.issubset(fields)


def _validate_cached_idea_tracks(filename: str, track_source: str) -> None:
    if track_source not in {"fitted", "truth_seeded"}:
        raise ValueError(f"Unknown IDEA track source: {track_source}")
    expected = TRACK_SOURCE if track_source == "fitted" else PROXY_TRACK_SOURCE
    cached = awkward.from_parquet(filename)
    try:
        validate_track_provenance(cached, expected)
    except ValueError as error:
        raise ValueError("Cached IDEA parquet has incompatible track provenance. Choose a new output directory or regenerate it.") from error


def _file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ild_file_provenance(filename):
    code_files = [
        Path(__file__),
        Path(__file__).with_name("ild.py"),
        Path(__file__).parents[1] / "target_building.py",
        Path(__file__).parents[2] / "conf.py",
    ]
    return {
        **ILD_PROVENANCE,
        "metadata_input_file": Path(filename).name,
        "metadata_input_sha256": _file_digest(filename),
        "metadata_postprocessor_sha256": hashlib.sha256("".join(_file_digest(path) for path in code_files).encode()).hexdigest(),
    }


def _validate_cached_ild_tracks(filename, source):
    expected_fields = _ild_file_provenance(source)
    try:
        cached = awkward.from_parquet(filename, columns=list(expected_fields))
        for field, expected in expected_fields.items():
            values = awkward.to_list(cached[field])
            if not isinstance(values, list) or not values or any(value != expected for value in values):
                raise ValueError(f"Incompatible {field}")
    except (ValueError, KeyError) as error:
        raise ValueError(f"Cached ILD parquet {filename} has incompatible provenance; regenerate it") from error


def _tracker_link_branches(relations, include_collection_ids=False):
    branches = []
    for relation, sim in relations.values():
        for side in ("from", "to"):
            branches.append(f"_{relation}_{side}/_{relation}_{side}.index")
            if include_collection_ids:
                branches.append(f"_{relation}_{side}/_{relation}_{side}.collectionID")
        branches.extend([f"_{sim}_particle/_{sim}_particle.{field}" for field in ("index", "collectionID")])
    return list(dict.fromkeys(branches))


def _validate_ild_collection_ids(tree, links, collection_ids, track_collection):
    for side, expected in (("from", track_collection), ("to", mc_coll)):
        actual = awkward.flatten(links[f"_SiTracksMCTruthLink_{side}/_SiTracksMCTruthLink_{side}.collectionID"])
        if not bool(awkward.all(actual == collection_ids[expected])):
            raise ValueError(f"ILD track truth links have unexpected {side} collection IDs")
    for kind, expected in (("tracks", track_collection), ("clusters", "PandoraClusters")):
        actual = tree[f"_PandoraPFOs_{kind}/_PandoraPFOs_{kind}.collectionID"].array()
        if not bool(awkward.all(awkward.flatten(actual) == collection_ids[expected])):
            raise ValueError(f"PandoraPFOs reference unexpected {kind} collections")


def remap_calohit_link_collections(calohit_links: awkward.Array, link_to_cluster: Dict[str, str], collectionIDs: Dict[str, int]) -> awkward.Array:
    """Point CalohitMCTruthLink at the hit collections the clusters reference, when it links index-aligned
    copies of them (MAIA: Digi instead of Rec, same index = same cell)."""
    colids = {collectionIDs[a]: collectionIDs[b] for a, b in link_to_cluster.items()}
    key = "_CalohitMCTruthLink_from/_CalohitMCTruthLink_from.collectionID"
    calohit_links[key] = awkward.Array([[colids.get(int(x), int(x)) for x in ev] for ev in calohit_links[key]])
    return calohit_links


def check_track_references(
    tree: Any, prop_data: Any, sitrack_links: Any, detector_cfg: EDM4HEP.Detector, collectionIDs_reverse: Dict[int, str]
) -> None:
    """The truth links, the PFOs and the track subset must reference tracks by index into the track collection."""
    track_coll = detector_cfg.track_collection
    references = {
        detector_cfg.track_truth_collection: sitrack_links["_SiTracksMCTruthLink_from/_SiTracksMCTruthLink_from.collectionID"],
        "PandoraPFOs": tree["_PandoraPFOs_tracks/_PandoraPFOs_tracks.collectionID"].array(),
    }
    if detector_cfg.track_subset:
        subset = f"{detector_cfg.track_subset}_objIdx"
        references[detector_cfg.track_subset] = prop_data[subset][f"{subset}.collectionID"]
    for name, colids in references.items():
        other = {collectionIDs_reverse.get(int(c), c) for c in np.unique(awkward.to_numpy(awkward.flatten(colids)))} - {track_coll}
        if other:
            raise ValueError(f"{name} references tracks in {sorted(other)}, expected {track_coll}")


def pfo_track_indices(prop_data: Any, iev: int, idx_rp_to_track: Any, detector_cfg: EDM4HEP.Detector) -> np.ndarray:
    """The PFO track references, indices into the track collection, as indices among the selected tracks."""
    _, position = track_selection(prop_data, iev, detector_cfg.track_collection, detector_cfg.track_subset)
    rp_tracks = position[awkward.to_numpy(idx_rp_to_track).astype(np.int64)]
    if np.any(rp_tracks < 0):
        raise ValueError(f"event {iev}: PandoraPFOs use tracks outside {detector_cfg.track_subset}")
    return rp_tracks


def _read_pf_properties(tree, detector_cfg, include_track_refs=False):
    track_coll = detector_cfg.track_collection
    mc_coll = detector_cfg.mc_collection
    return tree.arrays(
        [
            mc_coll,
            f"{mc_coll}.PDG",
            f"{mc_coll}.momentum.x",
            f"{mc_coll}.momentum.y",
            f"{mc_coll}.momentum.z",
            f"{mc_coll}.mass",
            f"{mc_coll}.charge",
            f"{mc_coll}.generatorStatus",
            f"{mc_coll}.simulatorStatus",
            f"{mc_coll}.daughters_begin",
            f"{mc_coll}.daughters_end",
            f"_{mc_coll}_daughters/_{mc_coll}_daughters.index",
            f"{mc_coll}.vertex.x",
            f"{mc_coll}.vertex.y",
            f"{mc_coll}.vertex.z",
            track_coll,
            f"_{track_coll}_trackStates",
            "PandoraClusters",
            "_PandoraClusters_hits/_PandoraClusters_hits.index",
            "_PandoraClusters_hits/_PandoraClusters_hits.collectionID",
            "PandoraPFOs",
        ]
        + ([f"{track_coll}_dQdx"] if detector_cfg.track_has_dqdx else [])
        + ([f"{detector_cfg.track_subset}_objIdx"] if detector_cfg.track_subset else [])
        + ([f"_{track_coll}_trackerHits/_{track_coll}_trackerHits.{field}" for field in ("index", "collectionID")] if include_track_refs else [])
    )


def _read_track_truth_links(tree, detector_cfg, collectionIDs, validate_ild=False):
    track_coll = detector_cfg.track_collection
    truth_collection = detector_cfg.track_truth_collection
    sitrack_links = tree.arrays(
        [
            f"{truth_collection}.weight",
            f"_{truth_collection}_to/_{truth_collection}_to.collectionID",
            f"_{truth_collection}_to/_{truth_collection}_to.index",
            f"_{truth_collection}_from/_{truth_collection}_from.collectionID",
            f"_{truth_collection}_from/_{truth_collection}_from.index",
        ]
    )
    sitrack_links = awkward.Record({k.replace(truth_collection, "SiTracksMCTruthLink"): sitrack_links[k] for k in sitrack_links.fields})
    if validate_ild:
        _validate_ild_collection_ids(tree, sitrack_links, collectionIDs, track_coll)

    return sitrack_links


def _assign_target_jets(ytarget_track, ytarget_cluster):
    # cluster target particles to jets, save per-particle jet index
    ytarget = np.concatenate([ytarget_track, ytarget_cluster], axis=0)
    ytarget_constituents = -1 * np.ones(len(ytarget), dtype=np.int64)
    valid = ytarget[:, 0] != 0
    # jet constituent indices enumerate the selected rows; map them back to rows before masking
    index_mapping = np.flatnonzero(valid)
    ytarget = ytarget[valid]
    ytarget_p4 = ytarget[:, 2:7]
    ytarget_p4 = vector.awk(
        awkward.zip(
            {
                "pt": ytarget_p4[:, 0],
                "eta": ytarget_p4[:, 1],
                "phi": np.arctan2(ytarget_p4[:, 2], ytarget_p4[:, 3]),
                "energy": ytarget_p4[:, 4],
            }
        )
    )
    target_jets, target_jets_indices = compute_jets(ytarget_p4, with_indices=True)
    sorted_jet_idx = awkward.argsort(target_jets.pt, axis=-1, ascending=False).to_list()
    target_jets_indices = target_jets_indices.to_list()
    for jet_idx in sorted_jet_idx:
        jet_constituents = [index_mapping[idx] for idx in target_jets_indices[jet_idx]]  # map back to constituent index *before* masking
        ytarget_constituents[jet_constituents] = jet_idx
    ytarget_track_constituents = ytarget_constituents[: len(ytarget_track)]
    ytarget_cluster_constituents = ytarget_constituents[len(ytarget_track) :]
    ytarget_track[:, particle_feature_order.index("jet_idx")] = ytarget_track_constituents
    ytarget_cluster[:, particle_feature_order.index("jet_idx")] = ytarget_cluster_constituents

    return target_jets


def process_one_file(
    fn: str,
    ofn: str,
    detector: str,
    first_event: int = 0,
    num_events: int = -1,
    idea_track_source: str = "fitted",
) -> None:
    if os.path.isfile(ofn) and num_events == -1 and first_event == 0:
        # An output with incompatible provenance is an error, never silently replaced.
        if detector == "idea":
            _validate_cached_idea_tracks(ofn, idea_track_source)
        elif detector == "ild":
            _validate_cached_ild_tracks(ofn, fn)
        # A complete output with the full target view can be reused; one without it is regenerated.
        if _has_full_targets(ofn):
            print("{} exists".format(ofn))
            return

    if detector == "idea":
        process_one_file_idea(fn, ofn, first_event, num_events, track_source=idea_track_source)
        return

    events = read_events(fn, detector, first_event, num_events)
    if events:
        awkward.to_parquet(events_to_record([event for _, event in events]), ofn)


def events_to_record(events, fields=None):
    return awkward.Record({key: awkward.from_iter([event[key] for event in events]) for key in (fields or events[0])})


def read_events(fn, detector, first_event=0, num_events=-1, idea_track_source="fitted"):
    """Return (ROOT entry index, postprocessed event) pairs for one input file."""
    if detector == "idea":
        return read_idea_events(fn, first_event, num_events, idea_track_source)

    detector_cfg = EDM4HEP.DETECTORS[detector]
    # this detector's collection names
    mc_coll = detector_cfg.mc_collection
    track_coll = detector_cfg.track_collection
    relations = detector_cfg.tracker_relations or KEY4HEP_TRACKER_HITS
    ild_provenance = _ild_file_provenance(fn) if detector == "ild" else {}

    print("loading {}".format(fn))
    fi = uproot.open(
        fn,
        **({"handler": uproot.source.file.MemmapSource} if os.path.isfile(fn) else {}),
    )
    arrs = fi["events"]

    # map collection ID name to numerical key
    collectionIDs = {
        k: v
        for k, v in zip(
            fi.get("podio_metadata").arrays("events___CollectionTypeInfo/events___CollectionTypeInfo.name")[
                "events___CollectionTypeInfo/events___CollectionTypeInfo.name"
            ][0],
            fi.get("podio_metadata").arrays("events___CollectionTypeInfo/events___CollectionTypeInfo.collectionID")[
                "events___CollectionTypeInfo/events___CollectionTypeInfo.collectionID"
            ][0],
        )
    }
    collectionIDs_reverse = {v: k for (k, v) in collectionIDs.items()}
    cellid_encodings = get_cellid_encodings(fi)
    if not detector_cfg.require_cellid_encoding and not cellid_encodings:
        print(f"{detector} has no CellIDEncoding metadata: tracker system/side/layer are unknown (zero).")

    # the track -> tracker hit references: ILD's truth, and dE/dx from hits
    prop_data = _read_pf_properties(arrs, detector_cfg, detector == "ild" or bool(detector_cfg.track_dedx_sensors))
    calohit_links = arrs.arrays(
        [
            "CalohitMCTruthLink.weight",
            "_CalohitMCTruthLink_to/_CalohitMCTruthLink_to.collectionID",
            "_CalohitMCTruthLink_to/_CalohitMCTruthLink_to.index",
            "_CalohitMCTruthLink_from/_CalohitMCTruthLink_from.collectionID",
            "_CalohitMCTruthLink_from/_CalohitMCTruthLink_from.index",
        ]
    )
    if detector_cfg.calohit_link_collections:
        calohit_links = remap_calohit_link_collections(calohit_links, detector_cfg.calohit_link_collections, collectionIDs)
    sitrack_links = _read_track_truth_links(arrs, detector_cfg, collectionIDs, detector == "ild")
    check_track_references(arrs, prop_data, sitrack_links, detector_cfg, collectionIDs_reverse)

    tracker_link_branches = _tracker_link_branches(relations, detector == "ild")
    for _, sim_name in relations.values():
        # Per-hit simulated momentum and the produced-by-secondary flag for the full view labels.
        sim_fields = [f"{sim_name}/{sim_name}.{field}" for field in ("momentum.x", "momentum.y", "momentum.z", "quality")]
        tracker_link_branches.extend(branch for branch in sim_fields if branch in arrs)
    tracker_links = arrs.arrays(list(dict.fromkeys(tracker_link_branches)))
    mcp_id = collectionIDs[mc_coll]

    # maps the recoparticle track/cluster index (in tracks_begin,end and clusters_begin,end)
    # to the index in the track/cluster collection
    idx_rp_to_cluster = arrs["_PandoraPFOs_clusters/_PandoraPFOs_clusters.index"].array()
    idx_rp_to_track = arrs["_PandoraPFOs_tracks/_PandoraPFOs_tracks.index"].array()

    b_field = detector_cfg.b_field
    hit_collections = detector_cfg.hit_collections
    # a muon collection that is not read would leave the cluster muon features silently zero
    # and dE/dx from hits would silently skip a sensor collection that is not read
    unread_collections = [c for c in (*detector_cfg.muon_collections, *detector_cfg.track_dedx_sensors) if c not in hit_collections]
    if unread_collections:
        raise ValueError(f"Muon or dE/dx sensor collections {unread_collections} are not among the hit collections read for {detector}")
    muon_collection_ids = tuple(collectionIDs[c] for c in detector_cfg.muon_collections)
    for relation in detector_cfg.hit_truth_relations:
        calohit_links = append_relation_truth_links(calohit_links, arrs, relation, collectionIDs, mcp_id)

    hit_data = {}
    for k in hit_collections:
        if k in arrs:
            hit_data[k] = arrs[k].array()
        else:
            raise KeyError(f"Hit collection {k} not found in the input file! Available collections: {arrs.keys()}")

    # Compute truth MET and jets from status-1 pythia particles that were actually propagated
    # through the simulation. The simulatorStatus bitmask records what the simulation did with
    # each particle (see edm4hep.yaml, edm4hep::MCParticle); 0x0F000000 selects bits 24-27:
    #   BITStopped = 24, BITLeftDetector = 25, BITDecayedInCalorimeter = 26, BITDecayedInTracker = 27.
    # Any of them set means Geant4 propagated the particle to an endpoint (stopped, left the
    # detector, or decayed in the tracker/calorimeter) and it could therefore deposit energy.
    # Particles with none of these bits were never tracked (e.g. generator particles skipped by
    # the simulation); they deposit nothing and can never enter the target, so including them in
    # the truth reference biases the target/truth response down. Bits 28-30 (vertex-not-parent-
    # endpoint, backscatter, created-in-simulation) and the slcio conversion artifact on bit 31
    # are deliberately not used.
    mc_pdg = np.abs(prop_data[f"{mc_coll}.PDG"])
    mc_st1_mask = (
        (prop_data[f"{mc_coll}.generatorStatus"] == 1)
        & (mc_pdg != 12)
        & (mc_pdg != 14)
        & (mc_pdg != 16)
        & ((prop_data[f"{mc_coll}.simulatorStatus"] & 0x0F000000) != 0)
    )
    # A parent the simulation propagated, whose status-1 daughters it did not, is the object the
    # detector actually saw: the daughters were created outside the world volume. Dropping the
    # daughters (above) removes their energy from the reference even though the parent's shower is
    # sitting in the calorimeter, so the reference undercounts what is measurable. Adding the
    # parent instead keeps the energy and matches what the target can contain. Its four-momentum
    # is the sum of the daughters', so this is not double counting: the daughters are already
    # excluded by the propagated requirement.
    if use_surrogate_ancestors:
        mc_surrogate_mask = find_surrogate_ancestors_from_record(prop_data, mc_coll)
        mc_st1_mask = mc_st1_mask | mc_surrogate_mask

    mc_st1_p4 = vector.awk(
        awkward.zip(
            {
                "px": prop_data[f"{mc_coll}.momentum.x"][mc_st1_mask],
                "py": prop_data[f"{mc_coll}.momentum.y"][mc_st1_mask],
                "pz": prop_data[f"{mc_coll}.momentum.z"][mc_st1_mask],
                "mass": prop_data[f"{mc_coll}.mass"][mc_st1_mask],
            }
        )
    )
    met_st1 = compute_met(mc_st1_p4)
    genjets_st1 = compute_jets(mc_st1_p4)

    ret = []
    if num_events == -1:
        num_events = arrs.num_entries - first_event

    for iev in tqdm.tqdm(range(first_event, first_event + num_events), total=num_events):
        # get the reco particles
        reco_arr = get_reco_properties(prop_data, iev)

        reco_type = np.abs(reco_arr["PDG"])

        n_rps = len(reco_type)
        reco_features = awkward.Record(
            {
                "PDG": np.abs(reco_type),
                "charge": reco_arr["charge"],
                "pt": reco_arr["pt"],
                "eta": reco_arr["eta"],
                "sin_phi": np.sin(reco_arr["phi"]),
                "cos_phi": np.cos(reco_arr["phi"]),
                "energy": reco_arr["energy"],
                "ispu": np.zeros(len(reco_type)),
                "generatorStatus": np.zeros(len(reco_type)),
                "simulatorStatus": np.zeros(len(reco_type)),
                "gp_to_track": np.zeros(len(reco_type)),
                "gp_to_cluster": np.zeros(len(reco_type)),
                "jet_idx": np.zeros(len(reco_type)),
                "particle_number": np.zeros(len(reco_type)),
            }
        )

        # get the genparticles and the links between genparticles and tracks/clusters
        try:
            gpdata = get_genparticles_and_adjacencies(
                prop_data,
                hit_data,
                calohit_links,
                sitrack_links,
                tracker_links,
                iev,
                collectionIDs,
                collectionIDs_reverse,
                mcp_id,
                b_field,
                cellid_encodings,
                detector_cfg.require_cellid_encoding,
                muon_collection_ids,
                track_coll,
                relations,
                detector_cfg.track_has_dqdx,
                detector == "ild",
                track_ecal_entry=detector_cfg.track_ecal_entry,
                cluster_angles_from_position=detector_cfg.cluster_angles_from_position,
                mc_collection=mc_coll,
                track_subset=detector_cfg.track_subset,
                track_dedx_sensors=detector_cfg.track_dedx_sensors,
            )
        except ValueError as e:
            if detector == "ild":
                raise
            print(f"Skipping event {iev} because it has no visible particles: {e}")
            continue

        # Cluster-independent targets and per-element truth labels for the full view.
        # Built before the track/cluster cleaning, which merges particles for the PF view only.
        full_targets = build_full_targets(
            gpdata.truth,
            gpdata.gen_features,
            len(gpdata.track_features["type"]),
            len(gpdata.cluster_features["type"]),
            source_energy=float(awkward.sum(mc_st1_p4[iev].energy)),
            jetdef=jetdef,
            jet_ptcut=jet_ptcut,
        )

        # find the reconstructable genparticles and associate them to the best track/cluster
        premerge_energy = float(awkward.sum(gpdata.gen_features["energy"]))
        premerge_particles = len(gpdata.gen_features["energy"])
        (
            gpdata_cleaned,
            gp_to_obj,
            gp_to_hit_idx,
            track_to_gp_inclusive,
            cluster_to_gp_inclusive,
            hit_to_gp_inclusive,
        ) = assign_genparticles_to_obj_and_merge(gpdata, assignment=detector_cfg.target_assignment)

        n_tracks = len(gpdata_cleaned.track_features["type"])
        n_clusters = len(gpdata_cleaned.cluster_features["type"])
        n_gps = len(gpdata_cleaned.gen_features["PDG"])

        assert len(gp_to_obj) == len(gpdata_cleaned.gen_features["PDG"])
        assert gp_to_obj.shape[1] == 2

        # for each reco particle, find the tracks and clusters associated with it
        # construct track/cluster -> recoparticle maps
        if detector == "ild":
            track_to_rp, cluster_to_rp = pfo_representatives(
                reco_arr, idx_rp_to_track[iev], idx_rp_to_cluster[iev], gpdata_cleaned.track_features["p"], gpdata_cleaned.cluster_features["energy"]
            )
        else:
            rp_tracks = pfo_track_indices(prop_data, iev, idx_rp_to_track[iev], detector_cfg)
            track_to_rp, cluster_to_rp = get_recoptcl_to_obj(n_rps, reco_arr, rp_tracks, idx_rp_to_cluster[iev])

        # get the track/cluster -> genparticle map (exclusive)
        track_to_gp_exclusive_map = {itrk: igp for igp, itrk in enumerate(gp_to_obj[:, 0]) if itrk != -1}
        cluster_to_gp_exclusive_map = {icl: igp for igp, icl in enumerate(gp_to_obj[:, 1]) if icl != -1}

        used_gps = np.zeros(n_gps, dtype=np.int64)
        track_to_gp_exclusive = assign_to_recoobj(n_tracks, track_to_gp_exclusive_map, used_gps)
        cluster_to_gp_exclusive = assign_to_recoobj(n_clusters, cluster_to_gp_exclusive_map, used_gps)

        # all genparticles must be assigned to some track or cluster
        if not np.all(used_gps == 1):
            for idx in np.where(used_gps == 0)[0]:
                print(
                    "ERROR: iev={} genparticle idx={}, PID={}, pt={:.2f} not assigned to any track or cluster".format(
                        iev,
                        idx,
                        gpdata_cleaned.gen_features["PDG"][idx],
                        gpdata_cleaned.gen_features["pt"][idx],
                    )
                )
        assert np.all(used_gps == 1)

        used_rps = np.zeros(n_rps, dtype=np.int64)
        track_to_rp_all = assign_to_recoobj(n_tracks, track_to_rp, used_rps)
        cluster_to_rp_all = assign_to_recoobj(n_clusters, cluster_to_rp, used_rps)
        # all reco particles must be assigned to some PFElement
        assert np.all(used_rps == 1)

        # For Object Condensation, we need consistent truth properties across all detector elements
        # that belong to the same particle_number.
        # We derive the "standardized" truth properties once per genparticle,
        # respecting the forcing logic (tracks=charged, clusters=neutral) so that
        # hits, tracks, and clusters all agree on the same identity for a given particle.
        gps_canonical = get_feature_matrix(gpdata_cleaned.gen_features, particle_feature_order)
        gp_charge_flip = np.zeros(n_gps, dtype=bool)
        for igp in range(n_gps):
            # Determine the "forced" PID based on where this particle is represented
            gps_canonical[igp, 0], gp_charge_flip[igp] = represented_pid(
                gps_canonical[igp, 0], gps_canonical[igp, 1], gp_to_obj[igp, 0] != -1, gp_to_obj[igp, 1] != -1
            )

        PN_IDX = particle_feature_order.index("particle_number")

        # 1. Fill Tracks
        gps_track = np.zeros((n_tracks, gps_canonical.shape[1]), dtype=np.float32)
        # Exclusive matching takes priority for both properties and PN
        mask_track_exclusive = track_to_gp_exclusive != -1
        gps_track[mask_track_exclusive] = gps_canonical[track_to_gp_exclusive[mask_track_exclusive]]

        # Inclusive matching only fills PN for elements that aren't already representatives
        mask_track_inclusive_only = (track_to_gp_inclusive != -1) & (~mask_track_exclusive)
        gps_track[mask_track_inclusive_only, PN_IDX] = gps_canonical[track_to_gp_inclusive[mask_track_inclusive_only], PN_IDX]

        # 2. Fill Clusters
        gps_cluster = np.zeros((n_clusters, gps_canonical.shape[1]), dtype=np.float32)
        # Exclusive matching takes priority
        mask_cluster_exclusive = cluster_to_gp_exclusive != -1
        gps_cluster[mask_cluster_exclusive] = gps_canonical[cluster_to_gp_exclusive[mask_cluster_exclusive]]
        gps_cluster[:, 1] = 0  # Ensure charge is 0 for clusters

        # Inclusive matching only fills PN for non-representatives
        mask_cluster_inclusive_only = (cluster_to_gp_inclusive != -1) & (~mask_cluster_exclusive)
        gps_cluster[mask_cluster_inclusive_only, PN_IDX] = gps_canonical[cluster_to_gp_inclusive[mask_cluster_inclusive_only], PN_IDX]

        rps_track = get_particle_feature_matrix(track_to_rp_all, reco_features, particle_feature_order)
        rps_track[:, 0] = np.array([map_neutral_to_charged(map_pdgid_to_candid(p, c)) for p, c in zip(rps_track[:, 0], rps_track[:, 1])])
        rps_cluster = get_particle_feature_matrix(cluster_to_rp_all, reco_features, particle_feature_order)
        rps_cluster[:, 0] = np.array([map_charged_to_neutral(map_pdgid_to_candid(p, c)) for p, c in zip(rps_cluster[:, 0], rps_cluster[:, 1])])
        rps_cluster[:, 1] = 0

        # all initial gen/reco particle energy must be reconstructable
        # This check uses the EXCLUSIVE mappings for tracks/clusters to ensure no double counting
        assert abs(np.sum(gps_track[:, 6]) + np.sum(gps_cluster[:, 6]) - np.sum(gpdata_cleaned.gen_features["energy"])) < 1e-2

        assert abs(np.sum(rps_track[:, 6]) + np.sum(rps_cluster[:, 6]) - np.sum(reco_features["energy"])) < 1e-2

        # we don't want to try to reconstruct charged particles from primary clusters, make sure the charge is 0
        assert np.all(gps_cluster[:, 1] == 0)
        assert np.all(rps_cluster[:, 1] == 0)

        X_track = get_feature_matrix(gpdata_cleaned.track_features, detector_cfg.track_feature_names())
        X_cluster = get_feature_matrix(gpdata_cleaned.cluster_features, cluster_feature_order)
        X_hit = get_feature_matrix(gpdata_cleaned.hit_features, hit_feature_order)

        mask_tracker = np.asarray(gpdata_cleaned.hit_features["subdetector"]) == 3
        mask_calo = ~mask_tracker
        # The full-view hit labels were built on gpdata; the PF cleaning must not reorder hits.
        assert np.array_equal(mask_tracker, np.asarray(gpdata.truth.is_tracker_hit))
        assert len(full_targets["ylabel_hit_tracker"]) == mask_tracker.sum()
        assert len(full_targets["ylabel_hit_calo"]) == mask_calo.sum()
        assert len(full_targets["ylabel_track"]) == n_tracks and len(full_targets["ylabel_cluster"]) == n_clusters

        X_hit_tracker = X_hit[mask_tracker]
        X_hit_calo = X_hit[mask_calo]

        ytarget_track = gps_track
        ytarget_cluster = gps_cluster

        # rows whose target changed charge to fit its element; rows without a target are False
        def charge_flip(element_to_gp):
            flip = np.zeros(len(element_to_gp), dtype=bool)
            flip[element_to_gp != -1] = gp_charge_flip[element_to_gp[element_to_gp != -1]]
            return flip

        ycand_track = rps_track
        ycand_cluster = rps_cluster

        sanitize(X_track)
        sanitize(X_cluster)
        sanitize(X_hit_tracker)
        sanitize(X_hit_calo)
        sanitize(ytarget_track)
        sanitize(ytarget_cluster)
        sanitize(ycand_track)
        sanitize(ycand_cluster)

        target_jets = _assign_target_jets(ytarget_track, ytarget_cluster)

        this_ev: EventRecord = {
            # if we want to train on clusters
            "X_track": X_track,
            "X_cluster": X_cluster,
            "ytarget_track": ytarget_track,
            "ytarget_cluster": ytarget_cluster,
            # raw hits; their targets are in the full view (full_targets)
            "X_hit_tracker": X_hit_tracker,
            "X_hit_calo": X_hit_calo,
            # these are used for validation only
            "ycand_track": ycand_track,
            "ycand_cluster": ycand_cluster,
            "genmet": float(met_st1[iev]),
            "genjet": get_feature_matrix(genjets_st1[iev], ["pt", "eta", "phi", "energy"]),
            "targetjet": get_feature_matrix(target_jets, ["pt", "eta", "phi", "energy"]),
            "ytarget_track_charge_flip": charge_flip(track_to_gp_exclusive),
            "ytarget_cluster_charge_flip": charge_flip(cluster_to_gp_exclusive),
        }
        this_ev.update(full_targets)
        ret.append((iev, this_ev))

        if detector == "ild":
            this_ev.update(
                **ild_provenance,
                metadata_event_index=iev,
                metadata_premerge_energy=premerge_energy,
                metadata_premerge_particles=premerge_particles,
                metadata_retained_particles=n_gps,
                metadata_target_energy=float(np.sum(ytarget_track[:, 6]) + np.sum(ytarget_cluster[:, 6])),
            )

    fi.close()
    return ret


def parse_args() -> Any:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, help="Input file ROOT file", required=True)
    parser.add_argument("--outpath", type=str, default="raw", help="output path")
    parser.add_argument(
        "--detector",
        type=str,
        default="clic",
        choices=list(EDM4HEP.DETECTORS.keys()),
        help=f"detector scenario from mlpf/conf.py ({', '.join(EDM4HEP.DETECTORS.keys())})",
    )
    parser.add_argument(
        "--idea-track-source",
        choices=["fitted", "truth_seeded"],
        default="fitted",
        help="IDEA track inputs; proxy tracks require explicit legacy mode",
    )
    parser.add_argument("--first-event", type=int, default=0, help="first event to process")
    parser.add_argument("--num-events", type=int, default=-1, help="number of events to process")

    args = parser.parse_args()
    return args


def process(args: Any) -> None:
    os.makedirs(args.outpath, exist_ok=True)

    if os.path.isdir(args.input) is True:
        print("Will process all files in " + args.input)

        flist = glob.glob(args.input + "/*.root")
        for infile in flist:
            outfile = os.path.join(args.outpath, os.path.basename(infile).split(".")[0] + ".parquet")
            process_one_file(infile, outfile, args.detector, args.first_event, args.num_events, getattr(args, "idea_track_source", "fitted"))
    else:
        infile = args.input
        outfile = os.path.join(args.outpath, os.path.basename(infile).split(".")[0] + ".parquet")
        process_one_file(infile, outfile, args.detector, args.first_event, args.num_events, getattr(args, "idea_track_source", "fitted"))


if __name__ == "__main__":
    args = parse_args()
    process(args)
