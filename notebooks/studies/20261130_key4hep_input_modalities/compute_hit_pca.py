"""Project the final backbone representations of event inputs onto three PCs."""

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from collect_inputs import write_checksums
from compute_representations import SPLIT, STUDY, VERSION, load_model

DETECTORS = ("cld", "clic", "ild", "idea")
CHECKPOINT = "checkpoint-100000.pth"
ELEMENTS = {"hits": ("hit_tracker", "hit_calo"), "track_calohit": ("track", "hit_calo"),
            "track_cluster": ("track", "cluster")}
ARCHIVES = {"hits": "hit_pca", "track_calohit": "track_calohit_pca", "track_cluster": "track_cluster_pca"}
LABELS = {"hit_tracker": "tracker hits", "hit_calo": "calorimeter hits", "track": "tracks", "cluster": "clusters"}


def project_embeddings(embedding):
    centered = embedding.astype(np.float64)
    centered -= centered.mean(axis=0)
    covariance = centered.T @ centered / (len(centered) - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    components = eigenvectors[:, -3:][:, ::-1].copy()
    # Give each component a deterministic sign using its largest absolute loading.
    largest = np.abs(components).argmax(axis=0)
    components *= np.sign(components[largest, np.arange(components.shape[1])])
    return (centered @ components).astype(np.float32), eigenvalues[-3:][::-1] / eigenvalues.sum()


def track_paths(tracks, features, radius, endcap_z):
    """From the stored IP state to the first calorimeter boundary or one turn."""
    phi = np.arctan2(tracks[:, features.index("sin_phi")], tracks[:, features.index("cos_phi")])
    d0, z0, tan_lambda, omega = (tracks[:, features.index(name)] for name in ("D0", "Z0", "tanLambda", "omega"))
    if np.any((np.abs(d0) >= radius) | (np.abs(z0) >= endcap_z)):
        raise ValueError("A track perigee lies outside the calorimeter envelope")

    # The full-view inputs use the EDM4hep perigee (-D0 sin phi, D0 cos phi, Z0).
    # In the axial field the tangent turns by -omega per mm of transverse arc.
    # As in calo_entry.py, r² = D0² + (1 - omega D0) * chord².
    bend = np.abs(omega)
    stretch = 1 - omega * d0
    with np.errstate(divide="ignore", invalid="ignore"):
        chord = np.sqrt((radius**2 - d0**2) / np.where(stretch > 0, stretch, np.nan))
        half_bend = bend * chord / 2
        curved_arc = 2 * np.arcsin(np.minimum(half_bend, 1)) / bend
        barrel = np.where(half_bend <= 1, np.where(bend > 0, curved_arc, chord), np.inf)
        endcap = np.where(tan_lambda != 0, (np.sign(tan_lambda) * endcap_z - z0) / tan_lambda, np.inf)
        turn = 2 * np.pi / bend
    surface = np.minimum(barrel, endcap)
    arc = np.minimum(surface, turn)[:, None] * np.linspace(0, 1, 120)
    half_bend = omega[:, None] * arc / 2
    displacement = arc * np.sinc(half_bend / np.pi)
    phi = phi[:, None]
    x = -d0[:, None] * np.sin(phi) + displacement * np.cos(phi - half_bend)
    y = d0[:, None] * np.cos(phi) + displacement * np.sin(phi - half_bend)
    z = z0[:, None] + arc * tan_lambda[:, None]
    return np.stack((x, y, z), axis=-1).astype(np.float32), surface <= turn


def extract_events(run, dataset, indices, device, detector, modality):
    from mlpf.model.PFDataset import PFDataset

    config, model = load_model(run, device)
    if tuple(config.full_elements) != ELEMENTS[modality]:
        raise ValueError(f"Unexpected input selection in {run.name}")
    source = PFDataset(
        str(dataset.parent), f"{dataset.name}/{SPLIT}:{VERSION}", "test",
        pad_to_multiple=config.pad_to_multiple_elements, feature_dim=config.input_dim,
        build_target_set=True, full_elements=config.full_elements,
    ).ds
    for index in indices:
        yield extract(model, source[index], f"{dataset.name} event {index}", device, detector, modality)


def extract(model, example, event_name, device, detector, modality):
    from mlpf.conf import EDM4HEP
    from mlpf.data.key4hep.idea_tracks import TRACK_PT_PER_TESLA_MM
    from mlpf.model.PFDataset import Collater

    selection = ELEMENTS[modality]
    batch = Collater(["X"], ["source_id"])([example]).to(device)
    precision = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    with torch.inference_mode(), precision:
        embedding = model.encode_backbone(batch.X, batch.mask, source_id=batch.source_id)
        mask = batch.mask[0]
        embedding = embedding[0, mask].float().cpu().numpy()
        elements = batch.X[0, mask].cpu().numpy()
    schema = EDM4HEP.ClusterFeatures if selection[1] == "cluster" else EDM4HEP.HitFeatures
    features = schema.get_names()
    position_mm = elements[:, [features.index(f"position.{axis}") for axis in "xyz"]]
    kind = elements[:, features.index("elemtype")].astype(np.uint8)
    geometry = {}
    if selection[0] == "track":
        entry = model.track_calo_entry
        if entry is None or entry.mode != "helix":
            raise ValueError(f"{event_name} needs a fitted-helix calorimeter entry")
        tracks = elements[kind == 1].astype(np.float64)
        track_features = EDM4HEP.TrackFeatures.get_names()
        field = EDM4HEP.DETECTORS[detector].b_field

        # omega already includes the field used to reconstruct these tracks.
        pt = tracks[:, track_features.index("pt")]
        omega = tracks[:, track_features.index("omega")]
        np.testing.assert_allclose(pt * np.abs(omega), TRACK_PT_PER_TESLA_MM * abs(field), rtol=2e-6)
        paths, reaches_calo = track_paths(tracks, track_features, entry.radius, entry.endcap_z)
        if not np.isfinite(paths).all():
            raise ValueError(f"Nonfinite helix coordinates for {event_name}")
        position_mm[kind == 1] = paths[:, 0]
        geometry = {
            "track_paths_mm": paths, "track_reaches_calo": reaches_calo, "magnetic_field_tesla": field,
            "calo_radius_mm": entry.radius, "calo_endcap_z_mm": entry.endcap_z,
        }
    if not (np.isfinite(embedding).all() and np.isfinite(position_mm).all() and set(kind) == {1, 2}):
        raise ValueError(f"Invalid input data for {event_name}")
    with threadpool_limits(limits=1, user_api="blas"):
        scores, explained_variance = project_embeddings(embedding)
    return {
        "position_mm": position_mm, "kind": kind, "scores": scores,
        "explained_variance": explained_variance, "embedding_width": embedding.shape[1], **geometry,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="results/experiments/key4hep_full_inputs_100k")
    parser.add_argument("tfds_root", type=Path, help="Directory holding the full-view test samples")
    parser.add_argument("code", type=Path, help="Particleflow checkout at revision 120d94f6")
    parser.add_argument("--event-index", type=int, default=0, help="Zero-based index in each detector's ttbar test set")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--modality", choices=ELEMENTS, default="hits")
    args = parser.parse_args()
    if args.event_index < 0:
        parser.error("--event-index must be nonnegative")
    sys.path.insert(0, str(args.code.resolve()))
    device = torch.device(args.device)
    torch.set_num_threads(4)
    inputs = STUDY / "inputs"
    runs = json.loads((inputs / "runs.json").read_text())
    idea = json.loads((inputs / "idea" / "runs.json").read_text())
    out = inputs / ARCHIVES[args.modality]
    out.mkdir(exist_ok=True)
    provenance = {
        "checkpoint": CHECKPOINT, "model_revision": "120d94f6", "device": args.device,
        "precision": "bf16 autocast" if device.type == "cuda" else "float32",
        "split": SPLIT, "version": VERSION, "tfds_split": "test", "full_elements": ELEMENTS[args.modality], "runs": {},
    }
    for detector in DETECTORS:
        run_id = (idea[args.modality] if detector == "idea" else runs[f"{detector}_{args.modality}"])["run_id"]
        run = args.source / run_id
        dataset = args.tfds_root / detector / f"{detector}_edm_ttbar_full"
        data, = extract_events(run, dataset, [args.event_index], device, detector, args.modality)
        np.savez_compressed(out / f"{detector}.npz", **data)
        provenance["runs"][detector] = {
            "run_id": run_id, "dataset": dataset.name, "event_index": args.event_index,
            "checkpoint_sha256": hashlib.sha256((run / "checkpoints" / CHECKPOINT).read_bytes()).hexdigest(),
        }
        counts = np.bincount(data["kind"], minlength=3)
        first, second = (LABELS[kind] for kind in ELEMENTS[args.modality])
        print(f"{detector}: {counts[1]:,} {first} + {counts[2]:,} {second}, "
              f"PC1–3 explain {data['explained_variance'].sum():.1%}", flush=True)
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    write_checksums(out)


if __name__ == "__main__":
    main()
