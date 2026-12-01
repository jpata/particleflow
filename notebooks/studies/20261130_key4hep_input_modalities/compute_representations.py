"""Extract the learned per-particle representations of the nine final checkpoints on the same test events (run once).

Each model reads the same full-view test events (`<det>_edm_<proc>_full`, split 1, version 1.0.0) with its own
input selection, as in the test step of training. Two representations are recorded per target particle:

- encoder: the backbone output (the memory the set decoder attends to, 256 values per element), averaged over
  the elements owned by the particle (`ylabel` particle_number). Defined when the particle owns at least one
  selected element.
- decoder: the final set-decoder slot after the output norm (the vector the presence, PID and momentum heads
  read), for the slot matched to the particle. Slots are matched to the model's own target set with the
  validation matching of `mlpf.model.validation_metrics` (Hungarian on the ΔR/log-pT cost, accepted if ΔR < 0.1
  and relative pT error < 0.5).

Particles are identified across models by particle_number, so the three input selections can be compared on the
same particles. The table covers every particle that owns a tracker hit, calorimeter hit, track or cluster (the
union of the three selections). Truth columns come from `ytarget_particles` before any relabelling.

Output: inputs/representations/<detector>.npz with float16 embeddings and per-particle columns, and
inputs/representations/provenance.json.
"""

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

STUDY = Path(__file__).resolve().parent
DETECTORS = ("cld", "clic", "ild")
MODALITIES = ("hits", "track_calohit", "track_cluster")
PROCESSES = ("ttbar", "qq", "ww_fullhad")
SPLIT, VERSION = "1", "1.0.0"
# ParticleFeatures and LABEL_FEATURES columns
CLS, CHARGE, PT, ETA, SIN_PHI, COS_PHI, ENERGY, GENERATOR_STATUS, PN = 0, 1, 2, 3, 4, 5, 6, 8, 13
LABEL_PN = 0


def load_model(run_dir, device):
    from mlpf.model.mlpf import MLPF

    config = pickle.load(open(run_dir / "model_kwargs.pkl", "rb"))
    model = MLPF(config)
    checkpoint = torch.load(run_dir / "checkpoints" / "checkpoint-100000.pth", map_location="cpu", weights_only=False)
    # The task-loss weighter buffers are training state, not model weights.
    state = {k: v for k, v in checkpoint["model_state_dict"].items() if not k.startswith("task_loss_weighter.")}
    model.load_state_dict(state, strict=True)
    return config, model.to(device).eval()


class Capture:
    """Record the set-decoder memory and the normalized slots of the final decoder layer."""

    def __init__(self, model):
        decoder = model.set_decoder
        self.memory = None
        self.slots = None
        decoder.register_forward_pre_hook(self._memory)
        original = decoder._predict

        def predict(slots, *args, **kwargs):
            # Called once per decoder layer when auxiliary losses are enabled; the last call is the final layer.
            self.slots = decoder.output_norm(slots)
            return original(slots, *args, **kwargs)

        decoder._predict = predict

    def _memory(self, module, args):
        self.memory = args[0]


def match(targets, predictions):
    """Validation matching: returns, for each target row, the matched prediction index or -1."""
    from mlpf.model.validation_metrics import MATCH_DR, MATCH_REL_PT, _matching_cost, _pairwise_geometry

    result = np.full(len(targets["pt"]), -1, dtype=np.int64)
    if not len(targets["pt"]) or not len(predictions["pt"]):
        return result
    _, _, delta_r, log_pt_ratio, relative_pt = _pairwise_geometry(targets, predictions)
    rows, cols = linear_sum_assignment(_matching_cost(delta_r, log_pt_ratio).numpy())
    accepted = (delta_r[rows, cols] < MATCH_DR) & (relative_pt[rows, cols] < MATCH_REL_PT)
    result[cols[accepted.numpy()]] = rows[accepted.numpy()]
    return result


def collection(values):
    from mlpf.model.validation_metrics import _clean_kinematics

    return _clean_kinematics(values, torch.ones(len(values["pt"]), dtype=torch.bool))


def run_model(model, capture, source, index, device):
    from mlpf.model.PFDataset import Collater

    example = source[index]
    batch = Collater(["X", "ytarget_set", "ylabel"], ["genmet", "source_id"])([example]).to(device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ypred = model.predict_particles(batch.X, batch.mask, source_id=batch.source_id)
    mask = batch.mask[0]
    memory = capture.memory[0][mask].float()
    owners = batch.ylabel[0][mask][:, LABEL_PN].long()
    # Mean encoder output over the elements each particle owns (owner 0 is noise or an unlabelled element).
    keep = owners > 0
    unique, inverse = torch.unique(owners[keep], return_inverse=True)
    pooled = torch.zeros(len(unique), memory.shape[1], device=device).index_add_(0, inverse, memory[keep])
    pooled /= torch.bincount(inverse, minlength=len(unique))[:, None]
    encoder = dict(zip(unique.tolist(), pooled.cpu().numpy().astype(np.float16)))
    n_elements = dict(zip(unique.tolist(), torch.bincount(inverse).tolist()))

    target_rows = batch.ytarget_set[0][batch.target_mask[0]].float().cpu()
    targets = collection({"cls_id": target_rows[:, CLS].long(), "pt": torch.exp(target_rows[:, PT]),
                          "eta": target_rows[:, ETA], "sin_phi": target_rows[:, SIN_PHI],
                          "cos_phi": target_rows[:, COS_PHI], "energy": torch.exp(target_rows[:, ENERGY])})
    active = (ypred["cls_id"][0] != 0).cpu()
    predictions = collection({key: ypred[key][0].cpu()[active] for key in ("cls_id", "pt", "eta", "sin_phi", "cos_phi", "energy")})
    slot_index = torch.nonzero(active)[:, 0].numpy()
    matched = match(targets, predictions)
    slots = capture.slots[0].float().cpu().numpy().astype(np.float16)
    decoder = {}
    for row, prediction in enumerate(matched):
        pn = int(target_rows[row, PN])
        decoder[pn] = {"target_cls": int(target_rows[row, CLS]),
                       "pred_cls": int(predictions["cls_id"][prediction]) if prediction >= 0 else -1,
                       "slot": slots[slot_index[prediction]] if prediction >= 0 else None}
    return encoder, n_elements, decoder, int(active.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="results/experiments/key4hep_full_inputs_100k")
    parser.add_argument("tfds_root", type=Path, help="Directory with <detector>/<dataset>/<split>/<version> TFDS builders")
    parser.add_argument("code", type=Path, help="particleflow checkout at the training revision (120d94f6)")
    parser.add_argument("--events-per-process", type=int, default=150)
    args = parser.parse_args()
    sys.path.insert(0, str(args.code))
    from mlpf.model.PFDataset import PFDataset

    device = "cuda"
    runs = json.loads((STUDY / "inputs" / "runs.json").read_text())
    out = STUDY / "inputs" / "representations"
    out.mkdir(exist_ok=True)
    provenance = {"description": __doc__, "events_per_process": args.events_per_process, "split": SPLIT,
                  "version": VERSION, "tfds_split": "test", "checkpoint": "checkpoint-100000.pth", "runs": {}}
    for detector in DETECTORS:
        per_modality = {}
        for modality in MODALITIES:
            key = f"{detector}_{modality}"
            run_dir = args.source / runs[key]["run_id"]
            config, model = load_model(run_dir, device)
            capture = Capture(model)
            checksum = hashlib.sha256((run_dir / "checkpoints" / "checkpoint-100000.pth").read_bytes()).hexdigest()
            provenance["runs"][key] = {"run_id": runs[key]["run_id"], "checkpoint_sha256": checksum,
                                       "full_elements": list(config.full_elements)}
            events = []
            for process in PROCESSES:
                source = PFDataset(str(args.tfds_root / detector), f"{detector}_edm_{process}_full/{SPLIT}:{VERSION}", "test",
                                   pad_to_multiple=config.pad_to_multiple_elements, feature_dim=config.input_dim,
                                   build_target_set=True, full_elements=config.full_elements).ds
                for index in range(min(args.events_per_process, len(source))):
                    events.append((process, index, *run_model(model, capture, source, index, device)))
            per_modality[modality] = events
            print(f"{key}: {len(events)} events", flush=True)
            del model
            torch.cuda.empty_cache()

        # Truth particles come from the raw full-view example, read once without materialization.
        import tensorflow_datasets as tfds

        columns = {name: [] for name in ("process", "event", "particle_number", "true_cls", "true_charge", "true_pt",
                                         "true_eta", "true_phi", "true_energy", "generator_status")}
        for modality in MODALITIES:
            for name in ("owned", "n_elements", "target_cls", "matched", "pred_cls"):
                columns[f"{modality}/{name}"] = []
        embeddings = {f"{modality}/{kind}": [] for modality in MODALITIES for kind in ("encoder", "decoder")}
        zero = np.zeros(256, dtype=np.float16)
        raw = {process: tfds.builder_from_directory(str(args.tfds_root / detector / f"{detector}_edm_{process}_full" / SPLIT / VERSION))
               .as_data_source("test") for process in PROCESSES}
        for event_id, records in enumerate(zip(*(per_modality[m] for m in MODALITIES))):
            process, index = records[0][:2]
            assert all(r[0] == process and r[1] == index for r in records)
            particles = np.asarray(raw[process][index]["ytarget_particles"], dtype=np.float64)
            union = set().union(*(set(r[2]) for r in records))
            for row in particles:
                pn = int(row[PN])
                if pn not in union:
                    continue
                columns["process"].append(PROCESSES.index(process))
                columns["event"].append(event_id)
                columns["particle_number"].append(pn)
                for name, col in (("true_cls", CLS), ("true_charge", CHARGE), ("true_pt", PT), ("true_eta", ETA), ("true_energy", ENERGY),
                                  ("generator_status", GENERATOR_STATUS)):
                    columns[name].append(row[col])
                columns["true_phi"].append(np.arctan2(row[SIN_PHI], row[COS_PHI]))
                for modality, (_, _, encoder, n_elements, decoder, _) in zip(MODALITIES, records):
                    owned = pn in encoder
                    slot = decoder.get(pn)
                    columns[f"{modality}/owned"].append(owned)
                    columns[f"{modality}/n_elements"].append(n_elements.get(pn, 0))
                    columns[f"{modality}/target_cls"].append(slot["target_cls"] if slot else 0)
                    columns[f"{modality}/matched"].append(bool(slot and slot["slot"] is not None))
                    columns[f"{modality}/pred_cls"].append(slot["pred_cls"] if slot else -1)
                    embeddings[f"{modality}/encoder"].append(encoder.get(pn, zero))
                    embeddings[f"{modality}/decoder"].append(slot["slot"] if slot and slot["slot"] is not None else zero)
        arrays = {name: np.asarray(values) for name, values in columns.items()}
        arrays.update({name: np.stack(values) for name, values in embeddings.items()})
        arrays["events_active_slots"] = np.asarray([[r[5] for r in records] for records in zip(*(per_modality[m] for m in MODALITIES))])
        np.savez_compressed(out / f"{detector}.npz", **arrays)
        print(f"{detector}: {len(arrays['event'])} particles in {event_id + 1} events", flush=True)
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
