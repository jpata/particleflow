# Hits

Hit datasets use tracker and calorimeter measurements as input elements and require dedicated model recipes. The hits are two of the four element kinds of the [general datasets](full.md) (`*_full`), which also store tracks and clusters. They are research workflows with substantially larger events than [tracks and clusters](track-cluster.md); see the [event sizes](full.md#event-sizes).

![Raw detector hits from CLD ttbar event 0.](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/cld/event_0_hits.png)

This example shows [CLD](cld-hits.md) event 0 in the transverse plane.
The detector pages use matching input and particle views; the
[event gallery](event-displays.md) provides overlays and reusable assets.

## Choose a detector and physics sample

| Detector or dataset family | Physics samples | Details |
|---|---|---|
| [CLD, 365 GeV](cld-hits.md) | Top pairs, fully hadronic WW, inclusive qq; Z→qq and Z→tautau at 91 GeV | HEPTv2 set recipes |
| [CLICdet, 380 GeV](clic-hits.md) | Top pairs, fully hadronic WW, inclusive qq; Z→qq and Z→tautau at 91 GeV | HEPTv2 set recipe |
| [ColliderML Release 1](colliderml-hits.md) | Top pairs without pileup and with approximately 200 pileup interactions | No-pileup recipes; pileup-200 builder only |
| [IDEA, ILD@FCC-ee, MAIA](full.md#detector-specifics) | Same samples as their track/cluster datasets (MAIA: top pairs) | Hit recipes; IDEA and ILD produced, MAIA builder only |

Open the detector page for exact dataset names, schema versions, and recipe coverage. Public availability is recorded in the [catalog](catalog.md#published-availability).

The production and representation comparison below applies to **CLD and CLIC**. ColliderML uses its own converter and builders.

## CLD and CLIC representation

| Property | Track/cluster (`*_pf`) | General with hits (`*_full`) |
|---|---|---|
| Input elements | Reconstructed tracks and calorimeter clusters | Tracks, clusters, tracker hits and calorimeter hits (selected with `full_elements`) |
| TFDS task | `pixi run tfds` | `pixi run tfds_full` ([general dataset](full.md)) |
| CLD model | `pyg-cld-v1` | `pyg-cld-hits-heptv2-set-v1` |
| CLIC model | `pyg-clic-v1` | `pyg-clic-hits-heptv2-set-v1` |
| Baseline candidates | Stored in `ycand` | `ycand` is a zero-filled placeholder |
| Operational status | Supported default | Research workflow |

Both representations are derived from the same validated Key4HEP Parquet files. The hit builder combines tracker and calorimeter hits into the input array `X`. The feature metadata identifies each element's type and geometry, and `ytarget` contains the corresponding particle target for each input row. Generator missing momentum and generator/target jets remain event-level fields.

## CLD and CLIC production and validation

Follow [shared Key4HEP production](key4hep.md) through strict Parquet validation, then build the hit representation:

```bash
PROD=cld pixi run tfds_full
```

Verify the exact TFDS name, configuration, and version. For example, after producing CLD `ttbar` configuration 1:

```bash
uv run python - <<'PY'
import tensorflow_datasets as tfds

builder = tfds.builder(
    "cld_edm_ttbar_full/1:1.0.0",
    data_dir="/path/to/cld-workspace/tfds",
)
event = builder.as_data_source(split="train")[0]
for kind in ("track", "cluster", "hit_tracker", "hit_calo"):
    print(kind, event[f"X_{kind}"].shape, event[f"ylabel_{kind}"].shape)
print("targets", event["ytarget_particles"].shape)
PY
```

Success requires the same number of input and label rows for every element kind. The hit-geometry and hit-representation gates in the Parquet validation report establish the corresponding detector relationships.

## Resource expectations

Hit events contain many more elements than track/cluster events. This increases TFDS size, data-loading pressure, attention memory, padding waste, and training time. Hardware requirements therefore depend on the event-size distribution and model settings.

Before a large run:

1. inspect element-count distributions from representative Parquet files;
2. build and decode one TFDS configuration;
3. run a short training with the dedicated hit recipe;
4. measure peak host and accelerator memory;
5. scale workers, open-reader limits, padding, and batch size from that measurement.

Start with the smaller `gpu_batch_multiplier` values in the checked-in hit recipe for the matching detector, then tune them from measured memory use.
