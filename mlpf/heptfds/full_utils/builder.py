"""Common ArrayRecord builder for the full reconstruction view."""

import inspect
import os

import numpy as np
import tensorflow_datasets as tfds

from mlpf.data.full_targets import (
    ACCOUNTING_FEATURES,
    ELEMENT_KINDS,
    INSTANCE_FEATURES,
    LABEL_FEATURES,
    ORIGIN_NAMES,
)
from mlpf.heptfds.edm4hep_utils.utils_idea import CANDIDATE_SOURCE as IDEA_CANDIDATE_SOURCE
from mlpf.heptfds.edm4hep_utils.utils_pf import Y_FEATURES as CANDIDATE_FEATURES

from . import CANDIDATE_FULL_VERSION
from .utils import (
    CLASS_LABELS,
    OPTIONAL_EVENT_FIELDS,
    Y_FEATURES,
    generate_examples,
    split_files,
    x_features,
)


class FullBuilder(tfds.core.GeneratorBasedBuilder, skip_registration=True):
    VERSION = tfds.core.Version(os.environ.get("TFDS_VERSION", "1.0.0"))
    RELEASE_NOTES = {
        "1.1.0": "Expanded Key4hep v1.4.0 samples with paired direct track/cluster and full TFDS output.",
        "1.0.0": "Tracks, clusters, tracker and calorimeter hits with one cluster-independent target table and "
        "per-element particle, instance and origin labels. Replaces the *_hits and *_track_calo views.",
    }
    MANUAL_DOWNLOAD_INSTRUCTIONS = """
    Convert source data with the current key4hep postprocessor. Place event-disjoint
    Parquet of one physics sample directly in manual_dir (sorted file split 90/10),
    or in train/ and test/. Use config 10 for small samples.
    """
    BUILDER_CONFIGS = [tfds.core.BuilderConfig(name=str(i)) for i in range(1, 11)]
    DETECTOR = None
    PROCESS = None
    CMS_ENERGY_GEV = None
    DESCRIPTION = None
    EVENT_CANDIDATES = False

    @tfds.core.utils.classproperty
    @classmethod
    def code_path(cls):
        # The stock lookup imports importlib_resources for builders loaded as a package, which older images lack.
        return tfds.core.Path(inspect.getfile(cls))

    def __init__(self, *args, **kwargs):
        kwargs["file_format"] = tfds.core.FileFormat.ARRAY_RECORD
        super().__init__(*args, **kwargs)

    def _info(self):
        features = {}
        x_names = x_features(self.DETECTOR)
        for kind in ELEMENT_KINDS:
            features[f"X_{kind}"] = tfds.features.Tensor(shape=(None, len(x_names[kind])), dtype=np.float32)
            features[f"ylabel_{kind}"] = tfds.features.Tensor(shape=(None, len(LABEL_FEATURES)), dtype=np.float32)
        features.update(
            {
                "ytarget_particles": tfds.features.Tensor(shape=(None, len(Y_FEATURES)), dtype=np.float32),
                "target_instances": tfds.features.Tensor(shape=(None, len(INSTANCE_FEATURES)), dtype=np.float32),
                "energy_accounting": tfds.features.Tensor(shape=(len(ACCOUNTING_FEATURES),), dtype=np.float32),
                "genmet": tfds.features.Scalar(dtype=np.float32),
                "genjets": tfds.features.Tensor(shape=(None, 4), dtype=np.float32),
                "targetjets": tfds.features.Tensor(shape=(None, 4), dtype=np.float32),
            }
        )
        for name in OPTIONAL_EVENT_FIELDS.get(self.DETECTOR, ()):
            if name == "genmet_withpu":
                features[name] = tfds.features.Scalar(dtype=np.float32)
            else:
                features[name.replace("genjet_", "genjets_")] = tfds.features.Tensor(shape=(None, 4), dtype=np.float32)
        candidate_metadata = {}
        if self.EVENT_CANDIDATES:
            features["event_id"] = tfds.features.Scalar(dtype=np.int64)
            features["ycand"] = tfds.features.Tensor(shape=(None, len(Y_FEATURES)), dtype=np.float32)
        elif self.has_candidates:
            features["ycand"] = tfds.features.Tensor(shape=(None, len(CANDIDATE_FEATURES)), dtype=np.float32)
            candidate_metadata = {
                "ycand_features": CANDIDATE_FEATURES,
                "ycand_class_labels": CLASS_LABELS,
                "ycand_element_order": ["track", "cluster"],
                "candidate_source": IDEA_CANDIDATE_SOURCE if self.DETECTOR == "idea" else "pandora",
            }
        energy = f" at {self.CMS_ENERGY_GEV} GeV" if self.CMS_ENERGY_GEV is not None else ""
        energy_metadata = {"cms_energy_gev": self.CMS_ENERGY_GEV} if energy else {}
        return tfds.core.DatasetInfo(
            builder=self,
            description=self.DESCRIPTION
            or (
                f"{self.DETECTOR} {self.PROCESS}{energy}: tracks, clusters, tracker hits and calorimeter hits with "
                "cluster-independent particle targets and per-element truth labels."
            ),
            features=tfds.features.FeaturesDict(features),
            homepage="https://github.com/jpata/particleflow",
            metadata=tfds.core.MetadataDict(
                detector=self.DETECTOR,
                sample=self.PROCESS,
                input_type="full",
                element_kinds=list(ELEMENT_KINDS),
                x_features=x_names,
                y_features=Y_FEATURES,
                label_features=LABEL_FEATURES,
                instance_features=INSTANCE_FEATURES,
                accounting_features=ACCOUNTING_FEATURES,
                origin_codes={str(code): name for code, name in ORIGIN_NAMES.items()},
                class_labels=CLASS_LABELS,
                target_assignment="full_v1",
                units={"momentum_energy": "GeV", "position_D0_Z0_radius": "mm", "omega": "1/mm", "time": "ns"},
                **energy_metadata,
                **candidate_metadata,
            ),
        )

    def _split_generators(self, dl_manager):
        return {name: self._generate_examples(files) for name, files in split_files(dl_manager.manual_dir, self.builder_config.name).items()}

    def _generate_examples(self, files):
        yield from generate_examples(
            files, self.DETECTOR, include_candidates=self.has_candidates, event_candidates=self.EVENT_CANDIDATES
        )

    @property
    def has_candidates(self):
        return False


class CandidateFullBuilder(FullBuilder, skip_registration=True):
    VERSION = tfds.core.Version(os.environ.get("TFDS_VERSION", CANDIDATE_FULL_VERSION))
    SUPPORTED_VERSIONS = [tfds.core.Version("1.1.0"), tfds.core.Version("1.0.0")]
    RELEASE_NOTES = {**FullBuilder.RELEASE_NOTES, CANDIDATE_FULL_VERSION: "Include particle-flow candidate rows in track and cluster order."}

    @property
    def has_candidates(self):
        return self.version >= CANDIDATE_FULL_VERSION
