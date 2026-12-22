#!/usr/bin/env python3
import argparse
from pathlib import Path

import yaml


def set_ttbar_only(model_config, dataset_key, sample_name, version, splits):
    sample = {"name": sample_name, "version": version, "splits": splits}
    model_config["train_datasets"] = {"physical": {"batch_size": 1, "samples": [sample]}}
    model_config["validation_datasets"] = {"physical": {"batch_size": 1, "samples": [sample]}}
    model_config["test_datasets"] = [{"name": sample_name, "version": version, "splits": splits}]
    model_config["dataset"] = dataset_key


def recipe_version(model_config, sample_name):
    """Version of the sample in the recipe's training datasets."""
    for group in model_config["train_datasets"].values():
        for sample in group["samples"]:
            if sample["name"] == sample_name:
                return sample["version"]
    raise ValueError(f"The recipe does not train on {sample_name}; pass its version explicitly")


def main():
    parser = argparse.ArgumentParser(description="Restrict CLD/CLIC/IDEA models to locally available ttbar datasets.")
    parser.add_argument("input_spec", type=Path)
    parser.add_argument("output_spec", type=Path)
    parser.add_argument("--hit-version", help="Default: the version in each recipe")
    parser.add_argument("--hit-splits", nargs="+", default=["1"])
    parser.add_argument("--pf-version", help="CLD and CLIC; default: the version in each recipe")
    parser.add_argument("--pf-splits", nargs="+", default=[str(i) for i in range(1, 11)])
    parser.add_argument("--idea-version", help="Default: the version in the recipe")
    parser.add_argument("--idea-splits", nargs="+", default=["1"])
    args = parser.parse_args()

    input_spec = args.input_spec
    output_spec = args.output_spec

    with input_spec.open() as f:
        spec = yaml.safe_load(f)

    local_datasets = {
        "pyg-cld-hits-heptv2-set-v1": ("cld_hits", "cld_edm_ttbar_full", args.hit_version, args.hit_splits),
        "pyg-cld-hits-heptv2-sector-set-v1": ("cld_hits", "cld_edm_ttbar_full", args.hit_version, args.hit_splits),
        "pyg-clic-hits-heptv2-set-v1": ("clic_hits", "clic_edm_ttbar_full", args.hit_version, args.hit_splits),
        "pyg-idea-hits-heptv2-set-v1": ("idea_hits", "idea_edm_ttbar_full", args.hit_version, args.hit_splits),
        "pyg-ild-hits-heptv2-set-v1": ("ild_hits", "ild_edm_ttbar_full", args.hit_version, args.hit_splits),
        "pyg-colliderml-hits-heptv2-set-v1": ("colliderml_hits", "colliderml_ttbar_full", args.hit_version, args.hit_splits),
        "pyg-cld-v1": ("cld", "cld_edm_ttbar_pf", args.pf_version, args.pf_splits),
        "pyg-clic-v1": ("clic", "clic_edm_ttbar_pf", args.pf_version, args.pf_splits),
        "pyg-idea-pipeline-v1": ("idea", "idea_edm_ttbar_pf", args.idea_version, args.idea_splits),
    }
    for model_name, (dataset_key, sample_name, version, splits) in local_datasets.items():
        if model_name in spec["models"]:
            model_config = spec["models"][model_name]
            set_ttbar_only(model_config, dataset_key, sample_name, version or recipe_version(model_config, sample_name), splits)

    output_spec.parent.mkdir(parents=True, exist_ok=True)
    with output_spec.open("w") as f:
        yaml.safe_dump(spec, f, sort_keys=False)


if __name__ == "__main__":
    main()
