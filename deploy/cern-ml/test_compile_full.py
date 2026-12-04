import importlib.util
from pathlib import Path
import tempfile
import unittest

import yaml


@unittest.skipUnless(
    importlib.util.find_spec("kfp"), "requires the pipeline compiler environment"
)
class ResilientCompilerTest(unittest.TestCase):
    def test_eos_labels_are_uniform_and_the_training_quota_is_serial(self):
        from kfp import compiler

        from compile_full import build_full_comparison

        pipeline = build_full_comparison(
            "example.org/cld",
            "NVIDIA-A100-PCIE-40GB",
            dataset_uri="minio://mlpipeline/example/dataset",
            eos_report_root="/eos/example/reports",
            checkpoint_root="/eos/example/checkpoints",
            segments=5,
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "pipeline.yaml"
            compiler.Compiler().compile(pipeline, str(output))
            spec, platform_doc = yaml.safe_load_all(output.read_text())
        platform = platform_doc["platforms"]["kubernetes"]["deploymentSpec"][
            "executors"
        ]
        self.assertTrue(platform)
        for settings in platform.values():
            self.assertEqual(
                settings["podMetadata"]["labels"], {"home": "eos", "mount-eos": "true"}
            )
        tasks = spec["root"]["dag"]["tasks"]
        trainers = {name for name in tasks if name.startswith("train-")}
        self.assertEqual(len(trainers), 15)
        self.assertEqual(
            len(
                [
                    name
                    for name in trainers
                    if not set(tasks[name]["dependentTasks"]).intersection(trainers)
                ]
            ),
            1,
        )
        for name in trainers:
            self.assertEqual(
                int(platform[f"exec-{name}"]["activeDeadlineSeconds"]), 3600
            )


if __name__ == "__main__":
    unittest.main()
