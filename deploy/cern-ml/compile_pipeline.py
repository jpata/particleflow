"""Compile the CLD TFDS smoke pipeline for CERN's Kubeflow Pipelines."""

import argparse
from pathlib import Path

from kfp import compiler, dsl, kubernetes

from compile_full import build_full_comparison

SMOKE = ["python", "/opt/particleflow/deploy/cern-ml/smoke.py"]


def build_pipeline(image: str, gpu_product: str, long_run: bool = False, fixed_run: bool = False):
    @dsl.container_component
    def prepare_cld(dataset: dsl.Output[dsl.Dataset]):
        return dsl.ContainerSpec(
            image=image,
            command=SMOKE,
            args=["prepare", "--dataset-output", dataset.path],
        )

    def configure_tasks(prepare, train):
        prepare.set_cpu_request("1").set_memory_request("2Gi")
        # CERN assigns CPU and RAM from the selected GPU flavor.
        train.set_accelerator_type("nvidia.com/gpu").set_accelerator_limit(1)
        kubernetes.add_node_selector(train, "nvidia.com/gpu.product", gpu_product)
        for task in (prepare, train):
            task.set_caching_options(False)
            task.set_env_variable("HOME", "/tmp")

    def mount_gpu_shm(train):
        kubernetes.empty_dir_mount(train, "dataloader-shm", "/dev/shm", medium="Memory", size_limit="4Gi")

    def training_component(implementation):
        # Preserve the compiled task name across the mutually exclusive variants.
        implementation.__name__ = "train_cld"
        return dsl.container_component(implementation)

    if fixed_run:

        @training_component
        def train_fixed(
            dataset: dsl.Input[dsl.Dataset],
            batch_size: int,
            steps: int,
            validation_interval: int,
            result: dsl.Output[dsl.Artifact],
            validation_plots: dsl.Output[dsl.HTML],
            validation_metrics: dsl.Output[dsl.Metrics],
            final_checkpoint: dsl.Output[dsl.Model],
        ):
            return dsl.ContainerSpec(
                image=image,
                command=["python", "/opt/particleflow/deploy/cern-ml/long_run.py"],
                args=[
                    "--dataset-input",
                    dataset.path,
                    "--batch-size",
                    batch_size,
                    "--steps",
                    steps,
                    "--validation-interval",
                    validation_interval,
                    "--result-output",
                    result.path,
                    "--checkpoint-output",
                    final_checkpoint.path,
                    "--validation-plots-output",
                    validation_plots.path,
                    "--kfp-executor-input",
                    dsl.PIPELINE_TASK_EXECUTOR_INPUT_PLACEHOLDER,
                ],
            )

        @dsl.pipeline(
            name="particleflow-cld-tfds-a100-fixed",
            description="Train the standard CLD recipe for a fixed number of updates on one A100.",
        )
        def fixed_pipeline(batch_size: int = 128, steps: int = 10000, validation_interval: int = 2000):
            prepare = prepare_cld()
            train = train_fixed(
                dataset=prepare.outputs["dataset"],
                batch_size=batch_size,
                steps=steps,
                validation_interval=validation_interval,
            )
            configure_tasks(prepare, train)
            mount_gpu_shm(train)
            kubernetes.set_timeout(train, 3600)

        return fixed_pipeline

    if long_run:

        @training_component
        def train_time_budget(
            dataset: dsl.Input[dsl.Dataset],
            budget_seconds: int,
            result: dsl.Output[dsl.Artifact],
            validation_plots: dsl.Output[dsl.HTML],
            validation_metrics: dsl.Output[dsl.Metrics],
        ):
            return dsl.ContainerSpec(
                image=image,
                command=["python", "/opt/particleflow/deploy/cern-ml/long_run.py"],
                args=[
                    "--dataset-input",
                    dataset.path,
                    "--budget-seconds",
                    budget_seconds,
                    "--result-output",
                    result.path,
                    "--validation-plots-output",
                    validation_plots.path,
                    "--kfp-executor-input",
                    dsl.PIPELINE_TASK_EXECUTOR_INPUT_PLACEHOLDER,
                ],
            )

        @dsl.pipeline(
            name="particleflow-cld-tfds-a100",
            description="Calibrate and train the standard CLD recipe within a single A100 time budget.",
        )
        def a100_pipeline(budget_seconds: int = 1800):
            prepare = prepare_cld()
            train = train_time_budget(dataset=prepare.outputs["dataset"], budget_seconds=budget_seconds)
            configure_tasks(prepare, train)
            mount_gpu_shm(train)

        return a100_pipeline

    @dsl.container_component
    def train_cld(
        dataset: dsl.Input[dsl.Dataset],
        steps: int,
        validation_interval: int,
        result: dsl.Output[dsl.Artifact],
        validation_plots: dsl.Output[dsl.HTML],
        validation_metrics: dsl.Output[dsl.Metrics],
    ):
        return dsl.ContainerSpec(
            image=image,
            command=SMOKE,
            args=[
                "train",
                "--dataset-input",
                dataset.path,
                "--steps",
                steps,
                "--validation-interval",
                validation_interval,
                "--gpus",
                "1",
                "--result-output",
                result.path,
                "--validation-plots-output",
                validation_plots.path,
                "--kfp-executor-input",
                dsl.PIPELINE_TASK_EXECUTOR_INPUT_PLACEHOLDER,
            ],
        )

    @dsl.pipeline(
        name="particleflow-cld-tfds-smoke",
        description="Train MLPF on a small published CLD TFDS partition.",
    )
    def pipeline(steps: int = 2, validation_interval: int = 1):
        prepare = prepare_cld()
        train = train_cld(
            dataset=prepare.outputs["dataset"],
            steps=steps,
            validation_interval=validation_interval,
        )
        configure_tasks(prepare, train)

    return pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image",
        required=True,
        help="Registry image that the CERN pipeline namespace can pull (prefer a digest).",
    )
    parser.add_argument(
        "--gpu-product",
        default="NVIDIA-A100-PCIE-40GB",
        help="CERN selector for a full NVIDIA GPU.",
    )
    parser.add_argument("--output", type=Path, default=Path("cld-tfds-smoke.yaml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--long-run",
        action="store_true",
        help="Compile the time-bounded A100 training pipeline.",
    )
    mode.add_argument(
        "--fixed-run",
        action="store_true",
        help="Compile fixed-step A100 training with a one-hour GPU task deadline.",
    )
    mode.add_argument(
        "--full-comparison",
        action="store_true",
        help="Compare all three CLD full-dataset input views.",
    )
    parser.add_argument(
        "--reuse-dataset-uri",
        help="Use an existing full-comparison Dataset artifact instead of staging a new copy.",
    )
    parser.add_argument(
        "--eos-report-root",
        help="Export the final comparison HTML and JSON to this directory below /eos.",
    )
    parser.add_argument(
        "--checkpoint-root",
        help="Durable per-run training state directory below /shared or /eos.",
    )
    parser.add_argument(
        "--segments",
        type=int,
        default=1,
        help="GPU tasks per view with a shared step schedule.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=500,
        help="Durable optimizer steps between checkpoints.",
    )
    args = parser.parse_args()
    if args.reuse_dataset_uri and not args.full_comparison:
        parser.error("--reuse-dataset-uri requires --full-comparison")
    if args.eos_report_root and not args.full_comparison:
        parser.error("--eos-report-root requires --full-comparison")
    if args.checkpoint_root and not args.full_comparison:
        parser.error("--checkpoint-root requires --full-comparison")
    if args.segments < 1 or args.checkpoint_every < 1:
        parser.error("--segments and --checkpoint-every must be positive")
    if args.segments > 1 and not args.checkpoint_root:
        parser.error("--segments requires --checkpoint-root")
    if args.full_comparison:
        compiler.Compiler().compile(
            build_full_comparison(
                args.image,
                args.gpu_product,
                dataset_uri=args.reuse_dataset_uri,
                eos_report_root=args.eos_report_root,
                checkpoint_root=args.checkpoint_root,
                segments=args.segments,
                checkpoint_every=args.checkpoint_every,
            ),
            str(args.output),
        )
        return
    compiler.Compiler().compile(
        build_pipeline(
            args.image,
            args.gpu_product,
            long_run=args.long_run,
            fixed_run=args.fixed_run,
        ),
        str(args.output),
    )


if __name__ == "__main__":
    main()
