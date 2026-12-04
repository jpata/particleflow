"""Kubeflow components for the matched CLD full input comparison."""

from pathlib import Path

from kfp import dsl, kubernetes

from full_comparison import BATCH_SIZE, MODES, TEST_EVENTS, VALIDATION_EVENTS


def eos_export_component(image, command=None):
    if command is None:
        command = ["python", "/opt/particleflow/deploy/cern-ml/export_eos.py"]

    @dsl.container_component
    def export_comparison_to_eos(
        comparison_plots: dsl.Input[dsl.HTML],
        comparison_history: dsl.Input[dsl.Artifact],
        root: str,
        run_id: str,
        run_date: str,
        steps: int,
        batch_size: int,
    ):
        return dsl.ContainerSpec(
            image=image,
            command=command,
            args=[
                "--html",
                comparison_plots.path,
                "--history",
                comparison_history.path,
                "--root",
                root,
                "--run-id",
                run_id,
                "--run-date",
                run_date,
                "--steps",
                steps,
                "--batch-size",
                batch_size,
            ],
        )

    return export_comparison_to_eos


def configure_eos_export(task):
    task.set_cpu_request("100m").set_memory_request("256Mi")
    task.set_caching_options(False).set_env_variable("HOME", "/tmp")
    # CERN can occasionally start an export pod without the requested EOS mount.
    task.set_retry(num_retries=2, backoff_duration="30s", backoff_factor=2)
    kubernetes.add_pod_label(task, "mount-eos", "true")
    kubernetes.use_field_path_as_env(
        task, "CLD_KFP_RUN_ID", "metadata.labels['pipeline/runid']"
    )
    kubernetes.set_timeout(task, 600)


def build_full_comparison(
    image,
    gpu_product,
    command=None,
    dataset_uri=None,
    *,
    eos_report_root=None,
    eos_command=None,
    checkpoint_root=None,
    segments=1,
    checkpoint_every=500,
):
    if command is None:
        command = ["python", "/opt/particleflow/deploy/cern-ml/full_comparison.py"]
    if eos_report_root:
        root = Path(eos_report_root)
        if (
            not root.is_relative_to("/eos")
            or root == Path("/eos")
            or ".." in root.parts
        ):
            raise ValueError("EOS report root must be an absolute directory below /eos")
        export_comparison = eos_export_component(image, command=eos_command)
    if segments < 1 or checkpoint_every < 1 or (segments > 1 and not checkpoint_root):
        raise ValueError(
            "Segmented training requires positive counts and a durable checkpoint root"
        )
    if checkpoint_root:
        root = Path(checkpoint_root)
        allowed_roots = (Path("/shared"), Path("/eos"))
        if ".." in root.parts or not any(
            root != storage and root.is_relative_to(storage)
            for storage in allowed_roots
        ):
            raise ValueError(
                "Checkpoint root must be an absolute directory below /shared or /eos"
            )

    eos_checkpoints = bool(
        checkpoint_root and Path(checkpoint_root).is_relative_to("/eos")
    )

    def request_eos_mount(task):
        kubernetes.add_pod_label(task, "home", "eos")
        kubernetes.add_pod_label(task, "mount-eos", "true")

    def durable_args(index, resume_state_run_id):
        if not checkpoint_root:
            return []
        return [
            "--state-dir",
            str(checkpoint_root),
            "--scope-state-to-run",
            "--resume-state-run-id",
            resume_state_run_id,
            "--checkpoint-every",
            str(checkpoint_every),
            "--segments",
            str(segments),
            "--segment-index",
            str(index) if isinstance(index, int) else index,
            # Use in-process loading on the EOS path, which requires no custom /dev/shm mount.
            *(["--num-workers", "0"] if eos_checkpoints else []),
        ]

    @dsl.container_component
    def prepare_cld_full(dataset: dsl.Output[dsl.Dataset]):
        return dsl.ContainerSpec(
            image=image,
            command=command,
            args=["prepare", "--dataset-output", dataset.path],
        )

    @dsl.container_component
    def check_artifact_storage(storage_check: dsl.Output[dsl.Artifact]):
        # A small write avoids starting GPU work if the store rejects all uploads.
        return dsl.ContainerSpec(
            image=image,
            command=["python", "-c"],
            args=[
                "from pathlib import Path; import sys; p = Path(sys.argv[1]); "
                "p.parent.mkdir(parents=True, exist_ok=True); p.write_text('artifact store write check\\n')",
                storage_check.path,
            ],
        )

    def train_component(mode):
        def train(
            dataset: dsl.Input[dsl.Dataset],
            steps: int,
            validation_interval: int,
            batch_size: int,
            validation_events: int,
            test_events: int,
            resume_state_run_id: str,
            history: dsl.Output[dsl.Artifact],
            final_checkpoint: dsl.Output[dsl.Model],
            validation_metrics: dsl.Output[dsl.Metrics],
        ):
            return dsl.ContainerSpec(
                image=image,
                command=command,
                args=[
                    "train",
                    "--dataset-input",
                    dataset.path,
                    "--mode",
                    mode,
                    "--steps",
                    steps,
                    "--validation-interval",
                    validation_interval,
                    "--batch-size",
                    batch_size,
                    "--validation-events",
                    validation_events,
                    "--test-events",
                    test_events,
                    *durable_args(segments, resume_state_run_id),
                    "--history-output",
                    history.path,
                    "--checkpoint-output",
                    final_checkpoint.path,
                    "--kfp-executor-input",
                    dsl.PIPELINE_TASK_EXECUTOR_INPUT_PLACEHOLDER,
                ],
            )

        train.__name__ = f"train_{mode.replace('-', '_')}"
        return dsl.container_component(train)

    train_components = [train_component(mode) for mode in MODES]

    @dsl.container_component
    def train_cld_segment(
        dataset: dsl.Input[dsl.Dataset],
        mode: str,
        segment_index: int,
        steps: int,
        validation_interval: int,
        batch_size: int,
        validation_events: int,
        test_events: int,
        resume_state_run_id: str,
    ):
        return dsl.ContainerSpec(
            image=image,
            command=command,
            args=[
                "train",
                "--dataset-input",
                dataset.path,
                "--mode",
                mode,
                "--steps",
                steps,
                "--validation-interval",
                validation_interval,
                "--batch-size",
                batch_size,
                "--validation-events",
                validation_events,
                "--test-events",
                test_events,
                *durable_args(segment_index, resume_state_run_id),
            ],
        )

    @dsl.container_component
    def compare_cld_inputs(
        tracks_clusters: dsl.Input[dsl.Artifact],
        tracks_calo_hits: dsl.Input[dsl.Artifact],
        tracker_calo_hits: dsl.Input[dsl.Artifact],
        comparison_plots: dsl.Output[dsl.HTML],
        comparison_history: dsl.Output[dsl.Artifact],
        validation_metrics: dsl.Output[dsl.Metrics],
    ):
        return dsl.ContainerSpec(
            image=image,
            command=command,
            args=[
                "compare",
                "--histories",
                tracks_clusters.path,
                tracks_calo_hits.path,
                tracker_calo_hits.path,
                "--comparison-plots",
                comparison_plots.path,
                "--comparison-history",
                comparison_history.path,
                "--kfp-executor-input",
                dsl.PIPELINE_TASK_EXECUTOR_INPUT_PLACEHOLDER,
            ],
        )

    @dsl.pipeline(
        name="particleflow-cld-full-input-comparison",
        description="Compare three detector input views on the same published CLD full datasets.",
    )
    def pipeline(
        steps: int = 10000,
        validation_interval: int = 2000,
        batch_size: int = BATCH_SIZE,
        validation_events: int = VALIDATION_EVENTS,
        test_events: int = TEST_EVENTS,
        resume_state_run_id: str = "",
    ):
        if dataset_uri:
            dataset = dsl.importer(
                artifact_uri=dataset_uri, artifact_class=dsl.Dataset, reimport=True
            ).output
            ready = (
                check_artifact_storage()
                .set_cpu_request("100m")
                .set_memory_request("256Mi")
            )
            kubernetes.set_timeout(ready, 600)
        else:
            ready = prepare_cld_full().set_cpu_request("2").set_memory_request("4Gi")
            kubernetes.set_timeout(ready, 3600)
            dataset = ready.outputs["dataset"]
        trainers = []
        previous = ready

        def configure_trainer(task):
            task.set_accelerator_type("nvidia.com/gpu").set_accelerator_limit(1)
            kubernetes.add_node_selector(task, "nvidia.com/gpu.product", gpu_product)
            if not eos_checkpoints:
                kubernetes.empty_dir_mount(
                    task,
                    "dataloader-shm",
                    "/dev/shm",
                    medium="Memory",
                    size_limit="4Gi",
                )
            kubernetes.set_timeout(task, 3600)
            task.set_caching_options(False)
            if not eos_checkpoints:
                task.set_env_variable("HOME", "/tmp")
            if checkpoint_root:
                task.set_retry(num_retries=2, backoff_duration="30s", backoff_factor=2)
                if eos_checkpoints:
                    request_eos_mount(task)
                kubernetes.use_field_path_as_env(
                    task, "CLD_KFP_RUN_ID", "metadata.labels['pipeline/runid']"
                )

        for mode, component in zip(MODES, train_components):
            inputs = dict(
                dataset=dataset,
                steps=steps,
                validation_interval=validation_interval,
                batch_size=batch_size,
                validation_events=validation_events,
                test_events=test_events,
                resume_state_run_id=resume_state_run_id,
            )
            for index in range(1, segments):
                task = train_cld_segment(mode=mode, segment_index=index, **inputs)
                task.after(previous)  # Keep to the profile's one-GPU quota.
                configure_trainer(task)
                previous = task
            task = component(**inputs)
            task.after(previous)
            configure_trainer(task)
            previous = task
            trainers.append(task)
        compare = compare_cld_inputs(
            tracks_clusters=trainers[0].outputs["history"],
            tracks_calo_hits=trainers[1].outputs["history"],
            tracker_calo_hits=trainers[2].outputs["history"],
        )
        compare.set_cpu_request("250m").set_memory_request("1Gi")
        if eos_report_root:
            export = export_comparison(
                comparison_plots=compare.outputs["comparison_plots"],
                comparison_history=compare.outputs["comparison_history"],
                root=eos_report_root,
                run_id="auto",
                run_date="auto",
                steps=steps,
                batch_size=batch_size,
            )
            configure_eos_export(export)
            if eos_checkpoints:
                request_eos_mount(export)
        for task in [ready, compare]:
            task.set_caching_options(False).set_env_variable("HOME", "/tmp")
            if eos_checkpoints:
                # The CERN backend reuses the Argo executor template. Keep
                # mount labels identical across container tasks in this workflow.
                request_eos_mount(task)

    return pipeline
