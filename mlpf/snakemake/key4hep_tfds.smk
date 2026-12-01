import json
from pathlib import Path

plan = json.loads(Path(config["plan"]).read_text())
chunks = config.get("chunks", {})


rule wave:
    input:
        expand("chunks/{start}", start=chunks)


rule produce_chunk:
    input:
        config["plan"]
    output:
        directory("chunks/{start}")
    params:
        python=config["python"],
        stop=lambda wildcards: chunks[wildcards.start]
    resources:
        mem_mb=plan["chunk_memory"],
        runtime=plan.get("chunk_runtime", 2880),
        slurm_partition=plan["slurm_partition"],
        slurm_account=plan["slurm_account"]
    wildcard_constraints:
        start=r"[0-9]+"
    shell:
        "{params.python:q} -m mlpf.snakemake.key4hep_tfds chunk "
        "{input:q} {wildcards.start} {params.stop} {output:q}"


rule finalize_sample:
    input:
        plan=config["plan"],
        committed=lambda wildcards: config["committed"],
        chunks=lambda wildcards: json.loads(Path(config["committed"]).read_text())["chunks"]
    output:
        "published.json"
    params:
        python=config["python"]
    resources:
        mem_mb=plan["publish_memory"],
        runtime=2880,
        slurm_partition=plan["slurm_partition"],
        slurm_account=plan["slurm_account"]
    shell:
        "{params.python:q} -m mlpf.snakemake.key4hep_tfds publish "
        "{input.plan:q} {input.committed:q} {output:q}"
