"""Submit preparation gates and final analysis around the reviewed Slurm arrays."""

import argparse
import fcntl
import json
import os
import shlex
import subprocess
from pathlib import Path

from assemble_reviewed_generations import assemble
from check_verified_retrieval_inputs import check
from submit_reviewed_retrieval import CONFIG, PROJECT, atomic_json, completed_gates

from clir_benchmark.config import load_config
from clir_benchmark.errors import ValidationError
from clir_benchmark.lexical import bm25_path
from clir_benchmark.pipeline import embedding_path, model_spec, prepare_relevance
from clir_benchmark.util import file_digest, read_json

RUN = PROJECT.parent
STATE = RUN / "job_status"
SCRIPT = PROJECT / "scripts/reviewed_campaign.sh"
GENERATION = RUN / "generations/assembled.json"
TRANSFER = RUN / "receipts"


def verified_transfer(name):
    inventory = TRANSFER / f"{name}.sha256"
    marker = TRANSFER / f"{name}-verified.sha256"
    if not marker.exists() or marker.read_text().split()[0] != file_digest(inventory):
        raise ValidationError(f"Missing or stale verified transfer receipt for {name}")


def verify(config, corpus, selection):
    checks = check(config, corpus)
    expected = selection[corpus]
    if (checks["questions"], checks["eligible_query_settings"]) != (
        expected["selected"],
        expected["eligible"],
    ) or config.datasets[corpus].qa.revision != expected["revision"]:
        raise ValidationError(f"Reviewed cohort mismatch for {corpus}")
    if any("translate-" in b or "hyde-" in b for b in config.baselines):
        generation = read_json(GENERATION)
        if generation["config_sha256"] != file_digest(CONFIG) or generation["new_api_attempts"]:
            raise ValidationError("Unexpected generation provenance")
        if generation["questions"][corpus] != checks["questions"]:
            raise ValidationError("Generation cohort size differs")
        expected_tables = set()
        if any("translate-" in b for b in config.baselines):
            from clir_benchmark.translation import translation_languages

            expected_tables.update(
                ("translate", language) for language in translation_languages(config, corpus)
            )
        if any("hyde-" in b for b in config.baselines):
            from clir_benchmark.hyde import hyde_languages

            expected_tables.update(
                ("hyde", language) for language in hyde_languages(config, corpus)
            )
        for t in generation["tables"]:
            if t["corpus"] != corpus:
                continue
            expected_tables.remove((t["stage"], t["language"]))
            folder = Path(t["path"])
            name = "queries.parquet" if t["stage"] == "translate" else "passages.parquet"
            if (
                t["summary"]["query_count"] != checks["questions"]
                or file_digest(folder / name) != t["table_sha256"]
                or file_digest(folder / "manifest.json") != t["manifest_sha256"]
            ):
                raise ValidationError(f"Stale generation table {folder}")
        if expected_tables:
            raise ValidationError(f"Missing {expected_tables}")
    indexes = read_json(STATE / "reviewed-index-jobs.json")[corpus]
    if "bm25" in indexes and not (bm25_path(config, corpus) / "index.sqlite").is_file():
        raise ValidationError(f"Missing {corpus} BM25 index")
    for alias in indexes["dense"]:
        path = embedding_path(config, corpus, model_spec(config, alias), "document")
        if not (path / "vectors.npy").is_file() or not (path / "rows.parquet").is_file():
            raise ValidationError(f"Missing {corpus} index for {alias}")
    return checks


def worker(stage, corpus, config_hash):
    if file_digest(CONFIG) != config_hash:
        raise ValidationError("Campaign configuration changed")
    config = load_config(CONFIG)
    selection = read_json(RUN / "inputs/selection.json")
    if stage == "generations":
        verified_transfer("december")
        receipt = assemble(
            CONFIG,
            RUN.parent / "narval-20261119-verified-query-generation/artifacts",
            RUN / "generations/december",
            GENERATION,
        )
        if receipt["questions"] != {c: selection[c]["selected"] for c in config.datasets}:
            raise ValidationError("Unexpected generation counts")
        result = {
            "tables": len(receipt["tables"]),
            "questions": receipt["questions"],
            "new_api_attempts": receipt["new_api_attempts"],
        }
    elif stage == "relevance":
        prepare_relevance(config, corpus, work_dir=Path(os.environ["SLURM_TMPDIR"]))
        result = check(config, corpus)
    elif stage == "ready":
        result = verify(config, corpus, selection)
    elif stage == "summary":
        from summarize_reviewed import summarize

        result = summarize(RUN)
    else:
        raise ValueError(stage)
    print(json.dumps(result))
    key = stage + ("-" + corpus if corpus else "")
    atomic_json(
        STATE / f"{key}.done.json",
        {**result, "config_sha256": config_hash, "job": os.environ["SLURM_JOB_ID"]},
    )


def queue(stage, jobs, parents=(), corpus=""):
    key = stage + ("-" + corpus if corpus else "")
    tag = file_digest(CONFIG)
    done = STATE / f"{key}.done.json"
    if done.exists():
        record = read_json(done)
        if record["config_sha256"] != tag:
            raise ValidationError(f"Stale {key}")
        return record["job"]
    if key in jobs:
        prior = jobs[key]
        state = (
            subprocess.check_output(["sacct", "-XnP", "-j", prior, "-o", "State"], text=True)
            .strip()
            .split()
        )
        if not state or state[0] not in (
            "CANCELLED",
            "FAILED",
            "TIMEOUT",
            "OUT_OF_MEMORY",
            "NODE_FAIL",
            "PREEMPTED",
        ):
            return prior
    deps = {i for i in parents if i}
    if deps and stage != "summary":
        deps -= completed_gates({i: i for i in deps})
    hours, mem, scratch = {
        "generations": (4, 12, 10),
        "relevance": (24, 32, 160),
        "ready": (2, 12, 5),
        "summary": (12, 48, 30),
    }[stage]
    args = [
        "sbatch",
        "--parsable",
        "--account=def-mahyarh_cpu",
        "--cpus-per-task=2",
        f"--time={hours}:00:00",
        f"--mem={mem}G",
        f"--tmp={scratch}G",
        "--job-name=clir-" + key,
        f"--chdir={PROJECT}",
        f"--output={RUN}/logs/{key}-%j.out",
        f"--error={RUN}/logs/{key}-%j.err",
    ]
    if deps:
        args.extend(["--dependency=afterok:" + ":".join(sorted(deps)), "--kill-on-invalid-dep=yes"])
    # sbatch copies a submitted script into its spool. Launch the deployed
    # wrapper by absolute path so its directory is the campaign project.
    args.append(
        "--wrap=" + shlex.join(["bash", str(SCRIPT), "worker", stage, corpus or "all", tag])
    )
    jid = subprocess.check_output(args, text=True).strip().split(";")[0]
    if not jid.isdecimal():
        raise ValidationError(f"Unexpected job ID {jid}")
    jobs[key] = jid
    atomic_json(STATE / "reviewed-jobs.json", jobs)
    print(key, jid, sorted(deps), flush=True)
    return jid


def submit(stage):
    verified_transfer("inputs")
    ledger = STATE / "reviewed-jobs.json"
    jobs = read_json(ledger) if ledger.exists() else {}
    if stage == "summary":
        final = read_json(STATE / "retrieval/final.json")
        return queue("summary", jobs, final["afterok"])
    indexes = read_json(STATE / "reviewed-index-jobs.json")
    relevant = {c: queue("relevance", jobs, [idx["chunks"]], c) for c, idx in indexes.items()}
    if stage == "relevance":
        return
    config = load_config(CONFIG)
    generation = None
    if any("translate-" in b or "hyde-" in b for b in config.baselines):
        verified_transfer("december")
        generation = queue("generations", jobs)
    flags = []
    for c, idx in indexes.items():
        gate = queue(
            "ready", jobs, [generation, relevant[c], idx.get("bm25"), *idx["dense"].values()], c
        )
        flags.extend(["--after", f"{c}={gate}"])
    print(" ".join(flags), flush=True)
    if stage == "launch":
        action = "resume" if (STATE / "retrieval/plan.json").exists() else "submit"
        subprocess.run(
            ["bash", str(PROJECT / "scripts/submit_reviewed_retrieval.sh"), action, *flags],
            check=True,
        )
        submit("summary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["relevance", "prepare", "launch", "summary", "worker"])
    parser.add_argument("params", nargs="*")
    args = parser.parse_args()
    if args.action == "worker":
        name, c, sha = args.params
        worker(name, c if c != "all" else "", sha)
    else:
        with (STATE / "reviewed-campaign.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            submit(args.action)
