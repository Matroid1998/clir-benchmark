"""Plan and run retrieval over already prepared questions, indexes and generations.

From the deployed project use `bash scripts/submit_reviewed_retrieval.sh plan`,
then `submit --after chemistry=ID --after eurlex=ID --after un=ID`. Each ID is a
successful preparation gate for that corpus. Use `resume` for an interrupted
submission or failed tasks. Repeat --corpus or --baseline to select a subset.
Omitted parents must already have compatible saved artifacts. --bm25-workers
overrides the configured CPU worker count for search and selects matching
artifacts in downstream stages. The workers only use saved translations,
HyDE passages and document indexes.

Each model keeps the same array index across stages. aftercorr links matching
models, afterok gates all model lanes on shared lexical candidates. Evaluation
includes every parent. Compare each reranker against that parent's top-k prefix.
"""

import argparse
import fcntl
import getpass
import json
import logging
import os
import shlex
import subprocess
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from clir_benchmark.config import BASELINES, load_config
from clir_benchmark.errors import ValidationError
from clir_benchmark.hyde import hyde_languages
from clir_benchmark.pipeline import embed, evaluate, retrieval_spec, retrieve, run_path
from clir_benchmark.rerank_pipeline import compare_rerank, rerank
from clir_benchmark.translation import translation_languages
from clir_benchmark.util import file_digest, read_json, write_json

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path("configs/verified-20261213-retrieval.yaml")
CONFIG = PROJECT / DEFAULT_CONFIG
BATCH = PROJECT / "scripts/submit_reviewed_retrieval.sh"
MODES = tuple(b for b in BASELINES if "adore-" not in b)
# CPU threads, memory in GiB, wall time, maximum concurrent elements of one array
RESOURCES = {
    "embed": (4, 32, "06:00:00", 4),
    "bm25": (1, 48, "7-00:00:00", 1),
    "dense": (8, 80, "3-00:00:00", 4),
    "hybrid": (2, 48, "1-12:00:00", 4),
    "score": (4, 96, "3-00:00:00", 2),
    "compare": (4, 80, "2-00:00:00", 3),
}
GPU = {"embed", "score"}


def lexical_options(config, mode):
    # Keep the legacy plan and receipts byte-compatible for single-worker runs.
    if config.bm25_workers > 1 and mode.endswith(("bm25", "hybrid")):
        return {"bm25_workers": config.bm25_workers}
    return {}


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def plan_jobs(config, corpora):
    """Build topological arrays without reading prepared artifacts or loading models."""
    selected = set(config.baselines)
    if config.retrieval_unit != "chunk" or selected - set(MODES):
        raise ValidationError("Select supported chunk retrieval or reranking baselines")
    if any(b.startswith("rerank-") for b in selected) and not config.compact_chunk_rerank_cache:
        raise ValidationError("Narval reranking requires compact_chunk_rerank_cache")
    if any(b.endswith("hybrid") for b in selected) and not config.cache_hybrid_candidates:
        raise ValidationError("Enable cache_hybrid_candidates to fuse saved candidates")
    if len(set(config.models)) != len(config.models):
        raise ValidationError("Model aliases must be unique")
    jobs = []
    for corpus in corpora:
        for mode in config.baselines:
            parent = mode.removeprefix("rerank-")
            kind = parent.split("-")[-1]
            prefix = parent.removesuffix(kind)
            languages = (None,)
            if prefix == "translate-":
                languages = translation_languages(config, corpus)
            elif prefix == "hyde-":
                languages = hyde_languages(config, corpus)
            for language in languages:
                stem = "-".join(filter(None, [corpus, prefix.rstrip("-"), language]))
                stages = ("embed", "dense") if kind == "dense" else (kind,)
                if mode.startswith("rerank-"):
                    stages = ("score", "compare")
                for stage in stages:
                    shared, matching, existing = [], [], []
                    if stage == "dense":
                        matching.append(f"{stem}-embed")
                    if stage == "hybrid":
                        for component, collection in (("bm25", shared), ("dense", matching)):
                            if prefix + component in selected:
                                collection.append(f"{stem}-{component}")
                            else:
                                existing.append(prefix + component)
                    if stage == "score":
                        if parent in selected:
                            matching.append(f"{stem}-{kind}")
                        else:
                            existing.append(parent)
                    if stage == "compare":
                        matching.append(f"{stem}-score-{kind}")
                    suffix = stage + "-" + kind if stage in ("score", "compare") else stage
                    jobs.append(
                        {
                            "key": f"{stem}-{suffix}",
                            "stage": stage,
                            "baseline": mode,
                            "corpus": corpus,
                            "language": language,
                            "aliases": [None] if kind == "bm25" else list(config.models),
                            "afterok": shared,
                            "aftercorr": matching,
                            "existing_parents": existing,
                            **lexical_options(config, mode),
                        }
                    )
    jobs.sort(key=lambda job: list(RESOURCES).index(job["stage"]))
    if not jobs or len({j["key"] for j in jobs}) != len(jobs):
        raise ValidationError("Expected one or more distinct retrieval jobs")
    return jobs


def build_plan(config_path, config, corpora):
    jobs = plan_jobs(config, corpora)
    counts = Counter()
    results = []
    for job in jobs:
        size = len(job["aliases"])
        counts["gpu" if job["stage"] in GPU else "cpu"] += size
        if job["stage"] not in GPU:
            results.extend(f"{job['key']}-{i}.done.json" for i in range(size))
    if any(count >= 1000 for count in counts.values()):
        raise ValidationError("Slurm MaxSubmitJobs exceeded. Submit fewer corpora at once.")
    return {
        "configuration_sha256": file_digest(config_path),
        "baselines": list(config.baselines),
        "corpora": list(corpora),
        "tasks": dict(counts),
        "jobs": jobs,
        "results": results,
    }


def receipt(state, job, index):
    stem = f"{job['key']}-{index}"
    if job["stage"] in GPU:
        return state / "progress" / f"{stem}.json"
    return state / f"{stem}.done.json"


def checked_report(function, *args, **kwargs):
    # A different array task can publish a shared invocation during export.
    for attempt in range(3):
        try:
            return function(*args, **kwargs)
        except ValidationError as exc:
            if "File changed while hashing:" not in str(exc) or attempt == 2:
                raise
            logging.warning("Retrying report verification: %s", exc)
            time.sleep(10)


def require_parent_report(config, corpus, parent):
    report = config.output_dir / "reports" / corpus / parent.name
    if not all((report / name).is_file() for name in ("report.json", "per_query.json")):
        raise ValidationError(f"Missing evaluation for reranking parent {parent}")


def run_lane(config, job, index):
    stage, corpus, alias = job["stage"], job["corpus"], job["aliases"][index]
    mode, language = job["baseline"], job["language"]
    options = {}
    if "translate-" in mode:
        options["translation_language"] = language
    if "hyde-" in mode:
        options["hyde_language"] = language
    result = {
        "corpus": corpus,
        "alias": alias,
        "baseline": mode,
        "language": language,
        **lexical_options(config, mode),
    }
    logging.info("%s %s", stage, result)
    if stage == "embed":
        path = embed(config, corpus, alias, kind="query", **options)
        return {**result, "embedding": str(path["query"])}
    if stage == "score":
        if job["existing_parents"]:
            parent = mode.removeprefix("rerank-")
            spec = retrieval_spec(config, alias, parent)
            require_parent_report(
                config, corpus, run_path(config, corpus, spec, baseline=parent, **options)
            )
        run = rerank(config, corpus, alias, baseline=mode, **options)
        return {**result, "run": str(run)}
    comparison = None
    if stage == "compare":
        spec = retrieval_spec(config, alias, mode)
        run = run_path(config, corpus, spec, baseline=mode, **options)
        report = config.output_dir / "reports" / corpus / run.name
        parent = Path(read_json(run / "manifest.json")["parent_run"])
        require_parent_report(config, corpus, parent)
        comparison = str(
            checked_report(compare_rerank, config, corpus, alias, baseline=mode, **options)
        )
    else:
        run = retrieve(config, corpus, alias, baseline=mode, **options)
        report = checked_report(evaluate, config, corpus, alias, baseline=mode, **options)
    return {**result, "run": str(run), "report": str(report), "comparison": comparison}


def migrated_workers(state):
    """Restore completed live cutovers without changing the frozen serial plan."""
    overrides = {}
    for path in (state / "bm25-workers").glob("*/race.json"):
        race = read_json(path)
        if race.get("winner") != "parallel":
            continue
        if race["plan"] != file_digest(state / "plan.json") or race["workers"] != 8:
            raise ValidationError("Invalid BM25 rollout state")
        for key in race["replacements"]:
            overrides[key] = race["workers"]
    return overrides


def worker(config_path, config, state, key):
    plan = read_json(state / "plan.json")
    if file_digest(config_path) != plan["configuration_sha256"]:
        raise ValidationError("Retrieval configuration changed after submission")
    job = next(j for j in plan["jobs"] if j["key"] == key)
    config = replace(
        config,
        baselines=tuple(plan["baselines"]),
        bm25_workers=migrated_workers(state).get(key, job.get("bm25_workers", 1)),
    )
    if job["stage"] == "bm25" and config.bm25_workers > int(os.getenv("SLURM_CPUS_PER_TASK", 1)):
        raise ValidationError("BM25 workers exceed allocated SLURM_CPUS_PER_TASK")
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    path = receipt(state, job, index)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            atomic_json(path, run_lane(config, job, index))
        print(path, flush=True)


def submit_array(config_path, logs, job, dependency):
    stage, key, count = job["stage"], job["key"], len(job["aliases"])
    cpus, memory, walltime, limit = RESOURCES[stage]
    if job.get("migrated"):
        limit = 8
    if stage == "bm25":
        cpus = job.get("bm25_workers", 1)
    account = "gpu" if stage in GPU else "cpu"
    args = [
        "sbatch",
        "--parsable",
        "--nodes=1",
        "--ntasks=1",
        f"--job-name=clir-{key}",
        f"--account=def-mahyarh_{account}",
        f"--cpus-per-task={cpus}",
        f"--mem={memory}G",
        f"--time={walltime}",
        f"--output={logs}/{key}-%A_%a.out",
        f"--error={logs}/{key}-%A_%a.err",
        "--array=0" if count == 1 else f"--array=0-{count - 1}%{limit}",
    ]
    if stage in GPU:
        args.append("--gpus=a100:1")
    if stage == "bm25":
        args.append("--tmp=160G")
    if dependency:
        args.extend([f"--dependency={dependency}", "--kill-on-invalid-dep=yes"])
    command = ["bash", str(BATCH), "worker", "--config", str(config_path), "--key", key]
    if stage == "bm25" and cpus > 1:
        command = ["env", "CLIR_BM25_PARALLEL=1", *command]
    args.append("--wrap=" + shlex.join(command))
    identifier = subprocess.check_output(args, text=True).strip().split(";")[0]
    if not identifier.isdecimal():
        raise ValidationError(f"Unexpected sbatch response {identifier!r}")
    return identifier


def completed_gates(gates):
    """A completed preparation job can expire from slurmctld before submission."""
    ids = set(gates.values())
    rows = subprocess.check_output(
        ["sacct", "-XnP", "-j", ",".join(sorted(ids)), "-o", "JobID%40,State%40,ExitCode"],
        text=True,
    )
    # Gate IDs represent one final validation job per corpus, never array tasks.
    # Unknown jobs stay explicit dependencies so they can never release a worker.
    return {
        fields[0]
        for line in rows.splitlines()
        if len(fields := line.split("|")) == 3
        and fields[0] in ids
        and fields[1:] == ["COMPLETED", "0:0"]
    }


def schedule(config_path, state, logs, plan, gates, *, resume=False):
    """Re-use pending arrays and completed lanes. Re-run only incomplete work."""
    ledger = state / "submissions.tsv"
    saved_plan = state / "plan.json"
    if saved_plan.exists():
        if not resume:
            raise ValidationError(
                "A plan already exists. Use resume to avoid duplicate submissions."
            )
        if read_json(saved_plan) != plan:
            raise ValidationError(
                "Resume must use the same configuration, baselines, corpora and BM25 workers"
            )
    elif resume:
        raise ValidationError("No prior submission to resume")
    if resume and any(
        not read_json(path).get("winner") for path in (state / "bm25-workers").glob("*/race.json")
    ):
        raise ValidationError("Resolve active BM25 replacements before resuming the campaign")
    overrides = migrated_workers(state)
    if set(gates) != set(plan["corpora"]) or not all(g.isdecimal() for g in gates.values()):
        raise ValidationError("Supply one --after CORPUS=JOBID for each selected corpus")
    completed = completed_gates(gates)
    atomic_json(saved_plan, plan)
    atomic_json(state / "gates.json", gates)
    previous = {}
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            key, identifier, _, _ = line.split("\t")
            previous[key] = identifier
    active = set()
    if previous:
        active.update(
            subprocess.check_output(
                ["squeue", "--noheader", "--user", getpass.getuser(), "--format=%F"], text=True
            ).split()
        )
    identifiers = {}
    parent_keys = set()
    for job in plan["jobs"]:
        key, corpus, size = job["key"], job["corpus"], len(job["aliases"])
        if all(receipt(state, job, i).is_file() for i in range(size)):
            continue
        parents = job["afterok"] + job["aftercorr"]
        parent_keys.update(parents)
        if previous.get(key) in active:
            identifiers[key] = previous[key]
            continue
        deps = []
        for kind in ("afterok", "aftercorr"):
            ids = [identifiers[k] for k in job[kind] if k in identifiers]
            if ids:
                deps.append(kind + ":" + ":".join(ids))
        if not parents and gates[corpus] not in completed:
            deps.append("afterok:" + gates[corpus])
        dependency = ",".join(deps)
        if key in overrides:
            job = {**job, "bm25_workers": overrides[key], "migrated": True}
        identifier = submit_array(config_path, logs, job, dependency)
        identifiers[key] = identifier
        with ledger.open("a") as out:
            print(key, identifier, size, dependency, sep="\t", file=out)
        print(key, identifier, size, dependency, sep="\t", flush=True)
    final = {
        "afterok": [v for k, v in identifiers.items() if k not in parent_keys],
        "jobs": identifiers,
        "expected_results": len(plan["results"]),
    }
    atomic_json(state / "final.json", final)
    return final


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "submit", "resume", "worker"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--corpus", action="append")
    parser.add_argument("--baseline", action="append", choices=MODES)
    parser.add_argument(
        "--bm25-workers",
        type=int,
        help="CPU processes per BM25 search job (default: configured bm25_workers or 1)",
    )
    parser.add_argument("--after", action="append", metavar="CORPUS=JOBID")
    parser.add_argument("--key", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    config_path = args.config.resolve()
    config = load_config(config_path)
    campaign = config.output_dir.parent
    state = campaign / "job_status/retrieval"
    logs = campaign / "logs"
    if args.action == "worker":
        if args.bm25_workers is not None:
            parser.error("Workers use the BM25 allocation saved in the submission plan")
        return worker(config_path, config, state, args.key)
    if args.bm25_workers is not None:
        if args.bm25_workers < 1:
            parser.error("--bm25-workers must be a positive integer")
        config = replace(config, bm25_workers=args.bm25_workers)
    if args.baseline:
        config = replace(config, baselines=tuple(dict.fromkeys(args.baseline)))
    corpora = list(dict.fromkeys(args.corpus or config.datasets))
    if set(corpora) - set(config.datasets):
        parser.error("Unknown corpus")
    plan = build_plan(config_path, config, corpora)
    if args.action == "plan":
        print(json.dumps(plan, indent=2))
        return
    gates = {}
    for value in args.after or []:
        corpus, _, job = value.partition("=")
        if corpus in gates or not job.isdecimal():
            parser.error("Use one --after CORPUS=JOBID per corpus")
        gates[corpus] = job
    state.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    with (state / "submit.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.action == "resume" and (state / "gates.json").exists():
            gates = {**read_json(state / "gates.json"), **gates}
        final = schedule(config_path, state, logs, plan, gates, resume=args.action == "resume")
        print("Final report dependencies", ":".join(final["afterok"]))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
