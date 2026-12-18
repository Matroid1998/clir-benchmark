"""Validate December retrieval indexes and optionally submit incremental builds.

Run from the staged project with the Narval benchmark environment. By default
this only checks staged inputs, previous receipts and index headers. --submit
also links the unchanged UN artifacts and runs submit_shared_indexes.sh for
each changed corpus. The JSON result maps each selected stage to a Slurm job
ID or null if its artifact is ready. In preview mode "planned" means unsubmitted.
"""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from clir_benchmark.config import DEDUPLICATION_LOOKUPS, Config, load_config
from clir_benchmark.embedding import embedding_key
from clir_benchmark.errors import ValidationError
from clir_benchmark.incremental_indexes import prior_artifact
from clir_benchmark.lexical import analyzer_identity
from clir_benchmark.pipeline import model_spec
from clir_benchmark.shared_chunks import shared_identity
from clir_benchmark.util import digest, read_json, write_json

PROJECT = Path(__file__).resolve().parents[1]
NOVEMBER = "narval-20261119-shared-indexes"
PRIOR = {"un": NOVEMBER, "eurlex": NOVEMBER, "chemistry": "narval-20261210-chemistry-pruned"}


def release_files(config: Config, corpus: str) -> dict[str, str]:
    """Check exact shard names and sizes here. Workers hash the content on compute nodes."""
    dataset = config.datasets[corpus]
    root = Path(dataset.corpus.local_dir)
    release = Path(dataset.qa.local_dir) if corpus == "un" else root
    inventory = read_json(release / "manifest.json")["files"]
    tables = ["corpus"]
    if corpus == "eurlex":
        tables.append("annexes")
    for rule in config.corpus_deduplication_rules(corpus):
        if rule in DEDUPLICATION_LOOKUPS:
            tables.append(DEDUPLICATION_LOOKUPS[rule])
    result = {}
    for table in tables:
        directory = f"data/{table}"
        expected = {
            name: entry
            for name, entry in inventory.items()
            if name.endswith(".parquet") and str(Path(name).parent) == directory
        }
        staged = {
            str(p.relative_to(root)): p.stat().st_size for p in root.glob(f"{directory}/*.parquet")
        }
        if not expected or staged != {name: entry["bytes"] for name, entry in expected.items()}:
            raise ValidationError(f"Staged {corpus} {table} inventory differs from the release")
        result.update({name: entry["sha256"] for name, entry in expected.items()})
    return result


def validate_prior(config: Config, corpus: str, prior: Path, bm25: bool, models) -> dict[str, Path]:
    files = release_files(config, corpus)
    chunks = prior_artifact(prior, f"chunks-{corpus}")
    meta = read_json(chunks / "manifest.json")
    count = meta["chunk_count"]
    fingerprint = meta["corpus_fingerprint"]
    if (
        meta["corpus"] != corpus
        or meta["config_hash"] != chunks.name
        or meta["corpus_format"] != config.datasets[corpus].corpus_format
        or digest(meta["chunking"])
        != digest(shared_identity(config.chunking, config.model_registry))
        or not count
        or not (chunks / "lookup.sqlite").stat().st_size
        or pq.read_metadata(chunks / "chunks.parquet").num_rows != count
    ):
        raise ValidationError(f"Prior chunks incompatible with {corpus}: {chunks}")
    if corpus == "un":
        # The reviewed questions have a new revision, but every UN source
        # shard must still match the pinned November corpus byte for byte.
        source = {**asdict(config.datasets[corpus].corpus), "files": files}
        if meta["source"] != source or prior / "artifacts" not in config.read_only_artifact_roots:
            raise ValidationError("UN source hashes, revision or allowed artifact root changed")
    artifacts = {f"chunks-{corpus}": chunks}
    if bm25:
        key = f"bm25-{corpus}"
        index = prior_artifact(prior, key)
        header = read_json(index / "manifest.json")
        identity = {
            "schema": 1,
            "corpus_fingerprint": fingerprint,
            "analyzer": analyzer_identity(config.bm25),
            "storage": "sqlite-inverted-index-v1",
        }
        if (
            index.name != digest(identity)
            or any(header[k] != identity[k] for k in ("corpus_fingerprint", "analyzer", "storage"))
            or header["chunk_count"] != count
            or not (index / "index.sqlite").stat().st_size
        ):
            raise ValidationError(f"Incompatible prior BM25 index: {index}")
        artifacts[key] = index
    for alias in models:
        key = f"dense-{corpus}-{alias}"
        index = prior_artifact(prior, key)
        spec = model_spec(config, alias)
        header = read_json(index / "manifest.json")
        vectors = np.load(index / "vectors.npy", mmap_mode="r", allow_pickle=False)
        if (
            index.name != embedding_key(fingerprint, "document", spec, config.runtime)
            or header["kind"] != "document"
            or header["model"] != asdict(spec)
            or header["input_fingerprint"] != fingerprint
            or header["rows"] != count
            or header["truncation"]["all"]["truncated"]
            or vectors.shape != (count, spec.dimension)
            or vectors.dtype != np.float32
            or pq.read_metadata(index / "rows.parquet").num_rows != count
        ):
            raise ValidationError(f"Incompatible prior document vectors: {index}")
        artifacts[key] = index
    return artifacts


def link_un(run: Path, prior: Path, artifacts: dict[str, Path], *, submit: bool) -> None:
    links = {
        key: run / "artifacts" / source.relative_to(prior / "artifacts")
        for key, source in artifacts.items()
    }
    for key, path in links.items():
        if (path.exists() or path.is_symlink()) and (
            not path.is_symlink() or path.resolve() != artifacts[key]
        ):
            raise ValidationError(f"Conflicting staged artifact: {path}")
    if submit:
        state = run / "job_status"
        state.mkdir(parents=True, exist_ok=True)
        for key, path in links.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.is_symlink():
                path.symlink_to(artifacts[key], target_is_directory=True)
            (state / f"{key}-{path.name[:16]}.done").write_text(f"{path}\n")


def submit_build(run, path, prior, corpus, bm25, models, *, large_refresh=False):
    command = [
        "bash",
        str(PROJECT / "scripts/submit_shared_indexes.sh"),
        "all",
        "--config",
        str(path),
        "--prior-campaign",
        str(prior),
        "--corpus",
        corpus,
    ]
    if bm25:
        command.extend(["--baseline", "bm25"])
    if models:
        command.extend(["--baseline", "dense"])
        for model in models:
            command.extend(["--model", model])
    # The December 17 refresh introduces over 690k indexable editions, including
    # former aliases. Allow time to encode new chunks on each selected GPU.
    env = {**os.environ, "CLIR_SHARED_RUN": str(run)}
    env.setdefault("CLIR_CHUNK_TIME", "1-00:00:00" if large_refresh else "04:00:00")
    env.setdefault("CLIR_BM25_TIME", "1-00:00:00" if large_refresh else "03:00:00")
    env.setdefault("CLIR_DENSE_TIME", "2-00:00:00" if large_refresh else "02:00:00")
    output = subprocess.check_output(command, text=True, env=env)
    print(output, file=sys.stderr, end="")
    jobs = {}
    for line in output.splitlines():
        fields = line.split()
        if fields[:1] == ["Complete"]:
            jobs[fields[1]] = None
        elif fields[:1] in (["Active"], ["Submitted"]) and fields[2].isdigit():
            jobs[fields[1]] = fields[2]
    return jobs


def launch(path: Path, config: Config, corpora, bm25, models, *, submit=False):
    run = config.output_dir.parent
    if config.output_dir != run / "artifacts" or not (bm25 or models):
        raise ValidationError("Select an index backend and a staged campaign artifacts directory")
    priors = {c: run.parent / PRIOR[c] for c in corpora}
    chemistry_refresh = "chemistry" in priors and config.prior_index_campaign is not None
    if chemistry_refresh:
        if config.prior_index_campaign.resolve() == run.resolve():
            raise ValidationError("Chemistry refresh requires a distinct prior campaign")
        priors["chemistry"] = config.prior_index_campaign
    validated = {c: validate_prior(config, c, priors[c], bm25, models) for c in corpora}
    if "un" in corpora:
        link_un(run, priors["un"], validated["un"], submit=submit)
    result = {}
    for corpus in corpora:
        if submit and corpus != "un":
            jobs = submit_build(
                run,
                path,
                priors[corpus],
                corpus,
                bm25,
                models,
                large_refresh=chemistry_refresh and corpus == "chemistry",
            )
        else:
            jobs = dict.fromkeys(validated[corpus], None if submit else "planned")
        result[corpus] = {
            "chunks": jobs[f"chunks-{corpus}"],
            **({"bm25": jobs[f"bm25-{corpus}"]} if bm25 else {}),
            "dense": {m: jobs[f"dense-{corpus}-{m}"] for m in models},
        }
    if submit:
        ledger = run / "job_status/reviewed-index-jobs.json"
        temporary = ledger.with_suffix(f".{os.getpid()}.tmp")
        write_json(temporary, result)
        temporary.replace(ledger)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=PROJECT / "configs/verified-20261213-retrieval.yaml"
    )
    parser.add_argument("--corpus", choices=tuple(PRIOR), action="append")
    parser.add_argument("--baseline", choices=("bm25", "dense"), action="append")
    parser.add_argument("--model", action="append")
    parser.add_argument(
        "--submit", action="store_true", help="Stage UN links and submit Slurm jobs"
    )
    args = parser.parse_args()
    path = args.config.resolve()
    config = load_config(path)
    corpora = tuple(dict.fromkeys(args.corpus or config.datasets))
    backends = {name.split("-")[-1] for name in (args.baseline or config.baselines)}
    bm25 = bool({"bm25", "hybrid"} & backends)
    dense = bool({"dense", "hybrid"} & backends)
    if not set(corpora) <= config.datasets.keys():
        parser.error("Selected corpus is absent from the configuration")
    if args.model and (not dense or not set(args.model) <= set(config.models)):
        parser.error("--model requires a configured dense encoder and the dense index stage")
    models = tuple(dict.fromkeys(args.model or config.models)) if dense else ()
    result = launch(path, config, corpora, bm25, models, submit=args.submit)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
