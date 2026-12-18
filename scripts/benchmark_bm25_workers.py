"""Explicit Narval benchmark of serial and parallel retrieval on saved queries."""

import argparse
import json
import os
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from clir_benchmark.artifacts import rows
from clir_benchmark.config import QUESTION_LANGUAGE, load_config
from clir_benchmark.hyde import load_hyde
from clir_benchmark.lexical import bm25_path, search_index
from clir_benchmark.util import digest, file_digest, read_json, write_json


def samples(config, corpus):
    directory = config.relevance_dir(corpus)
    settings = read_json(directory / "settings.json")
    _, passages, _ = load_hyde(config, corpus, QUESTION_LANGUAGE)
    texts = {r["id"]: r for r in passages if r["text"]}
    for target in ("en", "mixed"):
        key = f"{corpus}__en__{target}"
        ids = sorted(
            r["query_id"]
            for r in rows(directory / "eligibility.parquet")
            if r["setting_id"] == key and r["status"] == "eligible" and r["query_id"] in texts
        )
        if len(ids) < 16:
            raise ValueError(f"Insufficient eligible examples in {key}")
        selected = [ids[i * len(ids) // 16] for i in range(16)]
        queries = [texts[q]["text" if i % 2 else "original_text"] for i, q in enumerate(selected)]
        yield key, tuple(settings[key]["target_languages"]), queries


def benchmark(config, corpus, workers, local):
    source = bm25_path(config, corpus)
    for filename in ("index.sqlite", "manifest.json"):
        shutil.copyfile(source / filename, local / filename)
    summary = []
    k = config.hybrid.candidate_k
    elapsed = {1: 0.0, workers: 0.0}
    with ExitStack() as stack:
        indexes = {
            n: stack.enter_context(search_index(local, config.bm25, workers=n)) for n in elapsed
        }
        for i, (key, langs, queries) in enumerate(samples(config, corpus)):
            results = {}
            for n in [workers, 1] if i else [1, workers]:
                start = perf_counter()
                results[n] = list(indexes[n].search(queries, langs, k=k))
                seconds = perf_counter() - start
                elapsed[n] += seconds
                print(key, n, "workers", round(seconds, 3), "seconds", flush=True)
            if (
                results[1] != results[workers]
                or len(results[1]) != len(queries)
                or not any(results[1])
            ):
                raise ValueError(f"BM25 rankings or scores failed verification at {key}")
            summary.append(dict(setting=key, queries=digest(queries), rankings=digest(results[1])))
    return {
        "corpus": corpus,
        "index_manifest": file_digest(source / "manifest.json"),
        "workers": workers,
        "candidate_depth": k,
        "samples": summary,
        "serial_seconds": elapsed[1],
        "parallel_seconds": elapsed[workers],
        "speedup": elapsed[1] / elapsed[workers],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--bm25-workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.bm25_workers < 2 or args.bm25_workers > int(os.environ["SLURM_CPUS_PER_TASK"]):
        parser.error("Allocate at least the requested number of workers on a compute node")
    with tempfile.TemporaryDirectory(dir=os.environ["SLURM_TMPDIR"]) as temporary:
        result = benchmark(
            load_config(args.config), args.corpus, args.bm25_workers, Path(temporary)
        )
    result.update(
        config_sha256=file_digest(args.config),
        lexical_sha256=file_digest(
            Path(__file__).resolve().parents[1] / "src/clir_benchmark/lexical.py"
        ),
        job=os.environ["SLURM_JOB_ID"],
    )
    print(json.dumps(result))
    if result["speedup"] <= 1:
        raise SystemExit("No measured speedup")
    write_json(args.output, result)


if __name__ == "__main__":
    main()
