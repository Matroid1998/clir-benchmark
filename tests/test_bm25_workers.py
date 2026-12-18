"""Offline serial/parallel equivalence and artifact-selection tests."""

from dataclasses import replace

import pytest
import yaml
from conftest import FixtureEncoder
from test_hyde import FixtureGenerator
from test_hyde_pipeline import fixture_hyde
from test_lexical_pipeline import prepare_fixture
from test_pipeline import fixture_config, write_rows
from test_rerank_pipeline import FixtureReranker
from test_translation import FixtureTranslator

from clir_benchmark.artifacts import rows
from clir_benchmark.chunking import Chunker
from clir_benchmark.cli import main
from clir_benchmark.config import load_config
from clir_benchmark.errors import ValidationError
from clir_benchmark.hyde import load_hyde, prepare_hyde
from clir_benchmark.lexical import bm25_path, bm25_scoring, prepare_bm25
from clir_benchmark.pipeline import (
    embed,
    evaluate,
    model_spec,
    prepare_corpus,
    prepare_relevance,
    retrieve,
    run_path,
)
from clir_benchmark.rerank_pipeline import rerank
from clir_benchmark.translation import prepare_translations
from clir_benchmark.util import digest, file_digest, read_json


def forbidden(*args, **kwargs):
    pytest.fail("A disabled or cached BM25 search started")


@pytest.mark.parametrize("bad", [False, True, None, -1, 0, 2.5, "2"])
def test_yaml_requires_positive_integer(tmp_path, bad):
    config, path = fixture_config(tmp_path)
    assert config.bm25_workers == 1
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "bm25_workers": bad}))
    with pytest.raises(ValidationError, match="bm25_workers"):
        load_config(path)


def test_cli_selects_saved_runs_and_keeps_serial_identity(tmp_path, tokenizer, monkeypatch):
    config, path = prepare_fixture(tmp_path, tokenizer)
    index = prepare_bm25(config, "eurlex")
    old_identity = {
        "schema": 1,
        "baseline": "bm25",
        "relevance": config.relevance_key("eurlex"),
        "index": str(index),
        "bm25": bm25_scoring(config.bm25),
        "top_k": 100,
    }
    assert run_path(config, "eurlex", baseline="bm25").name == digest(old_identity)
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "bm25_workers": 3}))
    assert load_config(path).bm25_workers == 3
    prefix = ["--config", str(path)]
    assert main([*prefix, "retrieve", "--baseline", "bm25", "--bm25-workers", "0"]) == 2
    assert main([*prefix, "retrieve", "--baseline", "bm25", "--bm25-workers", "2"]) == 0
    parallel = replace(config, bm25_workers=2)
    parallel_path = run_path(parallel, "eurlex", baseline="bm25")
    assert read_json(parallel_path / "manifest.json")["bm25_workers"] == 2
    assert parallel_path != run_path(load_config(path), "eurlex", baseline="bm25")
    assert parallel_path != run_path(
        replace(parallel, runtime=replace(config.runtime, query_batch_size=8)),
        "eurlex",
        baseline="bm25",
    )
    monkeypatch.setattr("clir_benchmark.pipeline.search_index", forbidden)
    assert main([*prefix, "--bm25-workers", "2", "evaluate", "--baseline", "bm25"]) == 0
    assert retrieve(parallel, "eurlex", baseline="bm25") == parallel_path


def candidate_ids(path):
    return list(rows(path / "candidates.parquet", ["setting_id", "query_id", "chunk_ids"]))


def test_multicore_query_batches_caching_and_timing(tmp_path, tokenizer, monkeypatch):
    base, _ = fixture_config(tmp_path)
    dataset = tmp_path / "dataset"
    original = next(rows(dataset / "data/qas/train-00000.parquet"))
    queries = [
        {**original, "_id": f"q{i}", "question": text}
        for i, text in enumerate(["alpha", "preuve", "absent", "alpha preuve", "alpha alpha"])
    ]
    write_rows(dataset, "qas", queries)
    write_rows(
        dataset,
        "source_qrels",
        [
            {"query_id": q["_id"], "corpus_id": c, "score": 1}
            for q in queries
            for c in ("a:en", "a:fr")
        ],
    )
    serial = replace(
        base,
        candidate_mode="all",
        cache_hybrid_candidates=True,
        runtime=replace(base.runtime, query_batch_size=2),
    )
    parallel = replace(serial, bm25_workers=2)
    prepare_corpus(serial, "eurlex", chunker=Chunker(tokenizer, serial.chunking))
    prepare_relevance(serial, "eurlex")
    index = prepare_bm25(serial, "eurlex")
    assert bm25_path(parallel, "eurlex") == index
    before = file_digest(index / "index.sqlite")
    embed(serial, "eurlex", "bge-m3", encoder_factory=FixtureEncoder)
    spec = model_spec(serial, "bge-m3")
    assert run_path(serial, "eurlex", spec) == run_path(parallel, "eurlex", spec)
    reference = retrieve(serial, "eurlex", baseline="bm25")
    with monkeypatch.context() as m:
        m.setattr("clir_benchmark.pipeline.search_index", forbidden)
        dense = retrieve(parallel, "eurlex", "bge-m3")
        with pytest.raises(ValidationError, match="Prepare the bm25 candidate"):
            retrieve(parallel, "eurlex", "bge-m3", baseline="hybrid")
    monkeypatch.setenv("SLURM_TMPDIR", str(tmp_path))
    actual = retrieve(parallel, "eurlex", baseline="bm25")
    assert not list(tmp_path.glob("bm25-search-*"))
    assert file_digest(index / "index.sqlite") == before
    assert reference != actual
    assert list(rows(actual / "run.parquet")) == list(rows(reference / "run.parquet"))
    for f in reference.glob("*.trec"):
        assert (actual / f.name).read_bytes() == f.read_bytes()
    assert candidate_ids(actual) == candidate_ids(reference)
    assert read_json(actual / "manifest.json")["candidate_depth"] == 1000
    timings = list(rows(actual / "timings.parquet"))
    assert {r["batch_queries_searched"] for r in timings} == {1, 2}
    assert {r["batch_start"] for r in timings} == {0, 2, 4}
    for r in timings:
        assert (
            r["retrieval_seconds_amortized"]
            == r["batch_wall_seconds"] / r["batch_queries_searched"]
        )
    reports = [evaluate(c, "eurlex", baseline="bm25") for c in [serial, parallel]]
    assert reports[0] != reports[1]
    left, right = (read_json(path / "report.json") for path in reports)
    assert left["metrics"] == right["metrics"]
    direct = retrieve(
        replace(parallel, cache_hybrid_candidates=False), "eurlex", "bge-m3", baseline="hybrid"
    )
    monkeypatch.setattr("clir_benchmark.pipeline.search_index", forbidden)
    cached = retrieve(parallel, "eurlex", "bge-m3", baseline="hybrid")
    assert list(rows(cached / "run.parquet")) == list(rows(direct / "run.parquet"))
    meta = read_json(cached / "manifest.json")
    assert meta["bm25_workers"] == 2
    assert meta["component_runs"] == {"dense": str(dense), "bm25": str(actual)}
    assert cached != run_path(serial, "eurlex", spec, baseline="hybrid")
    reranked = rerank(
        parallel, "eurlex", baseline="rerank-bm25", reranker_factory=FixtureReranker().factory
    )
    assert read_json(reranked / "manifest.json")["bm25_workers"] == 2
    assert reranked != run_path(serial, "eurlex", baseline="rerank-bm25")


@pytest.mark.parametrize(
    "baseline,refused", [("translate-bm25", False), ("hyde-bm25", False), ("hyde-bm25", True)]
)
def test_generation_reused_and_refusals_preserved(
    tmp_path, tokenizer, monkeypatch, baseline, refused
):
    config, _ = fixture_hyde(tmp_path, tokenizer)
    serial = replace(config, score_generation_refusals=True, cache_hybrid_candidates=True)
    parallel = replace(serial, bm25_workers=2)
    prepare_bm25(serial, "eurlex")
    if baseline == "translate-bm25":
        api = FixtureTranslator()
        prepare_translations(serial, "eurlex", "fr", translator_factory=api.factory)
        options = {"translation_language": "fr"}
    else:
        api = FixtureGenerator()
        prepare_hyde(serial, "eurlex", "fr", generator_factory=api.factory)
        options = {"hyde_language": "fr"}
    if refused:
        location, records, manifest = load_hyde(serial, "eurlex", "fr")
        records[0].update(text=None, status="provider_refused")
        monkeypatch.setattr(
            "clir_benchmark.pipeline.load_hyde", lambda *a: (location, records, manifest)
        )
    a, b = (retrieve(c, "eurlex", baseline=baseline, **options) for c in (serial, parallel))
    assert a != b
    assert len(api.calls) == 1
    assert list(rows(a / "run.parquet")) == list(rows(b / "run.parquet"))
    assert candidate_ids(a) == candidate_ids(b)
    if refused:
        assert not list(rows(b / "run.parquet"))
        assert all(
            r["batch_wall_seconds"] is r["retrieval_seconds_amortized"] is None
            for r in rows(b / "timings.parquet")
        )
        assert all(
            r["chunk_ids"] == [] and r["seconds"] is None for r in rows(b / "candidates.parquet")
        )
    else:
        assert list(rows(b / "run.parquet"))
        assert all(r["batch_queries_searched"] == 1 for r in rows(b / "timings.parquet"))


def test_worker_failure_does_not_publish_an_incomplete_run(tmp_path, tokenizer, monkeypatch):
    base, _ = prepare_fixture(tmp_path, tokenizer)
    config = replace(base, bm25_workers=2, cache_hybrid_candidates=True)
    prepare_bm25(config, "eurlex")
    dest = run_path(config, "eurlex", baseline="bm25")
    monkeypatch.setenv("SLURM_TMPDIR", str(tmp_path))
    # Malformed text reaches the child, which must return its exception.
    from clir_benchmark import pipeline

    def invalid_text(path, *args):
        for record in rows(path, *args):
            if path.name == "queries.parquet":
                record["question"] = None
            yield record

    with monkeypatch.context() as m:
        m.setattr(pipeline, "rows", invalid_text)
        with pytest.raises(ValidationError, match="BM25 queries"):
            retrieve(config, "eurlex", baseline="bm25")
    assert not dest.exists()
    assert not list(dest.parent.glob(f".{dest.name}-*"))
    assert not list(tmp_path.glob("bm25-search-*"))
    assert retrieve(config, "eurlex", baseline="bm25") == dest
