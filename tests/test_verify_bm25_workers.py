import importlib.util
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_hyde import FixtureGenerator
from test_hyde_pipeline import fixture_hyde
from test_translation import FixtureTranslator

from clir_benchmark.artifacts import rows
from clir_benchmark.errors import ValidationError
from clir_benchmark.hyde import load_hyde, prepare_hyde
from clir_benchmark.lexical import prepare_bm25
from clir_benchmark.pipeline import evaluate, retrieve
from clir_benchmark.translation import prepare_translations
from clir_benchmark.util import file_digest, read_json, write_json

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/verify_bm25_workers.py"
SPEC = importlib.util.spec_from_file_location("verify_bm25_workers", SCRIPT)
verifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verifier)


def _fixture(tmp_path, tokenizer, monkeypatch, baseline, refused=False):
    config, _ = fixture_hyde(tmp_path, tokenizer)
    config = replace(
        config, bm25_workers=2, cache_hybrid_candidates=True, score_generation_refusals=True
    )
    corpus = "eurlex"
    language = None if baseline == "bm25" else "fr"
    options = {}
    prepare_bm25(config, corpus)
    if baseline == "translate-bm25":
        options["translation_language"] = language
        prepare_translations(
            config, corpus, language, translator_factory=FixtureTranslator().factory
        )
    if baseline == "hyde-bm25":
        options["hyde_language"] = language
        prepare_hyde(config, corpus, language, generator_factory=FixtureGenerator().factory)
        if refused:
            table, records, meta = load_hyde(config, corpus, language)
            records[0].update(text=None, status="provider_refused")

            def refusal(*args):
                return table, records, meta

            monkeypatch.setattr("clir_benchmark.pipeline.load_hyde", refusal)
            monkeypatch.setattr(verifier, "load_hyde", refusal)
    run = retrieve(config, corpus, baseline=baseline, **options)
    report = evaluate(config, corpus, baseline=baseline, **options)
    job = dict(corpus=corpus, baseline=baseline, language=language, stage="bm25", aliases=[None])
    result = dict(
        corpus=corpus,
        baseline=baseline,
        language=language,
        alias=None,
        bm25_workers=2,
        run=str(run),
        report=str(report),
    )
    eligible = [
        r
        for r in rows(config.relevance_dir(corpus) / "eligibility.parquet")
        if r["status"] == "eligible"
    ]
    selection = dict(selected_ids=sorted({r["query_id"] for r in eligible}), eligible=len(eligible))

    def forbidden(*args, **kwargs):
        pytest.fail("verification must not run another search")

    monkeypatch.setattr("clir_benchmark.pipeline.search_index", forbidden)
    return config, job, result, selection


@pytest.mark.parametrize(
    ("baseline", "refused"),
    [("bm25", False), ("translate-bm25", False), ("hyde-bm25", False), ("hyde-bm25", True)],
)
def test_verified_multicore_receipt(tmp_path, tokenizer, monkeypatch, baseline, refused):
    args = _fixture(tmp_path, tokenizer, monkeypatch, baseline, refused)
    _, _, result, selection = args
    receipt = verifier.verify_result(*args)
    assert receipt["eligible"] == receipt["candidate_rows"] == selection["eligible"]
    assert receipt["refused_settings"] == (receipt["eligible"] if refused else 0)
    assert receipt["bm25_workers"] == 2
    assert receipt["ranking_rows"] == len(list(rows(Path(result["run"]) / "run.parquet")))
    assert len(receipt["sha256"]) == 6
    for name, sha in receipt["sha256"].items():
        source = "report" if name in ("report.json", "per_query.json") else "run"
        assert sha == file_digest(Path(result[source]) / name)
    if refused:
        path = Path(result["run"]) / "candidates.parquet"

        def alter(records):
            records[0]["chunk_ids"] = ["bogus"]

        _rewrite(path, alter)
        with pytest.raises(ValidationError, match="refusal"):
            verifier.verify_result(*args)


def _rewrite(path, change):
    table = pq.read_table(path)
    data = table.to_pylist()
    change(data)
    pq.write_table(pa.Table.from_pylist(data, schema=table.schema), path)


def test_verification_rejects_stale_metadata_or_corruption(tmp_path, tokenizer, monkeypatch):
    args = _fixture(tmp_path, tokenizer, monkeypatch, "bm25")
    config, job, result, selection = args
    with pytest.raises(ValidationError, match="worker receipt"):
        verifier.verify_result(config, job, dict(result, bm25_workers=1), selection)
    with pytest.raises(ValidationError, match="eligibility cohort"):
        verifier.verify_result(config, job, result, dict(selection, eligible=1))
    run = Path(result["run"])
    report = Path(result["report"])
    for filename, alter, message in [
        ("candidates.parquet", lambda x: x.pop(), "misordered"),
        ("candidates.parquet", lambda x: x[0].update(chunk_ids=["a", "a"]), "Invalid candidates"),
        ("timings.parquet", lambda x: x[0].update(batch_wall_seconds=None), "duration"),
        ("timings.parquet", lambda x: x[0].update(batch_queries_searched=0), "query batch"),
        ("run.parquet", lambda x: x[0].update(chunk_id="unrelated"), "candidate prefix"),
        ("run.parquet", lambda x: x[0].update(score=float("nan")), "Invalid score"),
        ("run.parquet", lambda x: x.append(x[0]), "Trailing"),
    ]:
        file = run / filename
        original = file.read_bytes()
        _rewrite(file, alter)
        with pytest.raises(ValidationError, match=message):
            verifier.verify_result(*args)
        file.write_bytes(original)
    for path, alter, message in [
        (run / "manifest.json", lambda m: m.update(candidate_depth=100), "candidate_depth"),
        (run / "manifest.json", lambda m: m.update(bm25_workers=1), "bm25_workers"),
        (run / "manifest.json", lambda m: m.update(corpus_fingerprint="bad"), "corpus_fingerprint"),
        (report / "per_query.json", lambda m: m.pop(), "report cohort"),
        (report / "per_query.json", lambda m: m[0].update(metrics={}), "metrics"),
        (report / "report.json", lambda m: m.update(metrics={}), "aggregate"),
    ]:
        original = read_json(path)
        changed = read_json(path)
        alter(changed)
        write_json(path, changed)
        with pytest.raises(ValidationError, match=message):
            verifier.verify_result(*args)
        write_json(path, original)
