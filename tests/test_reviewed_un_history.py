import runpy
from copy import deepcopy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from clir_benchmark.config import VERIFIED_OVERLAP_POLICY
from clir_benchmark.errors import ValidationError
from clir_benchmark.util import digest, write_json

history = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/reviewed_un_history.py")
)
historical_rows = history["historical_rows"]


def table(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(items), path)


@pytest.fixture
def history_case(tmp_path):
    directory = tmp_path / history["SHARED"] / "artifacts/relevance/un/old"
    settings = {
        "pair": {
            "id": "pair",
            "status": "ready",
            "kind": "pairwise",
            "query_language": "en",
            "target_languages": ["es"],
            "counts": {"eligible": 2},
        }
    }
    common = {"corpus": "un", "corpus_fingerprint": "unchanged", "query_fingerprint": "old"}
    write_json(directory / "settings.json", settings)
    write_json(
        directory / "manifest.json",
        {
            **common,
            "config_hash": "old",
            "relevance_basis": VERIFIED_OVERLAP_POLICY,
        },
    )
    keys = [{"setting_id": "pair", "query_id": q} for q in ("one", "two")]
    table(
        directory / "eligibility.parquet",
        [{**key, "status": "eligible", "required_source_ids": ["src"]} for key in keys],
    )
    table(
        directory / "qrels.parquet",
        [{**key, "chunk_id": "answer", "required_source_id": "src"} for key in keys],
    )
    table(
        directory / "queries.parquet",
        [
            {
                "id": key["query_id"],
                "question_language": "en",
                "generator_model_id": "gen",
                "persona": "student",
                "metadata_json": "{}",
            }
            for key in keys
        ],
    )
    manifest = {**common, "settings": settings, "relevance_hash": "old", "top_k": 100}
    return tmp_path / "new", keys, manifest


@pytest.mark.parametrize("mode", ["translate-bm25", "hyde-bm25"])
def test_missing_transformed_bm25_scores_include_empty_rankings_and_costs(history_case, mode):
    campaign, keys, manifest = history_case
    root = campaign.parent / history["TRANSFORMED"] / "artifacts"
    run = root / "runs/un/bm25"
    translated = mode == "translate-bm25"
    language = "es" if translated else "question-language"
    prefix = "translation" if translated else "generation"
    outputs = [
        {
            "id": key["query_id"],
            "language": "es" if translated else "en",
            "text": None if i else "evidence",
            "status": "provider_refused" if i else "generated",
            "estimated_cost_usd": None if i else 0.005,
            f"{prefix}_seconds": 1.2,
            "requested_model": "gen",
            "returned_model": "gen",
            "api_cost_usd": None,
            "request_key": str(i),
            "attempts": 2,
            "input_tokens": 20,
            "cached_input_tokens": 5,
            "output_tokens": 10,
        }
        for i, key in enumerate(keys)
    ]
    stage = "translation" if translated else "hyde"
    fingerprint = "query_fingerprint" if translated else "passage_fingerprint"
    generation = {
        "configuration": {"model": "gen"},
        "prompt_fingerprint": "prompt",
        "query_count": 2,
        fingerprint: digest([(r["id"], r["language"], r["text"]) for r in outputs]),
    }
    manifest.update(
        {
            "baseline": mode,
            "model": None,
            "bm25": {"k1": 1.2},
            ("translation_language" if translated else "output_language"): language,
            stage: generation,
        }
    )
    directory = root / ("translations" if translated else "hyde") / "un" / language / "assembled"
    write_json(directory / "manifest.json", generation)
    table(directory / ("queries.parquet" if translated else "passages.parquet"), outputs)
    write_json(run / "manifest.json", manifest)
    table(
        run / "run.parquet",
        [{**keys[0], "rank": 1, "chunk_id": "other"}, {**keys[0], "rank": 2, "chunk_id": "answer"}],
    )
    table(
        run / "timings.parquet",
        [{**key, "retrieval_seconds_amortized": None if i else 0.2} for i, key in enumerate(keys)],
    )

    current = deepcopy(manifest)
    current["query_fingerprint"] = "new"
    current["settings"]["pair"]["counts"]["eligible"] = 1
    current[stage][fingerprint] = "new"
    path, records = historical_rows(campaign, current, mode, None, language)
    assert path == run
    assert not (root / "reports").exists()
    assert records[0]["metrics"]["MRR@10"] == 0.5
    assert records[0]["retrieval_seconds_amortized"] == 0.2
    assert records[0][f"{prefix}_cost_usd"] == 0.005
    assert records[0][f"{prefix}_attempts"] == 2
    assert records[1][f"{prefix}_cost_usd"] is None
    assert records[1]["metrics"]["Recall@100"] == 0.0
    assert records[1]["retrieval_seconds_amortized"] is None
    current[stage]["configuration"]["model"] = "different"
    with pytest.raises(ValidationError, match="Incompatible UN"):
        historical_rows(campaign, current, mode, None, language)
    table(run / "run.parquet", [{**keys[0], "rank": 2, "chunk_id": "answer"}])
    with pytest.raises(ValidationError, match="ranking"):
        historical_rows(campaign, manifest, mode, None, language)


def test_reuses_original_reranks_and_checks_parent_parameters(history_case):
    campaign, keys, manifest = history_case
    root = campaign.parent / history["SHARED"] / "artifacts"
    run = root / "runs/un/score"
    model = {"alias": "encoder", "revision": "pinned"}
    parent = {**manifest, "model": model, "baseline": "dense", "candidate_depth": 1000}
    manifest.update(
        {
            "baseline": "rerank-dense",
            "model": model,
            "parent_manifest": parent,
            "reranker": {"revision": "pinned"},
        }
    )
    write_json(run / "manifest.json", manifest)
    records = [
        {**key, "model": "encoder", "baseline": "rerank-dense", "corpus": "un"} for key in keys
    ]
    report = root / "reports/un/score/per_query.json"
    write_json(report, records)
    args = ("rerank-dense", "encoder", None)
    assert historical_rows(campaign, manifest, *args) == (run, records)
    for field, value in (
        ("corpus_fingerprint", "mismatch"),
        ("reranker", {"revision": "wrong"}),
        ("parent_manifest", {**parent, "candidate_depth": 10}),
    ):
        with pytest.raises(ValidationError, match="Incompatible UN"):
            historical_rows(campaign, {**manifest, field: value}, *args)
    write_json(report, [records[0], records[0]])
    with pytest.raises(ValidationError, match="Mismatched historical"):
        historical_rows(campaign, manifest, *args)
    assert historical_rows(campaign, {}, "rerank-translate-dense", "encoder", "es") is None
    assert (
        historical_rows(campaign, {}, "rerank-hyde-dense", "encoder", "question-language") is None
    )
