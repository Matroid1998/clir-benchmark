"""Read-only verification of a complete multicore BM25 run before switching jobs."""

from collections import defaultdict
from dataclasses import asdict
from math import isfinite

from clir_benchmark.artifacts import rows
from clir_benchmark.errors import ValidationError
from clir_benchmark.hyde import load_hyde
from clir_benchmark.lexical import bm25_path, bm25_scoring
from clir_benchmark.metrics import aggregate, score_query
from clir_benchmark.pipeline import run_path
from clir_benchmark.translation import load_translations
from clir_benchmark.util import file_digest, read_json


def _check(condition, message):
    if not condition:
        raise ValidationError(message)


def _key(row):
    return row["setting_id"], row["query_id"]


def _require_fields(row, expected, source):
    for name, value in expected.items():
        if name not in row or row[name] != value:
            raise ValidationError(f"Unexpected {name} in {source}")


def _inputs(config, job, result, settings, relevance):
    corpus, baseline, language = job["corpus"], job["baseline"], job["language"]
    _check(
        job["stage"] == "bm25"
        and baseline in {"bm25", "translate-bm25", "hyde-bm25"}
        and (language is None) == (baseline == "bm25")
        and config.bm25_workers > 1
        and config.retrieval_unit == "chunk"
        and config.cache_hybrid_candidates,
        "Expected a multicore BM25 candidate run",
    )
    translation = language if baseline == "translate-bm25" else None
    hyde = language if baseline == "hyde-bm25" else None
    run = run_path(
        config, corpus, baseline=baseline, translation_language=translation, hyde_language=hyde
    )
    report = config.output_dir / "reports" / corpus / run.name
    identity = dict(corpus=corpus, baseline=baseline, bm25_workers=config.bm25_workers)
    _require_fields(
        result,
        dict(**identity, alias=None, language=language, run=str(run), report=str(report)),
        "worker receipt",
    )
    index = bm25_path(config, corpus)
    fingerprint = read_json(config.corpus_dir(corpus) / "manifest.json")["corpus_fingerprint"]
    index_manifest = read_json(index / "manifest.json")
    _check(index_manifest["corpus_fingerprint"] == fingerprint, "Mismatched BM25 index")
    records, translation_meta, hyde_meta = [], None, None
    if translation:
        _, records, translation_meta = load_translations(config, corpus, translation)
    if hyde:
        _, records, hyde_meta = load_hyde(config, corpus, hyde)
    refused = {r["id"] for r in records if r.get("status") == "provider_refused"}
    manifest = read_json(run / "manifest.json")
    _require_fields(
        manifest,
        dict(
            **identity,
            model=None,
            settings=settings,
            relevance_hash=config.relevance_key(corpus),
            query_fingerprint=relevance["query_fingerprint"],
            corpus_fingerprint=fingerprint,
            lexical_index={"path": str(index), "manifest": index_manifest},
            bm25=bm25_scoring(config.bm25),
            runtime=asdict(config.runtime),
            candidate_depth=config.hybrid.candidate_k,
            top_k=100,
            translation_language=translation,
            translation=translation_meta,
            similarity="bm25_float64",
            tie_break="chunk_id_ascending",
        ),
        "run manifest",
    )
    _check(manifest.get("hyde") == hyde_meta, "Unexpected HyDE input")
    if language and config.score_generation_refusals:
        _require_fields(
            manifest,
            dict(refused_query_policy="empty_ranking", refused_query_count=len(refused)),
            "run manifest",
        )
    summary = read_json(report / "report.json")
    _require_fields(
        summary,
        dict(
            corpus=corpus,
            baseline=baseline,
            model=None,
            run=manifest,
            settings=settings,
            candidate_selection=relevance,
            translation_language=translation,
        ),
        "report",
    )
    _check(
        summary.get("output_language") == manifest.get("output_language") == hyde,
        "Unexpected HyDE language",
    )
    return run, report, summary, {r["id"]: r for r in records}, refused


def _timing(timing, candidate, record, start, searched, refused, wall):
    key = _key(candidate)
    _check(
        timing["batch_start"] == start and timing["batch_queries_searched"] == searched,
        f"Unexpected query batch for {key}",
    )
    duration = timing["batch_wall_seconds"]
    if refused:
        _check(not candidate["chunk_ids"] and duration is None, f"Nonempty refusal for {key}")
        seconds = None
    else:
        _check(
            duration is not None
            and isfinite(duration)
            and duration >= 0
            and (wall is None or wall == duration),
            f"Invalid batch duration for {key}",
        )
        wall = duration
        seconds = duration / searched
    _check(
        timing["retrieval_seconds_amortized"]
        == candidate["seconds"]
        == record["retrieval_seconds_amortized"]
        == seconds,
        f"Inconsistent search times for {key}",
    )
    return wall


def _ranking(key, ids, rankings):
    previous = None
    for rank, chunk in enumerate(ids[:100], 1):
        row = next(rankings, None)
        _check(
            row and _key(row) == key and row["rank"] == rank and row["chunk_id"] == chunk,
            f"Ranking differs from candidate prefix for {key}",
        )
        score = row["score"]
        _check(
            score is not None
            and isfinite(score)
            and score > 0
            and (previous is None or previous < (-score, chunk)),
            f"Invalid score or tie order for {key}",
        )
        previous = (-score, chunk)


def verify_result(config, job, result, selection):
    """Check every eligible query, streaming candidates, timings and ranking rows in lockstep."""
    corpus, baseline, language = job["corpus"], job["baseline"], job["language"]
    rel = config.relevance_dir(corpus)
    settings = read_json(rel / "settings.json")
    run, report, summary, generated, refusals = _inputs(
        config, job, result, settings, read_json(rel / "manifest.json")
    )
    selected = set(selection["selected_ids"])
    eligible = {}
    by_setting = defaultdict(list)
    for r in rows(rel / "eligibility.parquet"):
        setting, qid = key = _key(r)
        if r["status"] == "eligible" and settings[setting]["status"] == "ready":
            _check(key not in eligible, f"Duplicate eligible query {key}")
            eligible[key] = set(r["required_source_ids"])
            by_setting[setting].append(qid)
    _check(
        len(selected) == len(selection["selected_ids"])
        and selected == {q for _, q in eligible}
        and len(eligible) == selection["eligible"] > 0,
        "Unexpected eligibility cohort",
    )
    if language:
        _check(generated.keys() == selected, "Unexpected generation cohort")
    qrels = defaultdict(lambda: defaultdict(set))
    for r in rows(rel / "qrels.parquet"):
        _check(r["relevance"] == 1, "Invalid binary qrel")
        qrels[_key(r)][r["chunk_id"]].add(r["required_source_id"])
    _check(qrels.keys() == eligible.keys(), "Unexpected qrel cohort")
    per_query = read_json(report / "per_query.json")
    scores = {_key(r): r for r in per_query}
    _check(
        len(scores) == len(per_query) and scores.keys() == eligible.keys(),
        "Unexpected per-query report cohort",
    )
    candidates = rows(run / "candidates.parquet")
    timings = rows(run / "timings.parquet")
    rankings = rows(run / "run.parquet")
    size = config.runtime.query_batch_size
    ranked = refused_settings = 0
    for setting, info in settings.items():
        ids = sorted(by_setting[setting])
        for start in range(0, len(ids), size):
            batch = ids[start : start + size]
            searched = sum(q not in refusals for q in batch)
            wall = None
            for qid in batch:
                key = setting, qid
                candidate, timing = next(candidates, None), next(timings, None)
                _check(
                    candidate and timing and _key(candidate) == _key(timing) == key,
                    f"Missing or misordered candidates or timings for {key}",
                )
                chunks = candidate["chunk_ids"]
                _check(
                    isinstance(chunks, list)
                    and len(chunks) <= config.hybrid.candidate_k
                    and all(isinstance(c, str) and c for c in chunks)
                    and len(set(chunks)) == len(chunks),
                    f"Invalid candidates for {key}",
                )
                record = scores[key]
                refused = qid in refusals
                refused_settings += int(refused)
                wall = _timing(timing, candidate, record, start, searched, refused, wall)
                _ranking(key, chunks, rankings)
                ranked += min(len(chunks), 100)
                _require_fields(
                    record,
                    dict(
                        corpus=corpus,
                        baseline=baseline,
                        model=None,
                        translation_language=language if baseline == "translate-bm25" else None,
                        regime=info["kind"],
                        target_languages=",".join(info["target_languages"]),
                        source_count=len(eligible[key]),
                        metrics=score_query(chunks[:100], qrels[key], eligible[key]),
                    ),
                    f"per-query report {key}",
                )
                if language:
                    prefix = "translation" if baseline == "translate-bm25" else "generation"
                    source = generated[qid]
                    _check(
                        record[f"{prefix}_status"] == source.get("status", "generated")
                        and record[f"{prefix}_request_key"] == source["request_key"]
                        and record[f"{prefix}_attempts"] == source["attempts"]
                        and record[f"{prefix}_seconds"] == source[f"{prefix}_seconds"]
                        and record[f"{prefix}_cost_usd"] == source["estimated_cost_usd"]
                        and record[f"{prefix}_api_cost_usd"] == source.get("api_cost_usd"),
                        f"Inconsistent generation accounting for {key}",
                    )
                    if prefix == "generation":
                        _check(
                            record["output_language"] == language, f"Wrong HyDE language for {key}"
                        )
    _check(
        all(next(stream, None) is None for stream in (candidates, timings, rankings)),
        "Trailing candidate, timing or ranking rows",
    )
    _check(aggregate(per_query) == summary["metrics"], "Report aggregate metrics differ")
    files = [
        run / name
        for name in ("manifest.json", "run.parquet", "timings.parquet", "candidates.parquet")
    ]
    files.extend([report / "report.json", report / "per_query.json"])
    return {
        "questions": len(selected),
        "eligible": len(eligible),
        "candidate_rows": len(eligible),
        "ranking_rows": ranked,
        "refused_settings": refused_settings,
        "bm25_workers": config.bm25_workers,
        "sha256": {p.name: file_digest(p) for p in files},
    }
