"""Recover matching November UN scores without modifying the historical campaigns."""

from collections import defaultdict
from functools import lru_cache
from itertools import groupby
from pathlib import Path

from clir_benchmark.artifacts import rows
from clir_benchmark.config import VERIFIED_OVERLAP_POLICY
from clir_benchmark.errors import ValidationError
from clir_benchmark.metrics import score_query
from clir_benchmark.util import digest, object_field, read_json

SHARED = "narval-20261119-shared-indexes"
TRANSFORMED = "narval-20261120-transformed-retrieval"


def _identity(manifest):
    language = manifest.get("translation_language") or manifest.get("output_language")
    return manifest["baseline"], (manifest.get("model") or {}).get("alias"), language


def _parameters(manifest):
    """Compare retrieval settings while excluding query counts, paths and measured work."""
    fields = (
        "corpus",
        "corpus_fingerprint",
        "baseline",
        "model",
        "similarity",
        "top_k",
        "runtime",
        "tie_break",
        "candidate_depth",
        "bm25",
        "fusion",
        "translation_language",
        "output_language",
        "bm25_input",
        "search_vector_source",
        "search_encoder_kind",
        "refused_query_policy",
        "parent_baseline",
        "query_policy",
        "candidate_k",
        "reranker",
        "scoring",
        "tie_policy",
    )
    params = {field: manifest.get(field) for field in fields}
    params["retrieval_unit"] = manifest.get("retrieval_unit", "chunk")
    params["settings"] = {
        key: [setting[k] for k in ("kind", "query_language", "target_languages")]
        for key, setting in manifest["settings"].items()
    }
    for stage in ("translation", "hyde"):
        if manifest.get(stage):
            params[stage] = {k: manifest[stage][k] for k in ("configuration", "prompt_fingerprint")}
    if manifest["baseline"].startswith("rerank-"):
        params["parent"] = _parameters(manifest["parent_manifest"])
    return params


@lru_cache(maxsize=4)
def _runs(root):
    # Reranking manifests may contain a million individual score keys. Retain
    # only the comparison settings and historical judgment identities.
    index = {}
    for path in (root / "runs/un").glob("*/manifest.json"):
        manifest = read_json(path)
        key = _identity(manifest)
        if key in index or manifest["corpus"] != "un":
            raise ValidationError(f"Ambiguous historical UN run {key} in {root}")
        index[key] = (
            path.parent,
            _parameters(manifest),
            manifest["relevance_hash"],
            manifest["query_fingerprint"],
        )
        del manifest
    return index


def _key(row):
    return row["setting_id"], row["query_id"]


@lru_cache(maxsize=2)
def _judgments(directory):
    meta = read_json(directory / "manifest.json")
    if (
        meta["config_hash"] != directory.name
        or meta["corpus"] != "un"
        or meta["relevance_basis"] != VERIFIED_OVERLAP_POLICY
    ):
        raise ValidationError(f"Incompatible historical UN relevance: {directory}")
    settings = read_json(directory / "settings.json")
    eligible = {}
    for row in rows(directory / "eligibility.parquet"):
        key = _key(row)
        if row["status"] == "eligible" and settings[key[0]]["status"] == "ready":
            if key in eligible:
                raise ValidationError(f"Duplicate historical eligibility: {key}")
            eligible[key] = set(row["required_source_ids"])
    qrels = defaultdict(lambda: defaultdict(set))
    for row in rows(directory / "qrels.parquet"):
        qrels[_key(row)][row["chunk_id"]].add(row["required_source_id"])
    if not eligible or qrels.keys() != eligible.keys():
        raise ValidationError("Historical UN eligibility and qrels disagree")
    fields = ["id", "question_language", "generator_model_id", "persona", "metadata_json"]
    queries = {row["id"]: row for row in rows(directory / "queries.parquet", fields)}
    return meta, settings, eligible, qrels, queries


def _generation(root, manifest):
    """Recover the original measured work from the exact generation used by BM25."""
    translated = manifest["baseline"] == "translate-bm25"
    if translated:
        generation = manifest["translation"]
        directory = root / "translations/un" / manifest["translation_language"]
        table, fingerprint = "queries.parquet", "query_fingerprint"
    else:
        generation = manifest["hyde"]
        directory = root / "hyde/un" / manifest["output_language"]
        table, fingerprint = "passages.parquet", "passage_fingerprint"
    paths = [p.parent for p in directory.glob("*/manifest.json") if read_json(p) == generation]
    if len(paths) != 1:
        raise ValidationError(f"Expected one matching UN generation in {directory}")
    records = list(rows(paths[0] / table))
    outputs = {item["id"]: item for item in records}
    if (
        len(outputs) != len(records)
        or len(records) != generation["query_count"]
        or digest([(r["id"], r["language"], r["text"]) for r in records]) != generation[fingerprint]
    ):
        raise ValidationError(f"Corrupt historical generation in {paths[0]}")
    result = {}
    for query, record in outputs.items():
        prefix = "translation" if translated else "generation"
        result[query] = {
            "translation_language": manifest.get("translation_language"),
            "translation_status": "original",
            "translation_seconds": 0.0,
            "translation_cost_usd": 0.0,
            "query_encoding_seconds_amortized": None
            if record["status"] == "provider_refused"
            else 0.0,
            f"{prefix}_cost_usd": record["estimated_cost_usd"],
            f"{prefix}_seconds": record[f"{prefix}_seconds"],
            **{
                f"{prefix}_{field}": record[field]
                for field in (
                    "status",
                    "request_key",
                    "attempts",
                    "returned_model",
                    "api_cost_usd",
                    "input_tokens",
                    "cached_input_tokens",
                    "output_tokens",
                )
            },
            **(
                {"translation_requested_model": record["requested_model"]}
                if translated
                else {
                    "generation_model": record["requested_model"],
                    "output_language": manifest["output_language"],
                }
            ),
        }
    return result


def _score_bm25(root, run, settings, eligible, qrels, queries):
    manifest = read_json(run / "manifest.json")
    generation = _generation(root, manifest)
    timings = {}
    for row in rows(run / "timings.parquet"):
        key = _key(row)
        if key in timings:
            raise ValidationError(f"Duplicate historical BM25 timing: {key}")
        timings[key] = row["retrieval_seconds_amortized"]
    if timings.keys() != eligible.keys() or generation.keys() != queries.keys():
        raise ValidationError(f"Historical BM25 query coverage mismatch: {run}")

    # Score contiguous rankings as they are read. Empty rankings, including
    # refusals, have a timing row and must remain in the evaluation cohort.
    metrics = {}
    records = rows(run / "run.parquet", ["setting_id", "query_id", "rank", "chunk_id"])
    for key, group in groupby(records, _key):
        ranking = sorted((r["rank"], r["chunk_id"]) for r in group)
        if (
            key not in eligible
            or key in metrics
            or len(ranking) > manifest["top_k"]
            or any(rank != i for i, (rank, _) in enumerate(ranking, 1))
        ):
            raise ValidationError(f"Invalid historical BM25 ranking: {key}")
        metrics[key] = score_query([chunk for _, chunk in ranking], qrels[key], eligible[key])
    result = []
    for key, required in eligible.items():
        setting_id, query_id = key
        setting, query = settings[setting_id], queries[query_id]
        result.append(
            {
                "baseline": manifest["baseline"],
                "model": None,
                "corpus": "un",
                "setting_id": setting_id,
                "query_id": query_id,
                "regime": setting["kind"],
                "query_language": query["question_language"],
                "target_languages": ",".join(setting["target_languages"]),
                "generator": query["generator_model_id"],
                "persona": query["persona"],
                "source_count": len(required),
                "quality_audit_status": object_field(query["metadata_json"], "metadata").get(
                    "quality_audit_status"
                ),
                "retrieval_seconds_amortized": timings[key],
                **generation[query_id],
                "metrics": metrics.get(key) or score_query([], qrels[key], required),
            }
        )
    return result


def historical_rows(
    campaign: Path,
    current_manifest: dict,
    baseline: str,
    alias: str | None,
    language: str | None,
) -> tuple[Path, list[dict]] | None:
    """Return the matching historical run and its scores, or None for new rerank modes."""
    if baseline.startswith(("rerank-translate-", "rerank-hyde-")):
        return None
    transformed = baseline.startswith(("translate-", "hyde-"))
    root = campaign.parent / (TRANSFORMED if transformed else SHARED) / "artifacts"
    key = (baseline, alias, language)
    match = _runs(root).get(key)
    if not match:
        raise ValidationError(f"No historical UN result for {key}")
    run, previous, relevance_hash, fingerprint = match
    current = _parameters(current_manifest)
    if current != previous:
        changed = sorted(
            k for k in current.keys() | previous.keys() if current.get(k) != previous.get(k)
        )
        raise ValidationError(f"Incompatible UN run {key}, differing fields {changed}")
    relevance = campaign.parent / SHARED / "artifacts/relevance/un" / relevance_hash
    meta, settings, eligible, qrels, queries = _judgments(relevance)
    if (
        meta["corpus_fingerprint"] != current["corpus_fingerprint"]
        or meta["query_fingerprint"] != fingerprint
    ):
        raise ValidationError(f"Historical UN run disagrees with its judgments: {run}")
    report = root / "reports/un" / run.name / "per_query.json"
    if report.is_file():
        records = read_json(report)
    elif baseline in ("translate-bm25", "hyde-bm25"):
        records = _score_bm25(root, run, settings, eligible, qrels, queries)
    else:
        raise ValidationError(f"Missing historical UN evaluation: {report}")
    if (
        len(records) != len(eligible)
        or {_key(row) for row in records} != eligible.keys()
        or any(
            row["corpus"] != "un"
            or row["baseline"] != baseline
            or row["model"] != alias
            or (row.get("translation_language") or row.get("output_language")) != language
            for row in records
        )
    ):
        raise ValidationError(f"Mismatched historical UN evaluation: {run}")
    return run, records
