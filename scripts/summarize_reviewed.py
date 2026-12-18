"""Aggregate observed per-query rows. This stage never searches or loads a model."""

import csv
from collections import defaultdict
from pathlib import Path

from reviewed_un_history import historical_rows
from submit_reviewed_retrieval import DEFAULT_CONFIG

from clir_benchmark.errors import ValidationError
from clir_benchmark.translation import nullable_sum
from clir_benchmark.util import digest, file_digest, new_directory, read_json, write_json


def control(mode, alias, language):
    if mode.startswith("rerank-"):
        return mode.removeprefix("rerank-"), alias, language
    if mode.startswith(("translate-", "hyde-")):
        return mode.split("-")[-1], alias, None
    if mode == "hybrid":
        return "dense", alias, None
    if mode == "dense":
        return "bm25", None, None
    return None


def selected_rows(records, ids, count, result):
    keys = set()
    for row in records:
        key = row["setting_id"], row["query_id"]
        if (
            key in keys
            or (row["corpus"], row["baseline"], row["model"])
            != (result["corpus"], result["baseline"], result["alias"])
            or (row.get("translation_language") or row.get("output_language")) != result["language"]
        ):
            raise ValidationError(f"Mismatched or repeated row {key} for {result['run']}")
        keys.add(key)
    if len(keys) != count or {q for _, q in keys} != set(ids):
        raise ValidationError(f"Unexpected cohort in {result['run']}")
    return keys


def measure(row, mode):
    # Unused stages contribute no work. Absent observations for used stages stay unknown.
    backend = mode.removeprefix("rerank-")
    parts = {"retrieval": row.get("retrieval_seconds_amortized")}
    if not backend.endswith("bm25"):
        parts["encoding"] = row.get("query_encoding_seconds_amortized")
    if backend.startswith("translate-"):
        parts["translation"] = row.get("translation_seconds")
    if backend.startswith("hyde-"):
        parts["hyde"] = row.get("generation_seconds")
    if mode.startswith("rerank-"):
        parts["reranking"] = row.get("reranking_seconds_amortized")
    return parts


def accumulate(records, mode, costs):
    cohorts = defaultdict(list)
    for row in records:
        cohorts[row["setting_id"]].append(row)
        for prefix in ("generation", "translation"):
            key = row.get(prefix + "_request_key")
            if key:
                fields = (
                    "attempts",
                    "input_tokens",
                    "output_tokens",
                    "cached_input_tokens",
                    "api_cost_usd",
                    "cost_usd",
                    "seconds",
                )
                entry = {n: row.get(f"{prefix}_{n}") for n in fields}
                previous = costs.setdefault((prefix, key), entry)
                if previous != entry:
                    raise ValidationError(f"Inconsistent accounting for {prefix} {key}")
    results = {}
    for setting, group in cohorts.items():
        n = len(group)
        metrics = {
            name: sum(row["metrics"][name] for row in group) / n for name in group[0]["metrics"]
        }
        parts = [measure(row, mode) for row in group]
        timing = {}
        for name in parts[0]:
            values = [r[name] for r in parts]
            total = nullable_sum(values)
            timing[name + "_seconds_mean"] = None if total is None else total / n
        timing["estimated_pipeline_seconds_mean"] = nullable_sum(timing.values())
        results[setting] = {
            "queries": n,
            "regime": group[0]["regime"],
            "metrics": metrics,
            **timing,
        }
    return results


def accounting(costs):
    result = {}
    for prefix in ("translation", "generation"):
        entries = [v for (label, _), v in costs.items() if label == prefix]
        if entries:
            result[prefix] = {"unique_requests": len(entries)}
            for name in entries[0]:
                values = [e[name] for e in entries]
                result[prefix][name] = {
                    "total": nullable_sum(values),
                    "observed_subtotal": sum(x for x in values if x is not None)
                    if any(x is not None for x in values)
                    else None,
                    "unknown_requests": values.count(None),
                }
    return result


def bm25_worker_count(result, manifest):
    """Resolve the actual component allocation, including old single-process results."""
    if not result["baseline"].endswith(("bm25", "hybrid")):
        return None
    sources = [result, manifest, manifest.get("parent_manifest") or {}]
    values = [s["bm25_workers"] for s in sources if "bm25_workers" in s]
    if any(type(n) is not int or n < 1 for n in values) or len(set(values)) > 1:
        raise ValidationError(f"Inconsistent BM25 worker counts for {result['run']}")
    return values[0] if values else 1


def compare(summaries, workers=None):
    for (scope, corpus, mode, alias, language), settings in summaries.items():
        reference = control(mode, alias, language)
        other = summaries.get((scope, corpus, *reference)) if reference else None
        for setting, values in sorted(settings.items()):
            row = {
                "cohort": scope,
                "corpus": corpus,
                "baseline": mode,
                "model": alias,
                "language": language,
                "setting_id": setting,
                "control": reference[0] if other else None,
                **{k: v for k, v in values.items() if k != "metrics"},
                **values["metrics"],
            }
            if workers:
                count = workers.get((corpus, mode, alias, language))
                control_count = workers.get((corpus, *reference)) if other else None
                row.update(
                    bm25_workers=count,
                    control_bm25_workers=control_count,
                    bm25_worker_mismatch=(count or 1) != (control_count or 1) if other else None,
                    historical_bm25_workers=1 if scope == "combined" and count else None,
                )
            if other:
                prior = other[setting]
                if prior["queries"] != values["queries"]:
                    raise ValidationError(f"Unmatched comparison for {setting}")
                for name, value in values["metrics"].items():
                    row["delta_" + name] = value - prior["metrics"][name]
                k = "estimated_pipeline_seconds_mean"
                if values[k] is not None and prior[k] is not None:
                    row["delta_" + k] = values[k] - prior[k]
            yield row


def summarize(campaign, config_path=None):
    state = campaign / "job_status/retrieval"
    plan = read_json(state / "plan.json")
    config_path = config_path or campaign / "project" / DEFAULT_CONFIG
    if plan["configuration_sha256"] != file_digest(config_path):
        raise ValidationError("Plan does not match deployed configuration")
    inputs = read_json(campaign / "inputs/selection.json")
    retained = (
        read_json(campaign / "generations/december/cohort.json")["un"]["retained"]
        if "un" in plan["corpora"]
        else []
    )
    summaries, sources, cohorts, costs, workers = {}, {}, {}, {}, {}
    for i, filename in enumerate(plan["results"]):
        r = read_json(state / filename)
        c, b, m, lang = r["corpus"], r["baseline"], r["alias"], r["language"]
        if c not in plan["corpora"]:
            raise ValidationError(f"Unexpected corpus {c} in {filename}")
        run = Path(r["run"])
        meta = read_json(run / "manifest.json")
        report = Path(r["report"]) / "per_query.json"
        records = read_json(report)
        keys = selected_rows(records, inputs[c]["selected_ids"], inputs[c]["eligible"], r)
        identity = (c, b, m, lang)
        if ("current", *identity) in summaries:
            raise ValidationError(f"Duplicate result {identity}")
        signature = (
            meta["corpus_fingerprint"],
            meta["relevance_hash"],
            meta["query_fingerprint"],
            keys,
        )
        if cohorts.setdefault(c, signature) != signature:
            raise ValidationError(f"Evaluation cohort mismatch for {identity}")
        summaries[("current", *identity)] = accumulate(records, b, costs)
        sources[filename] = {**r, "per_query_sha256": file_digest(report), "history": None}
        if count := bm25_worker_count(r, meta):
            workers[identity] = count
            if count > 1:
                sources[filename]["bm25_workers"] = count
        if c == "un":
            old = historical_rows(campaign, meta, b, m, lang)
            if old is not None:
                previous, prior = old
                old_keys = selected_rows(prior, retained, len(retained) * 7, r)
                if keys & old_keys or set(retained) & set(inputs[c]["selected_ids"]):
                    raise ValidationError("Overlapping UN cohorts")
                summaries[("combined", *identity)] = accumulate(prior + records, b, costs)
                sources[filename]["history"] = str(previous)
        if i % 25 == 0:
            print("Summarized", i + 1, filename, flush=True)
    parallel = any(n > 1 for n in workers.values())
    data = list(compare(summaries, workers if parallel else None))
    output = campaign / "summary"
    counts = {
        "evaluated": len(sources),
        "combined_un": len(summaries) - len(sources),
        "setting_rows": len(data),
    }
    manifest = {
        **counts,
        "config_sha256": file_digest(config_path),
        "plan_sha256": digest(plan),
        "accounting": accounting(costs),
        "sources": sources,
        "method": "Current means the scheduled cohort. Combined adds disjoint prior UN questions. "
        "Each row averages matched eligible questions in one setting. Deltas subtract the matching "
        "control, using the reranker's full 100-candidate parent. Times sum recorded generation and "
        "amortized encoding, retrieval and reranking. No measured end-to-end time is inferred. "
        "API accounting counts each original request once across all included cohorts. Missing "
        "prices and measurements remain unknown. Local compute is unpriced.",
    }
    if parallel:
        manifest["method"] += (
            " BM25 worker counts refer to the current search or its saved component. "
            "Historical UN searches used one worker. Parallel BM25 times are batch wall "
            "time per searched query. When bm25_worker_mismatch is true, differences in "
            "the pipeline time estimates also reflect parallel execution."
        )
    if output.exists():
        if read_json(output / "manifest.json") != manifest:
            raise ValidationError("Summary already exists with other inputs")
    else:
        with new_directory(output) as temp:
            with (temp / "settings.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=list(dict.fromkeys(k for row in data for k in row))
                )
                writer.writeheader()
                writer.writerows(data)
            write_json(temp / "manifest.json", manifest)
    return counts
