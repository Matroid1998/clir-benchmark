"""Export verified pairwise recall and timing from the saved Narval campaign."""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path


def cohort_hash(query_ids):
    return hashlib.sha256(json.dumps(sorted(query_ids)).encode()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def collect(campaign):
    state = campaign / "job_status"
    plan = load(state / "plan.json")
    for corpus, spec in plan["corpora"].items():
        relevance = Path(spec["relevance"])
        settings = load(relevance / "settings.json")
        for model, baseline in (lane for group in spec["lanes"] for lane in group):
            receipt = load(state / f"report-{corpus}-{baseline}-{model or 'lexical'}.json")
            comparison_dir = Path(receipt["comparison"])
            comparison = load(comparison_dir / "report.json")
            reranked_report = Path(comparison["reranked_report"])
            run = load(reranked_report / "report.json")["run"]
            parent_id = Path(receipt["parent_run"]).name
            reranker = comparison["reranker"]
            if (
                (comparison["corpus"], comparison["baseline"], comparison["model"])
                != (corpus, baseline, model)
                or reranker != plan["reranker"]
                or run["relevance_hash"] != relevance.name
                or run["parent_run"] != receipt["parent_run"]
                or Path(comparison["parent_report"]).name != parent_id
            ):
                raise ValueError(f"Unexpected run identity in {comparison_dir}")
            query_ids = defaultdict(list)
            for row in load(comparison_dir / "per_query.json"):
                query_ids[row["setting_id"]].append(row["query_id"])
            for row in comparison["settings"]:
                setting_id = row["setting_id"]
                regime = settings[setting_id]["kind"]
                if regime not in ("monolingual", "cross_language"):
                    continue
                ids = query_ids[setting_id]
                if len(ids) != row["query_count"] or len(ids) != len(set(ids)):
                    raise ValueError(f"Unexpected query counts for {comparison_dir}, {setting_id}")
                yield {
                    "corpus": corpus,
                    "baseline": baseline,
                    "model": model or "",
                    "setting_id": setting_id,
                    "regime": regime,
                    "query_language": row["query_language"],
                    "target_languages": row["target_languages"],
                    "query_count": row["query_count"],
                    "cohort_hash": cohort_hash(ids),
                    "qrels_hash": run["relevance_hash"],
                    "corpus_fingerprint": run["corpus_fingerprint"],
                    "parent_run_id": parent_id,
                    "run_id": reranked_report.name,
                    "comparison_id": comparison_dir.name,
                    "reranker_model": reranker["repo_id"],
                    "reranker_revision": reranker["revision"],
                    "candidate_k": reranker["candidate_k"],
                    "added_seconds": row["mean_added_component_seconds"],
                    "parent_seconds": row["mean_parent_component_seconds"],
                    "pipeline_component_seconds": row["mean_component_seconds"],
                    "gpu_cost_usd": row["mean_reranking_cost_usd"],
                    **{
                        f"{prefix}{k}": row[f"{metric}.Recall@{k}"]
                        for k in (10, 50)
                        for prefix, metric in (
                            ("recall", "reranked_metrics"),
                            ("control", "full_parent_metrics"),
                        )
                    },
                }


if __name__ == "__main__":
    rows = list(collect(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
