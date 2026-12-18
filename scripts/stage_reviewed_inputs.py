"""Stage pinned Narval inputs locally. Reuse files only after SHA-256 verification."""

import argparse
import hashlib
import json
import re
import shutil
import tarfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import pyarrow as pa
import pyarrow.parquet as pq

from clir_benchmark.config import load_config
from clir_benchmark.generation import nullable_sum, provider_cost_usd, provider_refused, token_usage
from clir_benchmark.hyde import hyde_summary
from clir_benchmark.translation import translation_summary
from clir_benchmark.util import digest, file_digest, read_json, write_json

COUNTS = {
    "chemistry": (3938, 2391, 12757),
    "eurlex": (3991, 2165, 19852),
    "un": (3992, 2294, 15859),
}


def fetch(url):
    with urlopen(url, timeout=120) as response:
        return response.read()


def request_work(attempts):
    costs = [provider_cost_usd(a["response"]) for a in attempts]
    usage = [token_usage(a["response"]) for a in attempts]
    return {
        "attempts": len(attempts),
        "failed_attempts": sum(a["status"] == "failed" for a in attempts),
        "provider_cost_usd": nullable_sum(costs),
        "priced_subtotal_usd": sum(c for c in costs if c is not None),
        "unpriced_attempts": costs.count(None),
        "seconds": nullable_sum(a["seconds"] for a in attempts),
        **{k: nullable_sum(u[k] for u in usage) for k in token_usage(None)},
    }


def request_history(source, family, row, seen):
    """Visit every physical attempt once, including lower-budget predecessors."""
    key = row["request_key"]
    if key is None:
        if row["status"] != "identity" or row["attempts"]:
            raise ValueError("Missing generation request")
        return []
    attempts = []
    pending = [key]
    while pending:
        item = pending.pop()
        if not re.fullmatch("[0-9a-f]{64}", item) or item in seen:
            raise ValueError(f"Invalid or duplicate request: {item}")
        seen.add(item)
        data = read_json(source / f"{family}_requests/{item}.json")
        history = data["attempts"]
        if (
            data["request_key"] != item
            or not history
            or data["status"] != history[-1]["status"]
            or any(a["status"] not in ("failed", "success") for a in history)
        ):
            raise ValueError(f"Incomplete request: {item}")
        if item == key:
            if row["status"] == "provider_refused":
                if data["status"] != "failed" or not provider_refused(history[-1]["response"]):
                    raise ValueError(f"Unverified refusal: {key}")
            elif data["status"] != "success" or data["text"] != row["text"]:
                raise ValueError(f"Response differs from generation: {key}")
        attempts.extend(history)
        pending.extend(data.get("prior_request_keys", []))
    if len(attempts) != row["attempts"]:
        raise ValueError(f"Inconsistent request history: {key}")
    return attempts


def generation_inventory(source, verified):
    plan = read_json(verified.with_name("plan.json"))
    if digest(plan) != verified.parent.name or not plan["lanes"]:
        raise ValueError("Missing or changed generation plan")
    cohort = read_json(source / "cohort.json")
    corpora, files, histories, statuses, seen = {}, [], {}, {}, {}
    for lane, row in zip(plan["lanes"], read_json(verified), strict=True):
        corpus, language = lane["corpus"], lane["language"]
        family = {"translate": "translation", "generate-hyde": "hyde"}[lane["stage"]]
        translate = family == "translation"
        folder = "translations" if translate else "hyde"
        relative = Path(*Path(row["path"]).parts[-4:])
        if (
            lane["stage"] != row["stage"]
            or lane["artifact"] != row["path"]
            or relative.parts[:3] != (folder, corpus, language)
            or ".." in relative.parts
        ):
            raise ValueError("Generation plan does not match the verified artifacts")
        manifest = source / relative / "manifest.json"
        table = source / relative / ("queries.parquet" if translate else "passages.parquet")
        if file_digest(manifest) != row["manifest_sha256"]:
            raise ValueError(f"Manifest changed: {manifest}")
        metadata = read_json(manifest)
        records = pq.read_table(table).to_pylist()
        summary = translation_summary if translate else hyde_summary
        fingerprint = "query_fingerprint" if translate else "passage_fingerprint"
        ids = set(cohort[corpus]["added"])
        if (
            len(records) != len(ids)
            or {r["id"] for r in records} != ids
            or len(records) != lane["question_count"]
            or len(records) != metadata["query_count"]
            or metadata["input_fingerprint"] != lane["input_fingerprint"]
            or metadata["prompt_fingerprint"] != lane["prompt_fingerprint"]
            or metadata[fingerprint]
            != digest([(r["id"], r["language"], r["text"]) for r in records])
            or metadata["summary"] != summary(records)
            or sum(r["request_key"] is not None for r in records) != lane["planned_calls"]
        ):
            raise ValueError(f"Invalid generation table: {table}")
        item = corpora.setdefault(
            corpus, dict(revision=cohort[corpus]["revision"], questions=len(ids))
        )
        stage = item.setdefault(family, {"tables": {}, "requests": 0})
        if language in stage["tables"]:
            raise ValueError("Duplicate generation table")
        stage["tables"][language] = {
            "file": str(table.relative_to(source)),
            "sha256": file_digest(table),
        }
        stage["requests"] += lane["planned_calls"]
        statuses.setdefault((corpus, family), Counter()).update(r["status"] for r in records)
        attempts = histories.setdefault((corpus, family), [])
        keys = seen.setdefault(family, set())
        for r in records:
            attempts.extend(request_history(source, family, r, keys))
        files.extend([manifest, table])
    for (corpus, family), attempts in histories.items():
        corpora[corpus][family].update(
            outputs=dict(statuses[corpus, family]), all_work=request_work(attempts)
        )
    for family, keys in seen.items():
        files.extend(source / f"{family}_requests/{k}.json" for k in sorted(keys))
        files.extend(sorted((source / f"{family}_invocations").glob("*.json")))
    return files, {
        "corpora": corpora,
        "measurement": "Original request histories including retries. Seconds sum request durations, not wall time. Offline packaging makes no calls.",
        "total_requests": plan["calls_before_cache_and_retries"],
        "total_work": request_work([a for history in histories.values() for a in history]),
        "verified_receipt": str(verified.relative_to(source)),
    }


def package_generations(source, root):
    """Transfer only verified outputs, provenance and ledgers, excluding credentials and locks."""
    source = source.resolve()
    manifests = list(source.glob("jobs/*/verified.json"))
    if len(manifests) != 1:
        raise ValueError("Expected a single verified December generation plan")
    verified = manifests[0]
    files = [
        source / "cohort.json",
        source / "generation-summary.json",
        verified,
        verified.with_name("plan.json"),
    ]
    artifacts, summary = generation_inventory(source, verified)
    files.extend(artifacts)
    for name in summary["corpora"]:
        files.extend(sorted((source / "additions" / name / "data/qas").glob("*.parquet")))
    report = source / "generation-summary.json"
    if report.exists():
        # Keep the historical timing and resume report from the original run.
        previous = read_json(report)
        for name, item in summary["corpora"].items():
            for family in {"translation", "hyde"} & item.keys():
                if previous["corpora"][name][family]["tables"] != item[family]["tables"]:
                    raise ValueError("Generation summary differs from the verified tables")
    else:
        write_json(report, summary)
    receipts = root / "receipts"
    receipts.mkdir(exist_ok=True, parents=True)
    inventory = receipts / "december.sha256"
    archive = root / "december.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=3) as tar, inventory.open("w") as out:
        for path in files:
            if path.resolve() != path or not path.is_file():
                raise ValueError(f"Unexpected generation file: {path}")
            rel = path.relative_to(source)
            print(file_digest(path), "", rel, file=out)
            tar.add(path, arcname=str(rel), recursive=False)
    with (receipts / "upload.sha256").open("w") as out:
        for path in (archive, inventory):
            print(file_digest(path), "", path.relative_to(root), file=out)


def stage(source, dest, mirrors, corpus):
    url = f"https://huggingface.co/datasets/{source.repo_id}/resolve/{source.revision}/"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "report.json"):
        (dest / name).write_bytes(fetch(url + name))
    manifest = json.loads((dest / "manifest.json").read_text())
    groups = {"qas", "evidence", "source_qrels"}
    if corpus == "chemistry":
        groups.update(
            ["corpus", "duplicate_abstracts", "duplicate_documents", "qa_pair_provenance"]
        )
    if corpus == "eurlex":
        groups.update(["corpus", "annexes"])
    for name, desc in manifest["files"].items():
        path = Path(name)
        if not name.startswith("data/") or path.parts[1] not in groups:
            continue
        if ".." in path.parts or path.suffix != ".parquet":
            raise ValueError(f"Unexpected shard path {name}")
        target = dest / path
        target.parent.mkdir(exist_ok=True, parents=True)
        for root in [dest, *mirrors]:
            local = root / path
            if local.is_file() and file_digest(local) == desc["sha256"]:
                if root != dest:
                    shutil.copyfile(local, target)
                break
        else:
            data = fetch(url + name)
            if hashlib.sha256(data).hexdigest() != desc["sha256"]:
                raise ValueError(f"{name} failed release verification")
            target.write_bytes(data)
    return manifest


def select(rows, original, added, corpus):
    questions = {x["_id"]: (x["question"], x["question_language"]) for x in rows}
    if len(questions) != len(rows) or any(original.get(i) != v for i, v in questions.items()):
        raise ValueError(f"Duplicate or changed {corpus} questions")
    if not original.keys() - added <= questions.keys():
        raise ValueError("A retained question was removed")
    selected = set(questions) & added if corpus == "un" else set(questions)
    pairs = sum(
        1 + sum(bool(v) for v in x["evidence_all_languages"].values())
        for x in rows
        if x["_id"] in selected
    )
    if (len(rows), len(set(questions) & added), pairs) != COUNTS[corpus]:
        raise ValueError(f"Unexpected {corpus} cohort or evidence counts")
    return selected, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default="configs/verified-20261213-retrieval.yaml")
    parser.add_argument(
        "--generation", type=Path, default="artifacts/verified-20261213-query-generation"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--package-generations", action="store_true")
    parser.add_argument("--cache", type=Path, default="../clir-dataset-creation/data")
    args = parser.parse_args()
    if args.package_generations:
        package_generations(args.generation, args.root)
        return
    spec = load_config(args.config)
    split = json.loads((args.generation / "cohort.json").read_text())
    inputs = args.root / "inputs"
    legal = args.cache / "qac_4000_20261210"
    audit = {}
    for c, dataset in spec.datasets.items():
        mirrors = [
            args.generation / "inputs" / c,
            legal / "release-reviewed" / c,
            legal / "coverage-audit/hub" / c,
            legal / "release-4000" / c,
            args.cache / "hf_export/verified-legal-20261118" / c,
        ]
        if c == "chemistry":
            mirrors.append(args.cache / "hf_export/patents-qa-complete-evidence/release")
        dest = inputs / c
        manifest = stage(dataset.qa, dest, mirrors, c)
        fields = ["_id", "question", "question_language"]
        old = pq.read_table(mirrors[0] / "data/qas", columns=fields).to_pylist()
        original = {x["_id"]: (x["question"], x["question_language"]) for x in old}
        qa = pq.read_table(dest / "data/qas")
        current = qa.select(fields + ["evidence_all_languages"]).to_pylist()
        selected, pairs = select(current, original, set(split[c]["added"]), c)
        if c == "un":
            retained = set(split[c]["retained"])
            previous = pq.read_table(
                mirrors[0] / "data/qas", columns=["_id", "evidence_all_languages"]
            )

            def judgments(data, retained=retained):
                return {r["_id"]: r["evidence_all_languages"] for r in data if r["_id"] in retained}

            if judgments(previous.to_pylist()) != judgments(current):
                raise ValueError(
                    "Retained UN evidence changed. Recompute old judgments before merging."
                )
            # Keep the published manifest for auditing, with an explicit subset manifest below.
            for group, key in (
                ("qas", "_id"),
                ("evidence", "query_id"),
                ("source_qrels", "query_id"),
            ):
                for shard in (dest / "data" / group).glob("*.parquet"):
                    table = pq.read_table(shard)
                    keep = pa.array([i in selected for i in table[key].to_pylist()])
                    pq.write_table(table.filter(keep), shard)
        files = {str(f.relative_to(dest)): file_digest(f) for f in dest.rglob("*.parquet")}
        if any(
            k not in manifest["files"] or (c != "un" and manifest["files"][k]["sha256"] != v)
            for k, v in files.items()
        ):
            raise ValueError(f"Unexpected input files in {dest}")
        audit[c] = dict(
            revision=dataset.qa.revision,
            selected=len(selected),
            eligible=pairs,
            released=qa.num_rows,
            removed_ids=sorted(original.keys() - set(qa["_id"].to_pylist())),
            selected_ids=sorted(selected),
            files=files,
        )
        print(c, len(selected), pairs, flush=True)
    (inputs / "selection.json").write_text(json.dumps(audit, sort_keys=True, indent=2) + "\n")
    receipt = args.root / "receipts/inputs.sha256"
    receipt.parent.mkdir(exist_ok=True, parents=True)
    with receipt.open("w") as f:
        for item in sorted(inputs.rglob("*")):
            if item.is_file():
                print(file_digest(item), "", item.relative_to(args.root), file=f)


if __name__ == "__main__":
    main()
