"""Rebuild verified-QA generations offline from two immutable request caches.

Use the retrieval config (local QA snapshots, pinned generation settings and
compatible previous token budgets). Its baselines select the stages by default.
Repeated --baseline selects a subset. No provider credentials are required.
--previous accepts a raw request cache or a campaign's artifacts directory
alongside generations/assembled.json. --december contains the new questions.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from clir_benchmark.artifacts import rows
from clir_benchmark.config import BASELINES, load_config
from clir_benchmark.errors import ValidationError
from clir_benchmark.generation import generation_inputs
from clir_benchmark.hyde import hyde_languages, load_hyde, prepare_hyde
from clir_benchmark.translation import (
    load_translations,
    prepare_translations,
    translation_languages,
)
from clir_benchmark.util import digest, file_digest, new_directory, read_json, write_json


def _cache_miss(*_args, **_kwargs):
    # RequestCache constructs its client before creating a pending attempt.
    raise ValidationError("Missing cached generation. Offline assembly cannot issue requests.")


def _checksums(paths, namespace):
    """Earlier transfers may contain multiple versions of a retried request."""
    expected = {}
    for path in paths:
        for line in path.read_text().splitlines():
            checksum, name = line.split(maxsplit=1)
            if name.startswith(namespace + "/"):
                expected.setdefault(Path(name).name, set()).add(checksum)
    return expected


def _prior_records(config, previous, receipt, family, languages):
    """Keep only selected tables and unchanged questions from a previous assembly."""
    translated = family == "translate"
    folder = "translations" if translated else "hyde"
    table = "queries.parquet" if translated else "passages.parquet"
    language_key = "translation_language" if translated else "output_language"
    selected = {}
    for corpus in config.datasets:
        current = {
            r["id"]: (r["question"], r["question_language"])
            for r in generation_inputs(config, corpus, action="checking prior generations")
        }
        for language in languages(config, corpus):
            items = [
                t
                for t in receipt["tables"]
                if (t["stage"], t["corpus"], t["language"]) == (family, corpus, language)
            ]
            if len(items) != 1:
                raise ValidationError(f"Expected one prior {family} table for {corpus}/{language}")
            item = items[0]
            path = Path(item["path"]).resolve()
            if path.parent != previous / folder / corpus / language:
                raise ValidationError(f"Unexpected prior generation directory: {path}")
            for name, key in (("manifest.json", "manifest_sha256"), (table, "table_sha256")):
                if not (path / name).is_file() or file_digest(path / name) != item[key]:
                    raise ValidationError(f"Prior generation checksum mismatch: {path / name}")
            manifest = read_json(path / "manifest.json")
            records = list(rows(path / table))
            if (
                manifest["corpus"] != corpus
                or manifest[language_key] != language
                or manifest["input_fingerprint"] != item["input_fingerprint"]
                or manifest["summary"] != item["summary"]
                or manifest["query_count"] != len(records)
                or len({row["id"] for row in records}) != len(records)
            ):
                raise ValidationError(f"Inconsistent prior generation metadata: {path}")
            selected[corpus, language] = {
                r["id"]: r
                for r in records
                if current.get(r["id"]) == (r["original_text"], r["source_language"])
            }
    return selected


def _stage_requests(sources, local, namespace, prior):
    # Keep request locks and all repeated cache reads on node-local storage.
    staged = local / namespace
    staged.mkdir()
    index = {}
    for source_number, (root, receipts) in enumerate(sources):
        expected = _checksums(receipts, namespace)
        if source_number == 0 and prior is not None:
            keys = {
                r["request_key"]
                for lane in prior.values()
                for r in lane.values()
                if r["request_key"]
            }
        else:
            keys = {
                p.stem
                for p in (root / namespace).glob("*.json")
                if re.fullmatch("[0-9a-f]{64}", p.stem)
            }

        def copy_request(key, root=root, expected=expected):
            if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
                raise ValidationError("Invalid generation request key")
            source = root / namespace / (key + ".json")
            try:
                data = source.read_bytes()
                history = json.loads(data)
            except (OSError, ValueError) as exc:
                raise ValidationError(f"Missing or corrupt cached request: {source}") from exc
            checksum = hashlib.sha256(data).hexdigest()
            if expected and checksum not in expected.get(source.name, ()):
                raise ValidationError(f"Request checksum mismatch: {source}")
            if not isinstance(history, dict) or history.get("request_key") != key:
                raise ValidationError(f"Request key mismatch: {source}")
            predecessors = history.get("prior_request_keys", [])
            if not isinstance(predecessors, list) or any(
                not isinstance(parent, str) or not re.fullmatch("[0-9a-f]{64}", parent)
                for parent in predecessors
            ):
                raise ValidationError(f"Invalid prior request keys: {source}")
            if source.name in index:
                if index[source.name][1] != checksum:
                    raise ValidationError(f"Conflicting cached requests: {source.name}")
            else:
                (staged / source.name).write_bytes(data)
            return source, checksum, predecessors

        # Bound concurrent Lustre operations. Prior retry files can be absent
        # from the table even though their cost belongs to a selected question.
        with ThreadPoolExecutor(max_workers=4) as pool:
            while keys:
                parents = set()
                for source, checksum, predecessors in pool.map(copy_request, keys):
                    index[source.name] = (source, checksum, predecessors)
                    parents.update(predecessors)
                keys = {p for p in parents if p + ".json" not in index}
    return index


def _publish_requests(config, namespace, records, index, published):
    """Keep only consumed ledgers, including every predecessor of a retry."""
    directory = config.output_dir / namespace
    directory.mkdir(parents=True, exist_ok=True)
    pending = [row["request_key"] for row in records if row["request_key"]]
    names = set()
    while pending:
        name = pending.pop() + ".json"
        if name in published or name in names:
            continue
        names.add(name)
        pending.extend(index[name][2])

    def publish(name):
        source, checksum, _ = index[name]
        target = directory / name
        try:
            os.link(source, target)
        except FileExistsError:
            pass
        except OSError:
            # A cross-filesystem link must also be visible to result export.
            if not any(source.is_relative_to(root) for root in config.read_only_artifact_roots):
                raise
            target.symlink_to(source)
        if file_digest(target) != checksum:
            raise ValidationError(f"Published request checksum mismatch: {target}")
        return name, checksum

    with ThreadPoolExecutor(max_workers=4) as pool:
        published.update(pool.map(publish, names))


def _publish_table(config, scratch, corpus, language, translate, index, published, prior):
    if translate:
        prepare_translations(scratch, corpus, language, translator_factory=_cache_miss)
        load, table, namespace = load_translations, "queries.parquet", "translation_requests"
    else:
        prepare_hyde(scratch, corpus, language, generator_factory=_cache_miss)
        load, table, namespace = load_hyde, "passages.parquet", "hyde_requests"

    source, records, manifest = load(scratch, corpus, language)
    count = sum(row["request_key"] is not None for row in records)
    if manifest["new_api_attempts"] or manifest["cached_requests"] != count:
        raise ValidationError(f"Incomplete cached generation accounting: {source}")
    if prior is not None:
        expected = prior[corpus, language]
        if expected != {r["id"]: r for r in records if r["id"] in expected}:
            raise ValidationError(
                f"Cached replay differs from prior generation: {corpus}/{language}"
            )
    _publish_requests(config, namespace, records, index, published)
    path = config.output_dir / source.relative_to(scratch.output_dir)
    if not path.exists():
        with new_directory(path) as temporary:
            for name in (table, "manifest.json"):
                shutil.copyfile(source / name, temporary / name)
                if file_digest(temporary / name) != file_digest(source / name):
                    raise ValidationError(f"Copy checksum mismatch: {path / name}")
    # On resume also verify all token, cost and latency fields. Only the local
    # assembly wall time is expected to differ from an earlier cache replay.
    actual, saved, metadata = load(config, corpus, language)
    if (
        actual != path
        or records != saved
        or metadata != {**manifest, "seconds": metadata["seconds"]}
    ):
        raise ValidationError(f"Existing artifact disagrees with cached requests: {path}")
    return {
        "corpus": corpus,
        "language": language,
        "path": str(path),
        "input_fingerprint": metadata["input_fingerprint"],
        "table_sha256": file_digest(path / table),
        "manifest_sha256": file_digest(path / "manifest.json"),
        "cached_requests": count,
        "summary": metadata["summary"],
        "by_language_and_model": metadata["by_language_and_model"],
    }


def assemble(config_path, previous, december, receipt, baselines=None):
    config_hash = file_digest(config_path)
    config = load_config(config_path)
    if config.query_generation.input_mode != "verified-qas" or any(
        not dataset.qa.local_dir for dataset in config.datasets.values()
    ):
        raise ValidationError("Offline assembly requires local verified-qas for every corpus")
    if not config.query_generation.record_refusals:
        raise ValidationError("Set query_generation.record_refusals to preserve refusal outcomes")
    previous, december = previous.resolve(), december.resolve()
    if config.output_dir.resolve() in (previous, december):
        raise ValidationError("Use a separate output_dir for the reviewed cohort")
    previous_receipt = previous.parent / "generations/assembled.json"
    prior_assembly = None
    prior_checksums = list((previous.parent / "transfer_receipts").glob("*.sha256"))
    if previous_receipt.parent.is_dir():
        if not previous_receipt.is_file():
            raise ValidationError(f"Missing prior generation receipt: {previous_receipt}")
        prior_assembly = read_json(previous_receipt)
        # The reviewed December assembly indexed its two immutable inputs by
        # their original transfer receipts. Its aggregate digest spans all
        # corpora, so check individual hashes before replaying a subset.
        for source in prior_assembly["sources"]:
            root = Path(source)
            prior_checksums.extend((root.parent / "transfer_receipts").glob("*.sha256"))
            if root.parent.name == "generations":
                prior_checksums.extend((root.parent.parent / "receipts").glob("december.sha256"))
    sources = [
        (previous, prior_checksums),
        (december, list((december.parent.parent / "receipts").glob("december.sha256"))),
    ]
    selection = baselines or config.baselines
    stages = {name.removeprefix("rerank-").split("-")[0] for name in selection}
    result = {
        "config_sha256": config_hash,
        "baselines": list(selection),
        "sources": [str(root) for root, _ in sources],
        "new_api_attempts": 0,
        "tables": [],
        "requests": {},
    }
    cohorts = {}
    if prior_assembly is not None:
        result["previous_receipt_sha256"] = file_digest(previous_receipt)
    for family, namespace, languages in (
        ("translate", "translation_requests", translation_languages),
        ("hyde", "hyde_requests", hyde_languages),
    ):
        if family not in stages:
            continue
        with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR")) as directory:
            scratch = replace(config, output_dir=Path(directory))
            prior = (
                _prior_records(config, previous, prior_assembly, family, languages)
                if prior_assembly is not None
                else None
            )
            index = _stage_requests(sources, scratch.output_dir, namespace, prior)
            published = {}
            for corpus in config.datasets:
                for language in languages(config, corpus):
                    print(f"Verifying cached {family} {corpus} {language}", flush=True)
                    row = _publish_table(
                        config,
                        scratch,
                        corpus,
                        language,
                        family == "translate",
                        index,
                        published,
                        prior,
                    )
                    identity = (row["summary"]["query_count"], row["input_fingerprint"])
                    if cohorts.setdefault(corpus, identity) != identity:
                        raise ValidationError(f"QA cohort changed during assembly: {corpus}")
                    result["tables"].append({"stage": family, **row})
            result["requests"][namespace] = {
                "unique_ledgers": len(published),
                "checksums_sha256": digest(published),
            }
    if not result["tables"]:
        raise ValidationError("Select at least one translation or HyDE baseline")
    if file_digest(config_path) != config_hash:
        raise ValidationError("Configuration changed during assembly")
    result["questions"] = {corpus: count for corpus, (count, _) in cohorts.items()}
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=receipt.parent) as directory:
        temporary = Path(directory) / "receipt.json"
        write_json(temporary, result)
        temporary.replace(receipt)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "previous", "december", "receipt"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--baseline", action="append", choices=BASELINES)
    args = parser.parse_args()
    result = assemble(args.config, args.previous, args.december, args.receipt, args.baseline)
    print(f"Verified {len(result['tables'])} tables from cache. Receipt written to {args.receipt}")


if __name__ == "__main__":
    main()
