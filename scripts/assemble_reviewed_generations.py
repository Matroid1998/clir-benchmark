"""Rebuild verified-QA generations offline from two immutable request caches.

Use the retrieval config (local QA snapshots, pinned generation settings and
compatible previous token budgets). Its baselines select the stages by default.
Repeated --baseline selects a subset. No provider credentials are required.
"""

import argparse
import hashlib
import os
import re
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

from clir_benchmark.config import BASELINES, load_config
from clir_benchmark.errors import ValidationError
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


def _stage_requests(sources, local, namespace):
    # Keep request locks and all repeated cache reads on node-local storage.
    staged = local / namespace
    staged.mkdir()
    index = {}
    for root, receipts in sources:
        expected = _checksums(receipts, namespace)
        for source in (root / namespace).glob("*.json"):
            if not re.fullmatch("[0-9a-f]{64}", source.stem):
                continue
            data = source.read_bytes()
            checksum = hashlib.sha256(data).hexdigest()
            if expected and checksum not in expected.get(source.name, ()):
                raise ValidationError(f"Request checksum mismatch: {source}")
            if source.name in index:
                if index[source.name][1] != checksum:
                    raise ValidationError(f"Conflicting cached requests: {source.name}")
                continue
            (staged / source.name).write_bytes(data)
            index[source.name] = (source, checksum)
    return index


def _publish_requests(config, local, namespace, records, index, published):
    """Keep only consumed ledgers, including every predecessor of a retry."""
    directory = config.output_dir / namespace
    directory.mkdir(parents=True, exist_ok=True)
    pending = [row["request_key"] for row in records if row["request_key"]]
    while pending:
        name = pending.pop() + ".json"
        if name in published:
            continue
        source, checksum = index[name]
        pending.extend(read_json(local / namespace / name).get("prior_request_keys", []))
        target = directory / name
        if not target.exists():
            try:
                os.link(source, target)
            except OSError:
                # A cross-filesystem link must also be visible to result export.
                if not any(source.is_relative_to(root) for root in config.read_only_artifact_roots):
                    raise
                target.symlink_to(source)
        if file_digest(target) != checksum:
            raise ValidationError(f"Published request checksum mismatch: {target}")
        published[name] = checksum


def _publish_table(config, scratch, corpus, language, translate, index, published):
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
    _publish_requests(config, scratch.output_dir, namespace, records, index, published)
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
    sources = [
        (previous, list((previous.parent / "transfer_receipts").glob("*.sha256"))),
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
    for family, namespace, languages in (
        ("translate", "translation_requests", translation_languages),
        ("hyde", "hyde_requests", hyde_languages),
    ):
        if family not in stages:
            continue
        with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR")) as directory:
            scratch = replace(config, output_dir=Path(directory))
            index = _stage_requests(sources, scratch.output_dir, namespace)
            published = {}
            for corpus in config.datasets:
                for language in languages(config, corpus):
                    print(f"Verifying cached {family} {corpus} {language}", flush=True)
                    row = _publish_table(
                        config, scratch, corpus, language, family == "translate", index, published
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
