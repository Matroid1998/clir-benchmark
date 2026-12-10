"""Build standard document indexes from a pinned corpus and a previous campaign."""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import numpy as np

from .artifacts import EMBED_ROW_SCHEMA, ParquetSink, rows
from .config import Config
from .embedding import embedding_key, encode_records, load_embeddings
from .encoders import HuggingFaceEncoder
from .errors import ValidationError
from .pipeline import embedding_path, model_spec
from .util import digest, hf_token, new_directory, read_json, versions, write_json


def prior_artifact(campaign: Path, stage: str) -> Path:
    """Multiple historical launch receipts may point at the same immutable artifact."""
    receipts = (campaign / "job_status").glob(f"{stage}-*.done")
    paths = {Path(p.read_text().splitlines()[0]).resolve() for p in receipts}
    if len(paths) != 1:
        raise ValidationError(f"Expected one validated {stage} artifact in {campaign}: {paths}")
    path = paths.pop()
    if (
        not path.is_relative_to((campaign / "artifacts").resolve())
        or not (path / "manifest.json").is_file()
    ):
        raise ValidationError(f"Invalid {stage} receipt in {campaign}: {path}")
    return path


def extend_document_embeddings(
    config: Config,
    corpus: str,
    alias: str,
    prior: Path,
    *,
    reuse_only: bool = False,
    encoder_factory: Callable = HuggingFaceEncoder,
) -> Path:
    source = config.corpus_dir(corpus)
    manifest = read_json(source / "manifest.json")
    spec = model_spec(config, alias)
    destination = embedding_path(config, corpus, spec, "document")
    if destination.exists() and not reuse_only:
        return destination
    started = time.perf_counter()
    previous = read_json(prior / "manifest.json")
    old_fingerprint = manifest["incremental"]["prior_fingerprint"]
    if (
        previous["kind"] != "document"
        or previous["model"] != asdict(spec)
        or previous["input_fingerprint"] != old_fingerprint
        or prior.name != embedding_key(old_fingerprint, "document", spec, config.runtime)
        or previous["versions"] != versions()
        or any(
            previous["runtime"][k] != getattr(config.runtime, k)
            for k in ("device", "dtype", "batch_size")
        )
        or previous["truncation"]["all"]["truncated"]
    ):
        raise ValidationError(
            f"Prior embeddings incompatible with current document encoder: {prior}"
        )
    old_vectors, old_rows, _ = load_embeddings(prior)
    if old_vectors.dtype != np.float32 or old_vectors.shape[1] != spec.dimension:
        raise ValidationError(f"Unexpected prior embedding matrix: {prior}")
    ordinal = {row["id"]: i for i, row in enumerate(old_rows)}
    chunk_file = source / "chunks.parquet"
    count = manifest["chunk_count"]
    missing = sum(row["id"] not in ordinal for row in rows(chunk_file, ["id"]))
    if reuse_only and missing:
        raise ValidationError(
            f"--reuse-only: {missing:,} current chunks lack prior vectors for {alias}"
        )
    if missing != manifest["incremental"]["new"]:
        raise ValidationError("Prior vector coverage disagrees with corpus reconciliation")
    if destination.exists():
        return destination

    delta = (
        config.output_dir / "incremental-document-vectors" / digest([destination.name, prior.name])
    )
    delta_manifest = {}
    delta_cached = delta.exists()
    if missing:
        if not delta_cached:
            encoder = encoder_factory(spec, config.runtime, hf_token(config.env_file))
            if encoder.metadata != previous["encoder"]:
                raise ValidationError(f"Resolved encoder differs from the prior campaign: {alias}")
            encode_records(
                delta,
                lambda: (r for r in rows(chunk_file) if r["id"] not in ordinal),
                missing,
                encoder,
                "document",
                config.runtime,
                delta.name,
                require_complete_inputs=True,
            )
        delta_vectors, delta_rows, delta_manifest = load_embeddings(delta)
        if (
            len(delta_rows) != missing
            or delta_manifest["input_fingerprint"] != delta.name
            or delta_manifest["model"] != asdict(spec)
            or delta_manifest["truncation"]["all"]["truncated"]
        ):
            raise ValidationError(f"Incompatible delta embeddings: {delta}")
    merge_started = time.perf_counter()
    with new_directory(destination) as temp:
        vectors = np.lib.format.open_memmap(
            temp / "vectors.npy", mode="w+", dtype=np.float32, shape=(count, spec.dimension)
        )
        counts = defaultdict(Counter)
        pos = new_pos = 0
        with ParquetSink(temp / "rows.parquet", EMBED_ROW_SCHEMA) as audit:
            for row in rows(chunk_file, ["id", "language", "source_unit_id", "start"]):
                i = ordinal.get(row["id"])
                if i is None:
                    meta = delta_rows[new_pos]
                    vectors[pos] = delta_vectors[new_pos]
                    new_pos += 1
                else:
                    meta = old_rows[i]
                    vectors[pos] = old_vectors[i]
                if (meta["id"], meta["language"], meta["source_unit_id"], meta["source_start"]) != (
                    row["id"],
                    row["language"],
                    row["source_unit_id"],
                    row["start"],
                ):
                    raise ValidationError(f"Embedding metadata mismatch for {row['id']}")
                audit.append(meta)
                for language in ("all", row["language"]):
                    c = counts[language]
                    c["inputs"] += 1
                    for key in ("input_tokens", "encoded_tokens", "truncated"):
                        c[key] += int(meta[key])
                pos += 1
        if pos != count or new_pos != missing:
            raise ValidationError("Incomplete merged embedding index")
        vectors.flush()
        del vectors
        merged_seconds = time.perf_counter() - merge_started
        check_started = time.perf_counter()
        check = np.load(temp / "vectors.npy", mmap_mode="r", allow_pickle=False)
        ids = rows(temp / "rows.parquet", ["id"])
        offset = 0
        while batch := list(islice(ids, 1024)):
            block = check[offset : offset + len(batch)]
            if not np.isfinite(block).all():
                raise ValidationError("Nonfinite document vector")
            retained = [(j, ordinal[r["id"]]) for j, r in enumerate(batch) if r["id"] in ordinal]
            if retained:
                left, right = zip(*retained, strict=True)
                if not np.array_equal(
                    block[list(left)].view(np.uint32), old_vectors[list(right)].view(np.uint32)
                ):
                    raise ValidationError("Reused vectors changed during publication")
            offset += len(batch)
        write_json(
            temp / "manifest.json",
            {
                **previous,
                "input_fingerprint": manifest["corpus_fingerprint"],
                "rows": count,
                "runtime": asdict(config.runtime),
                "seconds": time.perf_counter() - started,
                "truncation": {
                    lang: {**c, "truncation_rate": c["truncated"] / c["inputs"]}
                    for lang, c in counts.items()
                },
                "incremental": {
                    "prior_index": str(prior),
                    "reuse_only": reuse_only,
                    "prior_fingerprint": old_fingerprint,
                    "prior_build_seconds": previous.get("seconds"),
                    "reused": count - missing,
                    "retired": len(old_rows) - (count - missing),
                    "new": missing,
                    "delta_path": str(delta) if missing else None,
                    "delta_cache_hit": bool(missing and delta_cached),
                    "delta_build_seconds": delta_manifest.get("seconds"),
                    "assembly_seconds": merged_seconds,
                    "verification_seconds": time.perf_counter() - check_started,
                },
            },
        )
    return destination
