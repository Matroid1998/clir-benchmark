"""Verify a chemistry indexing campaign against its pinned release and preceding index."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from clir_benchmark.adapters import DatasetReader
from clir_benchmark.artifacts import CorpusStore, rows
from clir_benchmark.config import Config, load_config
from clir_benchmark.errors import ValidationError
from clir_benchmark.incremental_indexes import prior_artifact
from clir_benchmark.lexical import BM25Index, bm25_path
from clir_benchmark.pipeline import embedding_path, model_spec
from clir_benchmark.util import file_digest, hf_token, read_json


def release_members(config):
    """Read only membership columns from the source release, independently of preparation."""
    spec = config.datasets["chemistry"].corpus
    reader = DatasetReader(spec, hf_token(config.env_file))
    editions = {}
    publications = set()
    for row in reader.read("corpus", columns=["_id", "source_unit_ids", "available_languages"]):
        pub = row["_id"]
        if pub in publications or not row["available_languages"]:
            raise ValidationError(f"Repeated or empty publication in release: {pub}")
        publications.add(pub)
        for lang in row["available_languages"]:
            edition = row["source_unit_ids"][lang]
            if not edition or edition in editions:
                raise ValidationError(f"Missing or repeated release edition on {pub}: {edition}")
            editions[edition] = (pub, lang)
    return publications, editions


def check_sources(db, directory, editions):
    count = 0
    for edition, pub, lang in db.execute("SELECT id,source_id,language FROM sources"):
        if editions.get(edition) != (pub, lang):
            raise ValidationError(
                f"Source lookup contains an edition outside the release: {edition}"
            )
        count += 1
    if count != len(editions):
        raise ValidationError("Source lookup omits release editions")

    # SQLite is used by retrieval and Parquet is the exported mapping. Compare both.
    aliases = {}
    if (directory / "edition-aliases.parquet").exists():
        for row in rows(directory / "edition-aliases.parquet"):
            edition, target = row["edition_id"], row["canonical_edition_id"]
            if (
                edition in aliases
                or editions.get(edition) != (row["publication_id"], row["language"])
                or editions.get(target) != (row["canonical_publication_id"], row["language"])
            ):
                raise ValidationError(f"Invalid release alias: {edition} -> {target}")
            aliases[edition] = target
    has_table = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='edition_aliases'"
    ).fetchone()
    if has_table:
        count = 0
        for edition, record in db.execute("SELECT source_id,record FROM edition_aliases"):
            alias = json.loads(record)
            target = alias["canonical_edition_id"]
            if (
                aliases.get(edition) != target
                or alias["edition_id"] != edition
                or editions.get(edition) != (alias["publication_id"], alias["language"])
                or editions.get(target) != (alias["canonical_publication_id"], alias["language"])
            ):
                raise ValidationError(f"Source lookup and alias export disagree on {edition}")
            count += 1
        if count != len(aliases):
            raise ValidationError("Source lookup omits exported aliases")
    elif aliases:
        raise ValidationError("Source lookup is missing the edition alias table")
    if any(target in aliases for target in aliases.values()):
        raise ValidationError("Alias targets must be indexed editions")
    return aliases


def check_chunks(db, chunks, editions, aliases):
    owner = {}
    indexed_editions = set()
    for batch in chunks.to_batches(max_chunksize=65536):
        for chunk, edition, language, pub in zip(
            *(col.to_pylist() for col in batch.columns), strict=True
        ):
            if chunk in owner or edition in aliases or editions.get(edition) != (pub, language):
                raise ValidationError(
                    f"Repeated chunk or invalid retrieval edition: {chunk} {edition}"
                )
            owner[chunk] = edition
            indexed_editions.add(edition)
    if len(indexed_editions) + len(aliases) != len(editions):
        raise ValidationError("A release edition has neither chunks nor an indexed representative")
    count = 0
    for chunk, edition in db.execute("SELECT id,source_unit_id FROM chunks"):
        if owner.get(chunk) != edition:
            raise ValidationError(f"Source lookup disagrees with chunk Parquet: {chunk}")
        count += 1
    if count != len(owner):
        raise ValidationError("Source lookup omits prepared chunks")
    return owner


def changes(previous, publications, editions, aliases, owner, removed_file):
    removed_publications = set()
    removed_editions = 0
    for row in rows(previous / "sources.parquet", ["id", "source_id"]):
        if row["source_id"] not in publications:
            removed_publications.add(row["source_id"])
        removed_editions += row["id"] not in editions
    if removed_file is not None:
        expected = {row["publication_id"] for row in rows(removed_file, ["publication_id"])}
        if expected != removed_publications:
            raise ValidationError(
                f"Removal list mismatch: {len(expected - removed_publications)} listed IDs "
                f"were not removed, {len(removed_publications - expected)} removals were unlisted"
            )
    reused = retired = removed_edition_chunks = 0
    for row in rows(previous / "chunks.parquet", ["id", "source_unit_id"]):
        if row["id"] in owner:
            if owner[row["id"]] != row["source_unit_id"]:
                raise ValidationError(f"Reused chunk changed its owning edition: {row['id']}")
            reused += 1
        else:
            retired += 1
            removed_edition_chunks += row["source_unit_id"] not in editions
    promoted = 0
    previous_aliases = previous / "edition-aliases.parquet"
    if previous_aliases.is_file():
        promoted = sum(
            row["edition_id"] in editions and row["edition_id"] not in aliases
            for row in rows(previous_aliases, ["edition_id"])
        )
    return {
        "removed_publications": len(removed_publications),
        "removed_editions": removed_editions,
        "previous_aliases_now_indexed": promoted,
        "retired_chunks_from_removed_editions": removed_edition_chunks,
        "new": len(owner) - reused,
        "reused": reused,
        "retired": retired,
    }


def check_dense(path, alias, fingerprint, expected):
    manifest = read_json(path / "manifest.json")
    vectors = np.load(path / "vectors.npy", mmap_mode="r", allow_pickle=False)
    if (
        manifest["model"]["alias"] != alias
        or manifest["kind"] != "document"
        or manifest["input_fingerprint"] != fingerprint
        or manifest["rows"] != len(expected)
        or vectors.dtype != np.float32
        or vectors.shape != (len(expected), manifest["model"]["dimension"])
    ):
        raise ValidationError(f"Unexpected dense index shape, model or corpus: {path}")
    pos = 0
    for batch in pq.ParquetFile(path / "rows.parquet").iter_batches(columns=expected.column_names):
        if not pa.Table.from_batches([batch]).equals(expected.slice(pos, len(batch))):
            raise ValidationError(f"{alias} dense rows differ from current chunks near row {pos}")
        pos += len(batch)
    if pos != len(expected):
        raise ValidationError(f"{alias} has incomplete dense rows")
    return pos


def verified_receipt(campaign, stage, configured):
    path = prior_artifact(campaign, stage)
    if path != configured.resolve():
        raise ValidationError(f"{stage} receipt {path} differs from configured index {configured}")
    return path


def verify(config: Config, campaign: Path, prior: Path, removed_file: Path | None = None) -> dict:
    spec = config.datasets["chemistry"].corpus
    directory = verified_receipt(campaign, "chunks-chemistry", config.corpus_dir("chemistry"))
    previous = prior_artifact(prior, "chunks-chemistry")
    m = read_json(directory / "manifest.json")
    fingerprint = m["corpus_fingerprint"]
    if (
        m["source"]["revision"] != spec.revision
        or m["source"]["repo_id"] != spec.repo_id
        or m["incremental"]["prior_fingerprint"]
        != read_json(previous / "manifest.json")["corpus_fingerprint"]
    ):
        raise ValidationError("Release or prior corpus fingerprint disagrees with configuration")
    publications, editions = release_members(config)
    cols = ["id", "source_unit_id", "language", "source_id"]
    chunks = pq.read_table(directory / "chunks.parquet", columns=cols)
    with CorpusStore(directory / "lookup.sqlite") as store:
        aliases = check_sources(store.db, directory, editions)
        owner = check_chunks(store.db, chunks, editions, aliases)
    delta = changes(previous, publications, editions, aliases, owner, removed_file)
    if m["chunk_count"] != len(chunks) or any(
        m["incremental"][key] != delta[key] for key in ("new", "reused", "retired")
    ):
        raise ValidationError("Measured chunk changes differ from corpus reconciliation")
    indexes = {}
    if "bm25" in config.baselines:
        path = verified_receipt(campaign, "bm25-chemistry", bm25_path(config, "chemistry"))
        with BM25Index(path, config.bm25) as index:
            n = 0
            for chunk, language in index.db.execute("SELECT id,language FROM documents"):
                if chunk not in owner or editions[owner[chunk]][1] != language:
                    raise ValidationError(f"BM25 contains a stale or mislabeled chunk: {chunk}")
                n += 1
            if n != len(chunks) or index.manifest["corpus_fingerprint"] != fingerprint:
                raise ValidationError("BM25 coverage or fingerprint differs from current corpus")
            indexes["bm25"] = {"artifact": str(path), "chunks": n}
    if "dense" in config.baselines:
        expected = chunks.select(["id", "source_unit_id", "language"])
        for alias in config.models:
            configured = embedding_path(config, "chemistry", model_spec(config, alias), "document")
            path = verified_receipt(campaign, f"dense-chemistry-{alias}", configured)
            n = check_dense(path, alias, fingerprint, expected)
            indexes[alias] = {"artifact": str(path), "chunks": n}
    return {
        "revision": spec.revision,
        "corpus_fingerprint": fingerprint,
        "prior_campaign": str(prior),
        "corpus": str(directory),
        "publications": len(publications),
        "editions": len(editions),
        "indexed_editions": len(editions) - len(aliases),
        "aliases": len(aliases),
        "chunks": len(chunks),
        **delta,
        **({"removal_list_sha256": file_digest(removed_file)} if removed_file else {}),
        "indexes": indexes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--campaign", type=Path, help="Defaults to the configured output directory's parent"
    )
    parser.add_argument(
        "--prior-campaign", type=Path, help="Overrides prior_index_campaign from config"
    )
    parser.add_argument(
        "--removed-publications",
        type=Path,
        help="Compare the exact set of removed IDs against this Parquet file's publication_id column",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    prior = args.prior_campaign or config.prior_index_campaign
    if prior is None:
        parser.error("Supply --prior-campaign or configure prior_index_campaign")
    result = verify(
        config, args.campaign or config.output_dir.parent, prior, args.removed_publications
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
