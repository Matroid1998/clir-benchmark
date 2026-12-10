import sqlite3
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import FixtureEncoder
from test_patent_dedup_pipeline import patent_releases as patent_releases

from clir_benchmark.errors import ValidationError
from clir_benchmark.lexical import prepare_bm25
from clir_benchmark.pipeline import embed, prepare_corpus


def test_pruning_replaces_deleted_canonical_and_rejects_stale_results(
    tmp_path, patent_releases, chunker, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from verify_pruned_patent_indexes import verify

    only_b, both = patent_releases
    prior, current = tmp_path / "before", tmp_path / "after"
    before = replace(both, output_dir=prior / "artifacts")
    after = replace(only_b, output_dir=current / "artifacts", baselines=("bm25", "dense"))
    for campaign in (prior, current):
        (campaign / "job_status").mkdir(parents=True)

    def receipt(campaign, stage, dest):
        (campaign / "job_status" / f"{stage}-fixture.done").write_text(str(dest) + "\n")

    before_chunks = prepare_corpus(before, "chemistry", chunker=chunker)
    after_chunks = prepare_corpus(after, "chemistry", chunker=chunker, prior_corpus=before_chunks)
    receipt(prior, "chunks-chemistry", before_chunks)
    receipt(current, "chunks-chemistry", after_chunks)
    bm25 = prepare_bm25(after, "chemistry")
    receipt(current, "bm25-chemistry", bm25)
    dense = embed(after, "chemistry", "bge-m3", kind="document", encoder_factory=FixtureEncoder)[
        "document"
    ]
    receipt(current, "dense-chemistry-bge-m3", dense)
    removed = tmp_path / "removed.parquet"
    pq.write_table(pa.table({"publication_id": ["A"]}), removed)
    report = verify(after, current, prior, removed)
    assert set(report["indexes"]) == {"bm25", "bge-m3"}
    assert report["removed_publications"] == report["removed_editions"] == 1
    assert report["previous_aliases_now_indexed"] == 1
    assert report["retired_chunks_from_removed_editions"] == report["retired"] > 0
    assert report["new"] > 0 and report["reused"] > 0
    assert len(report["removal_list_sha256"]) == 64
    pq.write_table(pa.table({"publication_id": ["B"]}), removed)
    with pytest.raises(ValidationError, match="Removal list mismatch"):
        verify(after, current, prior, removed)

    receipt(current, "dense-chemistry-bge-m3", bm25)
    with pytest.raises(ValidationError, match="differs from configured index"):
        verify(after, current, prior)
    receipt(current, "dense-chemistry-bge-m3", dense)

    path = dense / "rows.parquet"
    ordered = pq.read_table(path)
    pq.write_table(ordered.take(pa.array(list(reversed(range(len(ordered)))))), path)
    with pytest.raises(ValidationError, match="dense rows differ"):
        verify(after, current, prior)
    pq.write_table(ordered, path)
    with sqlite3.connect(bm25 / "index.sqlite") as db:
        db.execute("UPDATE documents SET id='retired' WHERE doc=(SELECT MIN(doc) FROM documents)")
    with pytest.raises(ValidationError, match="BM25 contains a stale"):
        verify(after, current, prior)


def test_verifier_rejects_alias_targeting_removed_edition(
    tmp_path, patent_releases, chunker, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from verify_pruned_patent_indexes import check_sources, release_members

    from clir_benchmark.artifacts import CorpusStore

    _, before = patent_releases
    directory = prepare_corpus(before, "chemistry", chunker=chunker)
    _, editions = release_members(before)
    path = directory / "edition-aliases.parquet"
    with CorpusStore(directory / "lookup.sqlite") as store:
        assert check_sources(store.db, directory, editions) == {"B:en": "A:en"}
        aliases = pq.read_table(path)
        bad = aliases.set_column(
            aliases.schema.get_field_index("canonical_edition_id"),
            "canonical_edition_id",
            pa.array(["removed:en"]),
        )
        pq.write_table(bad, path)
        with pytest.raises(ValidationError, match="Invalid release alias"):
            check_sources(store.db, directory, editions)
