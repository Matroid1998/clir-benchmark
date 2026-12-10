import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from conftest import FixtureEncoder
from test_pipeline import write_rows

from clir_benchmark.artifacts import CorpusStore, rows
from clir_benchmark.config import load_config
from clir_benchmark.embedding import load_embeddings
from clir_benchmark.errors import ValidationError
from clir_benchmark.incremental_indexes import extend_document_embeddings
from clir_benchmark.lexical import BM25Index, bm25_path, build_index, prepare_bm25
from clir_benchmark.pipeline import embed, prepare_corpus, prepare_relevance
from clir_benchmark.util import read_json, write_json
from clir_benchmark.verified_corpora import map_support, prepare_verified_span_map


@pytest.fixture
def patent_releases(tmp_path):
    abstract = "µX µX"
    prior = {
        "_id": "B",
        "available_languages": ["en", "fr"],
        "source_unit_ids": {"en": "B:en", "fr": "B:fr"},
        "text": {"en": "Original title\n\n" + abstract, "fr": "bonjour"},
        "abstract": {"en": abstract, "fr": "bonjour"},
        "paired_document_ids": {"en": ["B:fr"], "fr": ["B:en"]},
    }
    added = {
        "_id": "A",
        "available_languages": ["en"],
        "source_unit_ids": {"en": "A:en"},
        "text": {"en": "猫\n\n" + abstract},
        "abstract": {"en": abstract},
    }
    write_rows(tmp_path / "old", "corpus", [prior])
    write_rows(tmp_path / "new", "corpus", [prior])
    write_rows(tmp_path / "added", "corpus", [added])
    (tmp_path / "added/data/corpus/train-00000.parquet").rename(
        tmp_path / "new/data/corpus/train-section-c-added-00000.parquet"
    )
    sha = hashlib.sha256(abstract.encode()).hexdigest()
    write_rows(
        tmp_path / "new",
        "duplicate_abstracts",
        [
            {
                "publication_id": p,
                "edition_id": p + ":en",
                "group_size": 2,
                "language": "en",
                "abstract_sha256": sha,
            }
            for p in ["B", "A"]
        ],
    )
    source = {
        "repo_id": "fixture/patents",
        "revision": "c" * 40,
        "local_dir": str(tmp_path / "old"),
    }
    qa = {**source, "local_dir": str(tmp_path / "qa")}
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "output_dir": "old-index",
                "candidate_mode": "all",
                "chunking": {"max_tokens": 12, "overlap_tokens": 3},
                "datasets": {
                    "chemistry": {
                        "qa": qa,
                        "corpus": source,
                        "corpus_format": "verified-multilingual-v1",
                    }
                },
            }
        )
    )
    old = load_config(path)
    spec = old.datasets["chemistry"]
    new = replace(
        old,
        datasets={
            "chemistry": replace(
                spec,
                corpus=replace(spec.corpus, local_dir=str(tmp_path / "new"), revision="d" * 40),
            )
        },
        output_dir=tmp_path / "new-index",
        deduplication_rules=("language-abstract",),
        deduplication_additions_config="corpus_added_family_ipc_c",
    )
    return old, new


def test_canonical_corpus_retains_source_pairs_and_incremental_indexes_match_clean(
    tmp_path, patent_releases, chunker, monkeypatch
):
    old, new = patent_releases
    corpus = "chemistry"
    old_dir = prepare_corpus(old, corpus, chunker=chunker)
    prior_bm25 = prepare_bm25(old, corpus)
    prior_dense = embed(old, corpus, "bge-m3", kind="document", encoder_factory=FixtureEncoder)[
        "document"
    ]
    clean = replace(new, output_dir=tmp_path / "clean")
    fresh = prepare_corpus(clean, corpus, chunker=chunker, workers=2)
    calls = []
    split = chunker.split

    def track(unit):
        calls.append(unit.id)
        return split(unit)

    monkeypatch.setattr(chunker, "split", track)
    indexed = prepare_corpus(new, corpus, chunker=chunker, prior_corpus=old_dir, work_dir=tmp_path)
    assert calls == ["A:en"]
    for name in [
        "sources.parquet",
        "chunks.parquet",
        "edition-aliases.parquet",
        "added-duplicate-members.parquet",
    ]:
        assert list(rows(indexed / name)) == list(rows(fresh / name))
    chunks = list(rows(indexed / "chunks.parquet"))
    assert {row["source_unit_id"] for row in chunks} == {"A:en", "B:fr"}
    report = read_json(indexed / "manifest.json")
    assert report["source_count"] == 3 and report["indexed_source_count"] == 2
    assert report["languages"] == {"en": 2, "fr": 1}
    assert report["indexed_languages"] == {"en": 1, "fr": 1}
    assert report["corpus_fingerprint"] == read_json(fresh / "manifest.json")["corpus_fingerprint"]
    assert (
        report["deduplication"]["alias_fingerprint"]
        == read_json(indexed / "duplicate-audit.json")["fingerprint"]
    )
    assert {
        r["publication_id"]: r["is_added"]
        for r in rows(indexed / "added-duplicate-members.parquet")
    } == {"B": False, "A": True}
    with CorpusStore(indexed / "lookup.sqlite") as store:
        b, a = store.get_source("B:en"), store.get_source("A:en")
        assert store.indexed_edition(b) == (a, store.edition_alias("B:en"))
        assert store.indexed_edition(a) == (a, None)
        assert store.variants(b) == ["B:en", "B:fr"] and store.variants(a) == ["A:en"]

    dense = extend_document_embeddings(
        new, corpus, "bge-m3", prior_dense, encoder_factory=FixtureEncoder
    )
    reference = embed(clean, corpus, "bge-m3", kind="document", encoder_factory=FixtureEncoder)[
        "document"
    ]
    vectors, audits, _ = load_embeddings(dense)
    reference_vectors, reference_audits, _ = load_embeddings(reference)
    assert audits == reference_audits and np.array_equal(vectors, reference_vectors)
    bm25 = build_index(
        bm25_path(new, corpus),
        iter(chunks),
        report["corpus_fingerprint"],
        new.bm25,
        prior=prior_bm25,
    )
    with BM25Index(bm25) as index, BM25Index(prepare_bm25(clean, corpus)) as reference_index:
        assert list(index.search(["bonjour", "Original", "µX"], ("en", "fr"))) == list(
            reference_index.search(["bonjour", "Original", "µX"], ("en", "fr"))
        )

    # Enabling the control restores previously suppressed B:en with its own chunks.
    calls.clear()
    control = replace(new, deduplication_rules=())
    restored = prepare_corpus(control, corpus, prior_corpus=indexed, chunker=chunker)
    assert calls == ["B:en"]
    assert {r["source_unit_id"] for r in rows(restored / "chunks.parquet")} == {
        "A:en",
        "B:en",
        "B:fr",
    }


def test_offsets_on_suppressed_edition_map_to_canonical_abstract_and_preserve_anchor(
    tmp_path, patent_releases, chunker
):
    _, new = patent_releases
    original_start, canonical_start = len("Original title\n\n"), len("猫\n\n")
    entry = {
        "anchor_id": "one",
        "source_unit_id": "B:en",
        "corpus_id": "B",
        "language": "en",
        "config": "corpus",
        "match_status": "exact",
        "is_original": True,
        "start": None,
        "end": None,
        "occurrence_starts": [original_start, original_start + 3],
        "text": "µX",
    }
    qa = tmp_path / "qa"
    write_rows(
        qa,
        "qas",
        [
            {
                "_id": "q",
                "question": "which?",
                "question_language": "en",
                "source_unit_id": "B:en",
                "evidence_all_languages": {"en": [entry]},
            }
        ],
    )
    span = {
        **entry,
        "query_id": "q",
        "span_index": 0,
        "start": original_start,
        "end": original_start + 2,
    }
    write_rows(qa, "evidence", [span])
    directory = prepare_corpus(new, "chemistry", chunker=chunker)
    relevance = prepare_relevance(new, "chemistry", work_dir=tmp_path)
    matches = list(rows(relevance / "matches.parquet"))
    assert matches and {r["source_unit_id"] for r in matches} == {"A:en"}
    assert {r["required_source_id"] for r in matches} == {"B:en"}
    assert {(r["start"], r["end"], r["span"]) for r in matches} == {
        (canonical_start, canonical_start + 2, "µX"),
        (canonical_start + 3, canonical_start + 5, "µX"),
    }
    notes = [json.loads(r["annotation_json"]) for r in matches]
    assert {note["original_snippet_start"] for note in notes} == {
        original_start,
        original_start + 3,
    }
    assert {note["original_source_unit_id"] for note in notes} == {"B:en"}

    mapped = prepare_verified_span_map(new, "chemistry")
    item = json.loads((mapped / "span-map.jsonl").read_text())
    assert (item["source_unit_id"], item["corpus_id"], item["start"], item["end"]) == (
        "B:en",
        "B",
        original_start,
        original_start + 2,
    )
    assert (
        item["canonical_source_unit_id"],
        item["canonical_corpus_id"],
        item["canonical_start"],
        item["canonical_end"],
    ) == ("A:en", "A", canonical_start, canonical_start + 2)
    assert set(item["complete_chunk_ids"]) == {r["chunk_id"] for r in matches}
    assert (
        read_json(mapped / "manifest.json")["deduplication"]
        == read_json(directory / "manifest.json")["deduplication"]
    )
    with CorpusStore(directory / "lookup.sqlite") as store:
        source = store.get_source("B:en")
        indexed, alias = store.indexed_edition(source)
        with pytest.raises(ValidationError, match="outside the shared abstract"):
            map_support(
                {**span, "start": 0, "end": 8, "text": "Original"},
                source,
                store.chunks(indexed),
                indexed=indexed,
                alias=alias,
            )


@pytest.fixture
def index_launcher(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import update_shared_index

    return update_shared_index


def test_launcher_checks_release_and_dedup_inventory(patent_releases, chunker, index_launcher):
    _, config = patent_releases
    dest = prepare_corpus(config, "chemistry", chunker=chunker)
    report_path = Path(config.datasets["chemistry"].corpus.local_dir) / "report.json"
    report = {"configs": {"corpus": 2}, "language_editions": {"en": 2, "fr": 1}}
    write_json(report_path, report)
    index_launcher.check_prepared_corpus(config, "chemistry", dest)

    write_json(report_path, {**report, "configs": {"corpus": 3}})
    with pytest.raises(ValidationError, match="source inventory differs from published release"):
        index_launcher.check_prepared_corpus(config, "chemistry", dest)
    write_json(report_path, report)
    audit_path = dest / "duplicate-audit.json"
    audit = read_json(audit_path)
    write_json(audit_path, {**audit, "retained_editions": 3})
    with pytest.raises(ValidationError, match="Indexed editions disagree"):
        index_launcher.check_prepared_corpus(config, "chemistry", dest)


def test_launcher_evidence_counts_and_receipt_reuse(
    patent_releases, chunker, index_launcher, monkeypatch
):
    _, config = patent_releases
    dataset = config.datasets["chemistry"]
    corpus_dir, qa_dir = Path(dataset.corpus.local_dir), Path(dataset.qa.local_dir)
    additions = corpus_dir / "data/corpus/train-section-c-added-00000.parquet"
    (a,) = rows(additions)
    # C:en shares the entire retrieval text with A:en. B:en has a different title.
    (b,) = rows(corpus_dir / "data/corpus/train-00000.parquet")
    write_rows(corpus_dir, "corpus", [b, {**a, "_id": "C", "source_unit_ids": {"en": "C:en"}}])
    existing = list(rows(corpus_dir / "data/duplicate_abstracts/train-00000.parquet"))
    write_rows(
        corpus_dir,
        "duplicate_abstracts",
        [
            {**row, "group_size": 3}
            for row in [*existing, {**existing[0], "publication_id": "C", "edition_id": "C:en"}]
        ],
    )
    dest = prepare_corpus(config, "chemistry", chunker=chunker)

    questions, evidence = [], []
    for publication, title in [("A", "猫"), ("B", "Original title"), ("C", "猫")]:
        start = len(title + "\n\n")
        snippet = {
            "anchor_id": "one",
            "source_unit_id": publication + ":en",
            "corpus_id": publication,
            "language": "en",
            "config": "corpus",
            "match_status": "exact",
            "is_original": True,
            "start": None,
            "end": None,
            "occurrence_starts": [start, start + 3],
            "text": "µX",
        }
        qid = "q-" + publication
        questions.append(
            {
                "_id": qid,
                "question": "Which?",
                "question_language": "en",
                "source_unit_id": snippet["source_unit_id"],
                "evidence_all_languages": {"en": [snippet]},
            }
        )
        evidence.append(
            {**snippet, "query_id": qid, "span_index": 0, "start": start, "end": start + 2}
        )
    write_rows(qa_dir, "qas", questions)
    write_rows(qa_dir, "evidence", evidence)

    receipt = index_launcher.verify_chemistry_evidence(config, dest)
    result = read_json(receipt / "manifest.json")
    assert result["questions"] == result["snippets"] == result["evidence_rows"] == 3
    assert result["aliased_snippets"] == 2
    assert result["snippets_with_different_retrieval_text"] == 1
    assert result["corpus_fingerprint"] == read_json(dest / "manifest.json")["corpus_fingerprint"]
    assert Path(result["span_map_path"]).name == result["span_map"]

    with monkeypatch.context() as patch:

        def reject_reread(*args, **kwargs):
            pytest.fail("Cached verification reread published evidence")

        patch.setattr(index_launcher.DatasetReader, "read", reject_reread)
        assert index_launcher.verify_chemistry_evidence(config, dest) == receipt
    write_rows(qa_dir, "qas", [{**q, "question": "Updated question?"} for q in questions])
    updated = index_launcher.verify_chemistry_evidence(config, dest)
    assert updated != receipt
    assert read_json(updated / "manifest.json")["span_map_path"] == result["span_map_path"]
