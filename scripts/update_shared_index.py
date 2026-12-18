"""Update one selected indexing stage using a previous Narval campaign."""

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from build_verified_bm25_index import check_index, publish

from clir_benchmark.adapters import DatasetReader
from clir_benchmark.artifacts import CorpusStore, rows
from clir_benchmark.config import DEDUPLICATION_RULES, Config, load_config
from clir_benchmark.errors import ValidationError
from clir_benchmark.incremental_indexes import extend_document_embeddings, prior_artifact
from clir_benchmark.lexical import BM25Index, bm25_path, build_index
from clir_benchmark.pipeline import prepare_corpus
from clir_benchmark.util import digest, hf_token, new_directory, read_json, write_json
from clir_benchmark.verified_corpora import (
    prepare_verified_span_map,
    verified_overlap_matches,
    verified_query_from_row,
)

# Independent full-release audit of the refreshed patents, before chunking.
CHEMISTRY_REFRESH = "f45180e0b0ef48bf051b6eabe3996627b5334441"
REFRESH_AUDIT = {
    "raw_publications": 1_481_448,
    "raw_editions": 1_874_115,
    "retained_publications": 1_389_853,
    "retained_editions": 1_705_884,
    "removed_editions_by_rule": {
        "whole-document": 94_204,
        "language-abstract": 74_027,
        "language-text": 0,
    },
    "fingerprint": "066821c6de719a6db7ac5d6272d238de629216d97700152d440bd563db4b0922",
}


def check_refresh_audit(audit: dict) -> None:
    for field, expected in REFRESH_AUDIT.items():
        if audit.get(field) != expected:
            raise ValidationError(f"Chemistry refresh differs from pinned audit: {field}")


def check_release_hashes(config: Config, corpus: str) -> None:
    """Verify the staged indexing inputs before preparing or accepting cached chunks."""
    source = config.datasets[corpus].corpus
    if not source.local_dir:
        return
    manifest = Path(source.local_dir) / "manifest.json"
    if not manifest.is_file():
        return
    published = read_json(manifest)["files"]
    current = config.corpus_source_identity(corpus)["files"]
    tables = {Path(name).parent for name in current}
    expected = {
        name: details["sha256"]
        for name, details in published.items()
        if name.endswith(".parquet") and Path(name).parent in tables
    }
    if not current or expected != current:
        raise ValidationError(f"{corpus} indexing shards differ from release manifest")


def check_prepared_corpus(config: Config, corpus: str, dest: Path) -> None:
    manifest = read_json(dest / "manifest.json")
    source = config.datasets[corpus].corpus
    local_dir = source.local_dir
    refresh = corpus == "chemistry" and source.revision == CHEMISTRY_REFRESH
    if refresh and (not local_dir or not (Path(local_dir) / "report.json").is_file()):
        raise ValidationError("Chemistry refresh requires the published report.json")
    if local_dir and (Path(local_dir) / "report.json").is_file():
        report = read_json(Path(local_dir) / "report.json")
        expected = report["configs"]["corpus"]
        if corpus == "eurlex":
            expected += report["configs"]["annexes"]
        if corpus == "chemistry":
            languages = report["language_editions"]
        else:
            # Legal reports count articles and annexes separately and do not
            # include per-language edition totals. Read only their membership.
            reader = DatasetReader(config.datasets[corpus].corpus)
            tables = ("corpus", "annexes") if corpus == "eurlex" else ("corpus",)
            languages = Counter(
                lang
                for table in tables
                for row in reader.read(table, columns=["available_languages"])
                for lang in row["available_languages"]
            )
        with CorpusStore(dest / "lookup.sqlite") as store:
            publications, editions = store.db.execute(
                "SELECT COUNT(DISTINCT source_id), COUNT(*) FROM sources"
            ).fetchone()
            if (
                publications != expected
                or editions != manifest["source_count"]
                or editions != sum(languages.values())
                or manifest["languages"] != languages
            ):
                raise ValidationError("Prepared source inventory differs from published release")
            rules = config.corpus_deduplication_rules(corpus)
            if rules:
                audit = read_json(dest / "duplicate-audit.json")
                if refresh and rules == DEDUPLICATION_RULES:
                    check_refresh_audit(audit)
                kept = store.db.execute("""
                    SELECT COUNT(DISTINCT s.source_id), COUNT(*) FROM sources s
                    WHERE EXISTS (SELECT 1 FROM chunks c WHERE c.source_unit_id=s.id)
                """).fetchone()
                aliases = store.db.execute("SELECT COUNT(*) FROM edition_aliases").fetchone()[0]
                indexed_alias = store.db.execute("""
                    SELECT a.source_id FROM edition_aliases a
                    WHERE EXISTS (SELECT 1 FROM chunks c WHERE c.source_unit_id=a.source_id)
                    LIMIT 1
                """).fetchone()
                if (
                    (publications, editions) != (audit["raw_publications"], audit["raw_editions"])
                    or kept != (audit["retained_publications"], audit["retained_editions"])
                    or kept[1] != manifest["indexed_source_count"]
                    or manifest["indexed_languages"] != audit["retained_by_language"]
                    or manifest["deduplication"]["alias_fingerprint"] != audit["fingerprint"]
                    or aliases + kept[1] != editions
                    or aliases != pq.read_metadata(dest / "edition-aliases.parquet").num_rows
                    or indexed_alias
                ):
                    raise ValidationError("Indexed editions disagree with the deduplication audit")
    if manifest["chunk_count"] != pq.read_metadata(dest / "chunks.parquet").num_rows:
        raise ValidationError("Prepared chunk count disagrees with Parquet")


def verify_chemistry_evidence(config: Config, dest: Path) -> Path:
    """Verify both published evidence tables against canonical chunks without running retrieval."""
    started = time.perf_counter()
    spans = prepare_verified_span_map(config, "chemistry")
    qa = config.datasets["chemistry"].qa
    identity = {"span_map": spans.name, "qas": qa.identity(("qas", "qa_pair_provenance"))}
    receipt = config.output_dir / "verified-qa" / "chemistry" / digest(identity)
    if receipt.is_dir():
        read_json(receipt / "manifest.json")
        return receipt
    reader = DatasetReader(qa, hf_token(config.env_file))
    questions = [verified_query_from_row(row, "chemistry") for row in reader.read("qas")]
    if not questions or len({q.id for q in questions}) != len(questions):
        raise ValidationError("Expected nonempty, unique verified question IDs")
    snippets = aliased = different_text = 0
    with CorpusStore(dest / "lookup.sqlite") as store:
        matches = verified_overlap_matches(questions, store, reader=reader)
        for q in questions:
            if not any(matches[q.id].values()):
                raise ValidationError(f"Question has no supporting chunks: {q.id}")
            for items in q.evidence_all_languages.values():
                for s in items or []:
                    alias = store.edition_alias(s["source_unit_id"])
                    snippets += 1
                    if alias:
                        aliased += 1
                        different_text += int(not alias.identical_text)
    with new_directory(receipt) as staging:
        write_json(
            staging / "manifest.json",
            {
                **identity,
                "corpus_fingerprint": read_json(dest / "manifest.json")["corpus_fingerprint"],
                "span_map_path": str(spans),
                "evidence_rows": read_json(spans / "manifest.json")["spans"],
                "questions": len(questions),
                "snippets": snippets,
                "aliased_snippets": aliased,
                "snippets_with_different_retrieval_text": different_text,
                "seconds": time.perf_counter() - started,
            },
        )
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("chunks", "dense", "bm25"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--prior-campaign", type=Path)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--model")
    parser.add_argument("--dedup-rule", action="append", choices=(*DEDUPLICATION_RULES, "none"))
    parser.add_argument("--verify-chemistry-evidence", action="store_true")
    parser.add_argument(
        "--reuse-only", action="store_true", help="Require prior vectors for every chunk"
    )
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config, deduplication_rules=args.dedup_rule)
    if args.verify_chemistry_evidence and (args.stage != "chunks" or args.corpus != "chemistry"):
        parser.error("--verify-chemistry-evidence requires the chemistry chunks stage")
    if args.reuse_only and args.stage != "dense":
        parser.error("--reuse-only applies to the dense stage")
    campaign = args.prior_campaign or config.prior_index_campaign
    if not campaign:
        parser.error("Set prior_index_campaign or --prior-campaign")
    corpus = args.corpus
    base = prior_artifact(campaign, f"chunks-{corpus}")
    if args.stage == "chunks":
        check_release_hashes(config, corpus)
        dest = prepare_corpus(
            config,
            corpus,
            prior_corpus=base,
            work_dir=args.work_dir,
            workers=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
        )
        check_prepared_corpus(config, corpus, dest)
        if args.verify_chemistry_evidence:
            receipt = verify_chemistry_evidence(config, dest)
            print(f"Verified chemistry evidence: {receipt}", file=sys.stderr)
    elif args.stage == "dense":
        if not args.model:
            parser.error("dense requires --model")
        prior = prior_artifact(campaign, f"dense-{corpus}-{args.model}")
        dest = extend_document_embeddings(
            config, corpus, args.model, prior, reuse_only=args.reuse_only
        )
    else:
        source = config.corpus_dir(corpus)
        meta = read_json(source / "manifest.json")
        key = meta["corpus_fingerprint"]
        prior = prior_artifact(campaign, f"bm25-{corpus}")
        prev = read_json(prior / "manifest.json")
        if prev["corpus_fingerprint"] != meta["incremental"]["prior_fingerprint"]:
            raise ValidationError("Prior BM25 references a different base corpus")
        dest = bm25_path(config, corpus)
        if not dest.exists():
            with TemporaryDirectory(dir=args.work_dir) as work:
                idx = build_index(
                    Path(work) / "index",
                    rows(source / "chunks.parquet", ["id", "language", "text"]),
                    key,
                    config.bm25,
                    prior=prior,
                )
                check_index(idx, config.bm25, key, meta["chunk_count"])
                with BM25Index(idx, config.bm25) as bm:
                    wanted = {
                        (r["id"], r["language"])
                        for r in rows(source / "chunks.parquet", ["id", "language"])
                    }
                    if wanted != set(bm.db.execute("SELECT id,language FROM documents")):
                        raise ValidationError(
                            "BM25 chunk or language coverage differs from the corpus"
                        )
                    if bm.db.execute(
                        "SELECT 1 FROM postings p LEFT JOIN documents d ON p.doc=d.doc WHERE d.id IS NULL LIMIT 1"
                    ).fetchone():
                        raise ValidationError("BM25 has an orphaned posting")
                if (
                    read_json(idx / "manifest.json")["incremental"]["reused"]
                    != meta["incremental"]["reused"]
                ):
                    raise ValidationError("Prior BM25 coverage differs from the prior corpus")
                publish(idx, dest, config.bm25, key, meta["chunk_count"])
        check_index(dest, config.bm25, key, meta["chunk_count"])
    print(dest)


if __name__ == "__main__":
    main()
