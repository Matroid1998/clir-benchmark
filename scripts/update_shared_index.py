"""Update one selected indexing stage using a previous Narval campaign."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from build_verified_bm25_index import check_index, publish

from clir_benchmark.artifacts import CorpusStore, rows
from clir_benchmark.config import load_config
from clir_benchmark.errors import ValidationError
from clir_benchmark.incremental_indexes import extend_document_embeddings, prior_artifact
from clir_benchmark.lexical import BM25Index, bm25_path, build_index
from clir_benchmark.pipeline import prepare_corpus
from clir_benchmark.util import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("chunks", "dense", "bm25"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--prior-campaign", type=Path)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--model")
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    campaign = args.prior_campaign or config.prior_index_campaign
    if not campaign:
        parser.error("Set prior_index_campaign or --prior-campaign")
    corpus = args.corpus
    base = prior_artifact(campaign, f"chunks-{corpus}")
    if args.stage == "chunks":
        dest = prepare_corpus(
            config,
            corpus,
            prior_corpus=base,
            work_dir=args.work_dir,
            workers=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
        )
        manifest = read_json(dest / "manifest.json")
        local_dir = config.datasets[corpus].corpus.local_dir
        if local_dir and (Path(local_dir) / "report.json").is_file():
            report = read_json(Path(local_dir) / "report.json")
            with CorpusStore(dest / "lookup.sqlite") as store:
                publications, editions = store.db.execute(
                    "SELECT COUNT(DISTINCT source_id), COUNT(*) FROM sources"
                ).fetchone()
            if (
                publications != report["configs"]["corpus"]
                or editions != manifest["source_count"]
                or manifest["languages"] != report["language_editions"]
            ):
                raise ValidationError("Prepared corpus disagrees with published release counts")
        if manifest["chunk_count"] != pq.read_metadata(dest / "chunks.parquet").num_rows:
            raise ValidationError("Prepared chunk count disagrees with Parquet")
    elif args.stage == "dense":
        if not args.model:
            parser.error("dense requires --model")
        prior = prior_artifact(campaign, f"dense-{corpus}-{args.model}")
        dest = extend_document_embeddings(config, corpus, args.model, prior)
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
