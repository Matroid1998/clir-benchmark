"""Select BGE-M3 vectors for every chunk of every benchmark-associated source."""

import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ART = HERE.parents[2] / "artifacts"
SHARED = ART / "narval-20261119-shared-indexes/artifacts"
TRANSFORMED = ART / "narval-20261120-transformed-retrieval/artifacts"
CACHE = ART / "analysis-matched-language"
MODEL = "bge-m3"
CORPORA = ("chemistry", "eurlex", "un")


def load(path):
    return json.loads(path.read_text())


def embedding(root, kind, fingerprint):
    paths = []
    for p in (root / "embeddings" / kind).glob("*/manifest.json"):
        m = load(p)
        if m["model"]["alias"] == MODEL and m["input_fingerprint"] == fingerprint:
            paths.append(p.parent)
    (path,) = paths
    return path


def documents(corpus):
    (relevance,) = (SHARED / "relevance" / corpus).glob("*/manifest.json")
    directory = embedding(SHARED, "document", load(relevance)["corpus_fingerprint"])
    (corpus_file,) = (SHARED / "corpus" / corpus).glob("*/chunks.parquet")
    chunks = pd.read_parquet(corpus_file, columns=["id", "language", "source_id"])
    judgments = pd.read_parquet(
        relevance.with_name("qrels.parquet"), columns=["chunk_id", "relevance"]
    )
    sources = chunks.loc[
        chunks.id.isin(judgments.loc[judgments.relevance.gt(0), "chunk_id"]), "source_id"
    ]
    selected = chunks.loc[chunks.source_id.isin(sources)]
    index = pd.read_parquet(directory / "rows.parquet", columns=["id"]).reset_index(
        names="position"
    )
    selected = selected.merge(index, on="id", validate="one_to_one").sort_values("position")
    positions = selected.position.to_numpy(dtype="<i8")
    digest = hashlib.sha256(positions.tobytes()).hexdigest()
    path = CACHE / directory.name / digest
    return selected.reset_index(drop=True), directory, path, relevance.parent


if __name__ == "__main__":
    for corpus in CORPORA:
        selected, directory, cache, _ = documents(corpus)
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "positions.json").write_text(json.dumps(selected.position.tolist()))
        print(corpus, directory.name, len(selected), cache, flush=True)
