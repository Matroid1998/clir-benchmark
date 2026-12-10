from dataclasses import replace

import numpy as np
import pytest
from conftest import FixtureEncoder
from test_pipeline import fixture_config, write_rows

from clir_benchmark.artifacts import rows
from clir_benchmark.embedding import load_embeddings
from clir_benchmark.errors import ValidationError
from clir_benchmark.incremental_indexes import extend_document_embeddings
from clir_benchmark.lexical import BM25Index, bm25_path, build_index, prepare_bm25
from clir_benchmark.pipeline import embed, prepare_corpus
from clir_benchmark.util import file_digest, read_json


def test_full_current_index_with_only_delta_work(tmp_path, chunker, monkeypatch):
    old, _ = fixture_config(tmp_path)
    old_dir = prepare_corpus(old, "eurlex", chunker=chunker)
    index = prepare_bm25(old, "eurlex")
    old_hash = file_digest(index / "index.sqlite")
    alias = "bge-m3"
    base = embed(old, "eurlex", alias, kind="document", encoder_factory=FixtureEncoder)["document"]
    base_vectors_hash = file_digest(base / "vectors.npy")
    old_data = list(rows(tmp_path / "dataset/data/corpus/train-00000.parquet"))
    data = [
        {**old_data[1], "text": "modified"},
        {**old_data[0], "title": "new title"},
        {**old_data[0], "_id": "new:en", "source_id": "new", "text": "extra"},
    ]
    # Explicitly include title on the first Arrow row for metadata-only edits.
    for row in data:
        row.setdefault("title", "")
    write_rows(tmp_path / "dataset", "corpus", data)
    current = replace(old, output_dir=tmp_path / "current")
    reference = replace(old, output_dir=tmp_path / "fresh")
    fresh = prepare_corpus(reference, "eurlex", chunker=chunker)
    split = chunker.split
    split_ids = []

    def track(unit):
        split_ids.append(unit.id)
        return split(unit)

    monkeypatch.setattr(chunker, "split", track)
    source = prepare_corpus(
        current, "eurlex", chunker=chunker, prior_corpus=old_dir, work_dir=tmp_path
    )
    assert split_ids == ["a:fr", "new:en"]
    for name in ("sources.parquet", "chunks.parquet"):
        assert list(rows(source / name)) == list(rows(fresh / name))
    m = read_json(source / "manifest.json")
    assert m["corpus_fingerprint"] == read_json(fresh / "manifest.json")["corpus_fingerprint"]
    assert m["incremental"]["reused"] == 1
    assert m["incremental"]["retired"] == 2
    previous_calls = []

    class TraceEncoder(FixtureEncoder):
        def encode(self, texts, kind):
            previous_calls.extend(texts)
            return super().encode(texts, kind)

    dense = extend_document_embeddings(current, "eurlex", alias, base, encoder_factory=TraceEncoder)
    assert previous_calls == ["modified", "extra"]
    assert (
        extend_document_embeddings(current, "eurlex", alias, base, encoder_factory=TraceEncoder)
        == dense
    )
    assert previous_calls == ["modified", "extra"]
    expected = embed(reference, "eurlex", alias, kind="document", encoder_factory=FixtureEncoder)[
        "document"
    ]
    vectors, audits, report = load_embeddings(dense)
    reference_vectors, reference_audits, reference_report = load_embeddings(expected)
    assert np.array_equal(vectors, reference_vectors)
    assert audits == reference_audits and report["truncation"] == reference_report["truncation"]
    with pytest.raises(ValidationError, match="incompatible"):
        extend_document_embeddings(current, "eurlex", "e5-large-instruct", base)
    dest = build_index(
        bm25_path(current, "eurlex"),
        rows(source / "chunks.parquet"),
        m["corpus_fingerprint"],
        current.bm25,
        prior=index,
    )
    with BM25Index(dest) as incremental, BM25Index(prepare_bm25(reference, "eurlex")) as clean:
        assert incremental.manifest["incremental"]["new"] == 2
        assert incremental.manifest["languages"] == clean.manifest["languages"]
        for languages in [("en",), ("fr",), ("en", "fr")]:
            queries = ["alpha", "extra", "modified", "preuve", "extra alpha"]
            assert list(incremental.search(queries, languages)) == list(
                clean.search(queries, languages)
            )
    assert file_digest(index / "index.sqlite") == old_hash
    assert file_digest(base / "vectors.npy") == base_vectors_hash


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], ["chunks-chemistry", "dense-chemistry-bge-m3"]),
        (["--baseline", "bm25"], ["chunks-chemistry", "bm25-chemistry"]),
        (
            [
                "--dedup-rule",
                "language-text",
                "--dedup-rule",
                "whole-document",
                "--verify-chemistry-evidence",
            ],
            ["chunks-chemistry", "dense-chemistry-bge-m3"],
        ),
        (
            ["--baseline", "bm25", "--baseline", "dense", "--model", "bge-m3"],
            ["chunks-chemistry", "bm25-chemistry", "dense-chemistry-bge-m3"],
        ),
    ],
)
def test_launcher_submits_only_selected_index_jobs(tmp_path, options, expected):
    import os
    import subprocess
    import sys
    from pathlib import Path

    import yaml

    repo = Path(__file__).resolve().parents[1]
    benchmark = tmp_path / "clir-benchmark"
    campaign = benchmark / "runs/new"
    base = benchmark / "runs/base"
    campaign.mkdir(parents=True)
    (base / "job_status").mkdir(parents=True)
    (campaign / "project").symlink_to(repo)
    (benchmark / "env.sh").touch()
    (benchmark / "venv/bin").mkdir(parents=True)
    (benchmark / "venv/bin/python").symlink_to(sys.executable)
    fixture_bin = tmp_path / "bin"
    fixture_bin.mkdir()
    for name, body in {
        "squeue": "exit 0",
        "sbatch": 'echo "$CLIR_INDEX_DEDUP_OVERRIDE|$CLIR_VERIFY_CHEMISTRY_EVIDENCE" >> "$CLIR_SHARED_RUN/selections"; echo 123',
    }.items():
        path = fixture_bin / name
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)
    conf = yaml.safe_load((repo / "configs/verified-20261209-chemistry-indexes.yaml").read_text())
    conf.update(baselines=["dense"], models=["bge-m3"], prior_index_campaign=str(base))
    config_path = tmp_path / "test.yaml"
    config_path.write_text(yaml.safe_dump(conf))
    env = {
        **os.environ,
        "SCRATCH": str(tmp_path),
        "CLIR_SHARED_RUN": str(campaign),
        "PATH": str(fixture_bin) + os.pathsep + os.environ["PATH"],
    }
    subprocess.run(
        [
            "bash",
            str(repo / "scripts/submit_shared_indexes.sh"),
            "all",
            "--config",
            str(config_path),
            *options,
        ],
        env=env,
        check=True,
        capture_output=True,
    )
    stages = [
        line.split("\t")
        for line in (campaign / "job_status/submissions.tsv").read_text().splitlines()
    ]
    assert [key for key, *_ in stages] == expected
    assert all(dep == "123" for _, _, dep, _ in stages[1:])
    selection = (
        "whole-document language-text|1" if "--verify-chemistry-evidence" in options else "|0"
    )
    assert (campaign / "selections").read_text().splitlines() == [selection] * len(expected)
