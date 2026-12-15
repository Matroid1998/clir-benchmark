import runpy
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import FixtureEncoder
from test_pipeline import write_rows

from clir_benchmark.config import Config, DatasetSpec, SharedSentenceConfig, SourceSpec
from clir_benchmark.errors import ValidationError
from clir_benchmark.lexical import bm25_path, prepare_bm25
from clir_benchmark.pipeline import embed, embedding_path, model_spec, prepare_corpus
from clir_benchmark.shared_chunks import shared_identity
from clir_benchmark.util import file_digest, read_json, write_json

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
launcher = runpy.run_path(str(SCRIPTS / "submit_reviewed_indexes.py"))
launch = launcher["launch"]
ALIAS = "bge-m3"


def release(root, corpus):
    tables = {"corpus": "document" if corpus == "un" else "article"}
    if corpus == "eurlex":
        tables["annexes"] = "annex"
    for table, kind in tables.items():
        write_rows(
            root,
            table,
            [
                {
                    "_id": kind,
                    "parent_document_id": "parent",
                    "unit_type": kind,
                    "text": {"en": "body", "fr": "texte"},
                    "available_languages": ["en", "fr"],
                    "source_unit_ids": {"en": f"{kind}:en", "fr": f"{kind}:fr"},
                }
            ],
        )
    inventory = {
        str(p.relative_to(root)): {"sha256": file_digest(p), "bytes": p.stat().st_size}
        for p in root.rglob("*.parquet")
    }
    write_json(root / "manifest.json", {"files": inventory})
    write_json(root / "report.json", {"configs": dict.fromkeys(tables, 1)})
    source = SourceSpec("fixture/release", "a" * 40, str(root))
    return DatasetSpec(source, source, "verified-multilingual-v1")


@pytest.fixture
def campaign(tmp_path, chunker):
    prior = tmp_path / launcher["NOVEMBER"]
    run = tmp_path / "reviewed"
    spec = release(prior / "inputs/un", "un")
    policy = SharedSentenceConfig(models=(ALIAS,), icu_version="73.2")
    chunker.manifest = shared_identity(policy)
    old = Config(prior / "artifacts", {"un": spec}, chunking=policy)
    artifacts = {
        "chunks-un": prepare_corpus(old, "un", chunker=chunker),
        "bm25-un": prepare_bm25(old, "un"),
        f"dense-un-{ALIAS}": embed(
            old, "un", ALIAS, kind="document", encoder_factory=FixtureEncoder
        )["document"],
    }
    (prior / "job_status").mkdir()
    for key, directory in artifacts.items():
        (prior / f"job_status/{key}-old.done").write_text(f"{directory}\n")
    reviewed = run / "inputs/un"
    write_json(reviewed / "manifest.json", read_json(Path(spec.corpus.local_dir) / "manifest.json"))
    qa = replace(spec.qa, local_dir=str(reviewed), revision="b" * 40)
    current = replace(
        old,
        datasets={"un": replace(spec, qa=qa)},
        output_dir=run / "artifacts",
        read_only_artifact_roots=(old.output_dir,),
    )
    return current, old


def test_un_preview_subset_and_repeated_staging(campaign):
    current, old = campaign
    path = Path("fixture.yaml")
    launch(path, current, ["un"], True, [ALIAS])
    assert not current.output_dir.exists()
    result = launch(path, current, ["un"], True, [], submit=True)
    assert result == {"un": {"chunks": None, "bm25": None, "dense": {}}}
    assert not (current.output_dir / "embeddings").exists()
    assert current.corpus_dir("un").resolve() == old.corpus_dir("un")
    assert bm25_path(current, "un").resolve() == bm25_path(old, "un")
    for _ in range(2):
        result = launch(path, current, ["un"], True, [ALIAS], submit=True)
        assert result["un"]["dense"] == {ALIAS: None}
        assert (
            read_json(current.output_dir.parent / "job_status/reviewed-index-jobs.json") == result
        )
    model = model_spec(current, ALIAS)
    assert embedding_path(current, "un", model, "document").resolve() == embedding_path(
        old, "un", model, "document"
    )


def test_un_rejects_changed_source_and_encoder_before_linking(campaign):
    current, _ = campaign
    different = replace(current, runtime=replace(current.runtime, batch_size=123))
    with pytest.raises(ValidationError, match="prior document vectors"):
        launch(Path("x"), different, ["un"], False, [ALIAS], submit=True)
    path = Path(current.datasets["un"].qa.local_dir) / "manifest.json"
    manifest = read_json(path)
    next(iter(manifest["files"].values()))["sha256"] = "0" * 64
    write_json(path, manifest)
    with pytest.raises(ValidationError, match="UN source hashes"):
        launch(Path("x"), current, ["un"], True, [], submit=True)
    assert not current.output_dir.exists()


def test_incremental_job_ids_prior_selection_and_disabled_backends(tmp_path, monkeypatch):
    run = tmp_path / "reviewed"
    config = Config(run / "artifacts", {})
    calls = []

    def scheduler(command, *, text, env):
        calls.append(command)
        corpus = command[command.index("--corpus") + 1]
        assert env["CLIR_SHARED_RUN"] == str(run)
        assert command[command.index("--prior-campaign") + 1] == str(
            tmp_path / launcher["PRIOR"][corpus]
        )
        return (
            f"Active chunks-{corpus} 45\n"
            f"Submitted dense-{corpus}-{ALIAS} 46 (after 45)\n"
            f"Complete bm25-{corpus}\n"
        )

    monkeypatch.setattr(subprocess, "check_output", scheduler)
    monkeypatch.setitem(launch.__globals__, "validate_prior", lambda *args: {})
    result = launch(
        Path("fixture.yaml"), config, ["chemistry", "eurlex"], False, [ALIAS], submit=True
    )
    assert len(calls) == 2 and all("bm25" not in cmd for cmd in calls)
    for corpus in ("chemistry", "eurlex"):
        assert result[corpus] == {"chunks": "45", "dense": {ALIAS: "46"}}
    result = launch(Path("fixture.yaml"), config, ["eurlex"], True, [], submit=True)
    assert "--model" not in calls[-1] and "dense" not in calls[-1]
    assert result["eurlex"] == {"chunks": "45", "dense": {}, "bm25": None}


def test_incremental_legal_inventory_includes_annexes(tmp_path, monkeypatch, chunker):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    update = runpy.run_path(str(SCRIPTS / "update_shared_index.py"))
    root = tmp_path / "release"
    spec = release(root, "eurlex")
    config = Config(tmp_path / "artifacts", {"eurlex": spec}, chunking=chunker.config)
    directory = prepare_corpus(config, "eurlex", chunker=chunker)
    update["check_release_hashes"](config, "eurlex")
    update["check_prepared_corpus"](config, "eurlex", directory)
    write_json(root / "report.json", {"configs": {"corpus": 1, "annexes": 0}})
    with pytest.raises(ValidationError, match="inventory"):
        update["check_prepared_corpus"](config, "eurlex", directory)
    manifest = read_json(root / "manifest.json")
    manifest["files"]["data/annexes/train-00000.parquet"]["sha256"] = "f" * 64
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ValidationError, match="indexing shards"):
        update["check_release_hashes"](config, "eurlex")
