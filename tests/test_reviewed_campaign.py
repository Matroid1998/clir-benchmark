"""Offline tests for reviewed cohort, dependencies and pooled comparisons."""

import csv
import shlex
from pathlib import Path

import pytest

from clir_benchmark.errors import ValidationError
from clir_benchmark.util import file_digest, read_json, write_json

CHEMISTRY = "configs/verified-20261217-chemistry-retrieval.yaml"


@pytest.fixture
def stages(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import reviewed_campaign
    import stage_reviewed_inputs
    import summarize_reviewed

    return reviewed_campaign, stage_reviewed_inputs, summarize_reviewed


@pytest.fixture
def deployed(stages, tmp_path, monkeypatch):
    campaign, _, _ = stages
    run = tmp_path / "chemistry campaign"
    path = run / "project" / CHEMISTRY
    path.parent.mkdir(parents=True)
    path.write_bytes((campaign.PROJECT / CHEMISTRY).read_bytes())
    monkeypatch.chdir(run / "project")
    monkeypatch.setattr(campaign, "RUN", run)
    monkeypatch.setattr(campaign, "STATE", run / "job_status")
    monkeypatch.setattr(campaign, "TRANSFER", run / "receipts")
    monkeypatch.setattr(campaign, "GENERATION", run / "generations/assembled.json")
    for name in ("inputs", "december"):
        inventory = campaign.TRANSFER / f"{name}.sha256"
        inventory.parent.mkdir(exist_ok=True)
        inventory.write_text(name)
        (campaign.TRANSFER / f"{name}-verified.sha256").write_text(file_digest(inventory))
    return campaign, path


def test_chemistry_launch_and_resume_use_one_deployed_config(deployed, monkeypatch):
    import submit_reviewed_retrieval

    campaign, path = deployed
    state = campaign.STATE
    write_json(
        state / "reviewed-index-jobs.json",
        {"chemistry": {"chunks": "10", "bm25": "11", "dense": {"bge-m3": "12"}}, "un": {}},
    )
    submitted = {}
    commands = []

    def fake_slurm(args, text):
        if args[0] == "sacct":
            return "PENDING\n"
        if args[0] == "squeue":
            return "\n".join(submitted)
        assert args[0] == "sbatch"
        cmd = shlex.split(args[-1].removeprefix("--wrap="))
        assert cmd[cmd.index("--config") + 1] == str(path)
        job = str(100 + len(submitted))
        submitted[job] = args
        return job

    def retrieval(args, check):
        assert check and args[3:] == ["--config", str(path), "--after", "chemistry=102"]
        commands.append(args[2])
        submit_reviewed_retrieval.main(args[2:])

    monkeypatch.setattr(campaign.subprocess, "check_output", fake_slurm)
    monkeypatch.setattr(campaign.subprocess, "run", retrieval)
    campaign.main(["relevance", "--config", CHEMISTRY])
    assert len(submitted) == 1
    assert "--dependency=afterok:10" in submitted["100"]
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValidationError, match="configuration changed"):
        campaign.main(["prepare", "--config", CHEMISTRY])
    path.write_bytes((campaign.PROJECT / CHEMISTRY).read_bytes())
    campaign.main(["prepare", "--config", CHEMISTRY])
    assert len(submitted) == 3
    assert "--dependency=afterok:100:101:11:12" in submitted["102"]
    for _ in range(2):
        campaign.main(["launch", "--config", CHEMISTRY])
    assert commands == ["submit", "resume"]
    assert len(submitted) == 90
    assert "--dependency=afterok:102" in submitted["103"]
    assert read_json(state / "retrieval/gates.json") == {"chemistry": "102"}
    final = read_json(state / "retrieval/final.json")
    assert "--dependency=afterok:" + ":".join(sorted(final["afterok"])) in submitted["189"]


def test_chemistry_worker_assembles_prior_and_local_caches(deployed, monkeypatch):
    campaign, path = deployed
    run = campaign.RUN
    write_json(run / "inputs/selection.json", {"chemistry": {"selected": 4000}})
    monkeypatch.setenv("SLURM_JOB_ID", "52")

    def assemble(config_path, previous, december, receipt):
        assert config_path == path
        assert previous == run.parent / "narval-20261213-verified-retrieval/artifacts"
        assert december == run / "generations/december"
        assert receipt == campaign.GENERATION
        return {"questions": {"chemistry": 4000}, "tables": [{}] * 8, "new_api_attempts": 0}

    monkeypatch.setattr(campaign, "assemble", assemble)
    args = ["worker", "generations", "all", file_digest(path), "--config", CHEMISTRY]
    campaign.main(args)
    done = read_json(campaign.STATE / "generations.done.json")
    assert done["config_sha256"] == file_digest(path)
    assert done["questions"] == {"chemistry": 4000}
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValidationError, match="configuration changed"):
        campaign.main(args)


def test_chemistry_ready_checks_all_generation_tables(deployed, monkeypatch):
    campaign, path = deployed
    config = campaign.load_config(path)
    revision = config.datasets["chemistry"].qa.revision
    write_json(
        campaign.RUN / "inputs/selection.json",
        {"chemistry": {"revision": revision, "selected": 1, "eligible": 2}},
    )
    write_json(campaign.STATE / "reviewed-index-jobs.json", {"chemistry": {"dense": {}}})
    checks = {"questions": 1, "eligible_query_settings": 2}
    monkeypatch.setattr(campaign, "check", lambda *_: checks)
    monkeypatch.setenv("SLURM_JOB_ID", "79")
    tables = []
    for lang in ("de", "en", "es", "fr", "ja", "ru", "zh", "question-language"):
        hyde = lang == "question-language"
        folder = config.output_dir / lang
        write_json(folder / "manifest.json", {"language": lang})
        table = folder / ("passages.parquet" if hyde else "queries.parquet")
        table.write_bytes(b"fixture")
        tables.append(
            dict(
                corpus="chemistry",
                language=lang,
                stage="hyde" if hyde else "translate",
                path=str(folder),
                summary={"query_count": 1},
                table_sha256=file_digest(table),
                manifest_sha256=file_digest(folder / "manifest.json"),
            )
        )
    assembly = dict(
        config_sha256=file_digest(path),
        questions={"chemistry": 1},
        new_api_attempts=0,
        tables=tables,
    )
    args = ["worker", "ready", "chemistry", file_digest(path), "--config", CHEMISTRY]
    write_json(campaign.GENERATION, {**assembly, "tables": tables[:-1]})
    with pytest.raises(ValidationError, match="Missing .*hyde"):
        campaign.main(args)
    write_json(campaign.GENERATION, assembly)
    campaign.main(args)
    assert read_json(campaign.STATE / "ready-chemistry.done.json")["job"] == "79"


def test_chemistry_summary_worker_does_not_require_legal_history(deployed, monkeypatch):
    campaign, path = deployed
    run, state = campaign.RUN, campaign.STATE / "retrieval"
    report = run / "artifacts/fixture"
    monkeypatch.setenv("SLURM_JOB_ID", "53")
    write_json(run / "inputs/selection.json", {"chemistry": {"selected_ids": ["q"], "eligible": 1}})
    write_json(
        state / "plan.json",
        dict(
            configuration_sha256=file_digest(path), corpora=["chemistry"], results=["result.json"]
        ),
    )
    identity = dict(corpus="chemistry", baseline="bm25")
    write_json(
        state / "result.json",
        dict(**identity, alias=None, language=None, run=str(report), report=str(report)),
    )
    write_json(
        report / "manifest.json",
        dict(corpus_fingerprint="f", query_fingerprint="q", relevance_hash="r"),
    )
    write_json(
        report / "per_query.json",
        [
            dict(
                **identity,
                model=None,
                query_id="q",
                setting_id="s",
                regime="mixed",
                metrics={"Recall@1": 1},
            )
        ],
    )
    campaign.main(["worker", "summary", "all", file_digest(path), "--config", CHEMISTRY])
    receipt = read_json(campaign.STATE / "summary.done.json")
    assert receipt["evaluated"] == receipt["setting_rows"] == 1 and receipt["combined_un"] == 0
    assert read_json(run / "summary/manifest.json")["config_sha256"] == file_digest(path)


def test_reviewed_subset_after_removal(stages, monkeypatch):
    _, stage, _ = stages
    monkeypatch.setitem(stage.COUNTS, "un", (2, 1, 2))

    def item(q):
        return dict(
            _id=q,
            question=q,
            question_language="en",
            evidence_all_languages={"en": ["yes"], "fr": []},
        )

    old = {q: (q, "en") for q in ("old", "discard", "new")}
    added = {"discard", "new"}
    current = [item("old"), item("new")]
    assert stage.select(current, old, added, "un") == ({"new"}, 2)
    with pytest.raises(ValueError, match="changed"):
        stage.select([item("old"), dict(item("new"), question="other")], old, added, "un")
    with pytest.raises(ValueError, match="retained"):
        stage.select([item("new")], old, added, "un")


def test_cpu_job_invokes_deployed_wrapper_and_skips_only_finished_gates(
    stages, tmp_path, monkeypatch
):
    campaign, _, _ = stages
    monkeypatch.setattr(campaign, "STATE", tmp_path)
    monkeypatch.setattr(campaign, "completed_gates", lambda m: {"900"})
    calls = []

    def fake(args, **opts):
        calls.append(args)
        return "123\n" if args[0] == "sbatch" else "PENDING\n"

    monkeypatch.setattr(campaign.subprocess, "check_output", fake)
    ledger = {}
    for _ in range(2):
        assert campaign.queue("ready", ledger, ["900", "901", None], "un") == "123"
    assert "--dependency=afterok:901" in calls[0]
    assert calls[0][-1].startswith("--wrap=bash " + str(campaign.SCRIPT) + " worker ready un ")
    assert [c[0] for c in calls] == ["sbatch", "sacct"]


@pytest.mark.parametrize("parallel", [False, True])
def test_summary_separates_current_and_matched_un_and_counts_cost_once(
    stages, tmp_path, monkeypatch, parallel
):
    _, _, summary = stages
    config = tmp_path / "project/configs/verified-20261213-retrieval.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("version: 1")
    state = tmp_path / "job_status/retrieval"
    write_json(
        tmp_path / "inputs/selection.json", {"un": {"selected_ids": ["q1", "q2"], "eligible": 2}}
    )
    write_json(tmp_path / "generations/december/cohort.json", {"un": {"retained": ["prior"]}})
    modes = ["bm25", "translate-bm25", "rerank-translate-bm25"]

    def rec(mode, qid, setting, value):
        return {
            "query_id": qid,
            "setting_id": setting,
            "corpus": "un",
            "regime": "pairwise",
            "baseline": mode,
            "model": None,
            "translation_language": "fr" if mode != "bm25" else None,
            "metrics": {"Recall@1": value},
            "retrieval_seconds_amortized": 1,
            "translation_seconds": 2,
            "translation_request_key": qid if mode != "bm25" else None,
            "translation_api_cost_usd": 0.1 if qid != "q2" else None,
        }

    for mode in modes:
        folder = tmp_path / mode
        write_json(
            folder / "manifest.json",
            dict(
                corpus_fingerprint="f",
                query_fingerprint="q",
                relevance_hash="r",
                **({"bm25_workers": 8} if parallel and mode == "translate-bm25" else {}),
            ),
        )
        write_json(
            folder / "per_query.json",
            [rec(mode, q, "s0", int(mode != "bm25")) for q in ("q1", "q2")],
        )
        write_json(
            state / (mode + ".done.json"),
            dict(
                baseline=mode,
                corpus="un",
                alias=None,
                language="fr" if mode != "bm25" else None,
                run=str(folder),
                report=str(folder),
                **({"bm25_workers": 8} if parallel and mode.startswith("rerank") else {}),
            ),
        )
    write_json(
        state / "plan.json",
        dict(
            configuration_sha256=file_digest(config),
            corpora=["un"],
            results=[m + ".done.json" for m in modes],
        ),
    )

    def fake_history(root, manifest, mode, *args):
        if mode.startswith("rerank-"):
            return None
        return root / "previous", [rec(mode, "prior", f"s{i}", 0) for i in range(7)]

    monkeypatch.setattr(summary, "historical_rows", fake_history)
    stats = summary.summarize(tmp_path)
    assert stats["evaluated"] == 3 and stats["combined_un"] == 2
    assert stats == summary.summarize(tmp_path)
    cost = read_json(tmp_path / "summary/manifest.json")["accounting"]["translation"]
    assert cost["unique_requests"] == 3
    assert cost["api_cost_usd"] == {"total": None, "unknown_requests": 1, "observed_subtotal": 0.2}
    with (tmp_path / "summary/settings.csv").open() as f:
        scored = {
            (r["cohort"], r["baseline"]): r for r in csv.DictReader(f) if r["setting_id"] == "s0"
        }
    assert float(scored["combined", "translate-bm25"]["delta_Recall@1"]) == pytest.approx(2 / 3)
    assert scored["current", "rerank-translate-bm25"]["estimated_pipeline_seconds_mean"] == ""
    assert ("combined", "rerank-translate-bm25") not in scored
    if parallel:
        translated = scored["current", "translate-bm25"]
        assert translated["bm25_workers"] == "8"
        assert translated["control_bm25_workers"] == "1"
        assert translated["bm25_worker_mismatch"] == "True"
        assert float(translated["delta_estimated_pipeline_seconds_mean"]) == 2
        assert scored["combined", "translate-bm25"]["historical_bm25_workers"] == "1"
        assert scored["current", "rerank-translate-bm25"]["bm25_worker_mismatch"] == "False"
    else:
        assert "bm25_workers" not in scored["current", "translate-bm25"]


def test_summary_rejects_conflicting_bm25_measurements(stages):
    _, _, summary = stages
    result = {"run": "fixture", "baseline": "rerank-hybrid", "bm25_workers": 8}
    with pytest.raises(ValidationError, match="Inconsistent BM25 worker counts"):
        summary.bm25_worker_count(result, {"parent_manifest": {"bm25_workers": 4}})
