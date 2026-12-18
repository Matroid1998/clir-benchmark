"""The rollout scheduler can be exercised without a GPU, network or Slurm."""

import importlib.util
import json
import shlex
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
from conftest import FixtureEncoder
from test_hyde import FixtureGenerator
from test_hyde_pipeline import fixture_hyde
from test_rerank_pipeline import FixtureReranker, forbidden
from test_translation import FixtureTranslator

from clir_benchmark.config import load_config
from clir_benchmark.errors import ValidationError
from clir_benchmark.hyde import prepare_hyde
from clir_benchmark.lexical import prepare_bm25
from clir_benchmark.pipeline import embed
from clir_benchmark.rerank_pipeline import rerank
from clir_benchmark.translation import prepare_translations
from clir_benchmark.util import read_json, write_json

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/submit_reviewed_retrieval.py"
SPEC = importlib.util.spec_from_file_location("reviewed", SCRIPT)
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


def test_chemistry_only_dag_keeps_all_encoders_and_baselines(monkeypatch):
    path = launcher.PROJECT / "configs/verified-20261217-chemistry-retrieval.yaml"
    config = load_config(path)
    monkeypatch.setattr(launcher.subprocess, "check_output", forbidden)
    plan = launcher.build_plan(path, config, config.datasets)
    assert plan["corpora"] == ["chemistry"]
    assert plan["tasks"] == {"cpu": 297, "gpu": 216}
    assert len(set(plan["results"])) == len(plan["results"]) == 297
    jobs = {j["key"]: j for j in plan["jobs"]}
    assert len(jobs) == 86 and len(config.models) == 8
    assert {j["baseline"] for j in jobs.values()} == set(launcher.MODES)
    assert all(j["corpus"] == "chemistry" and not j["existing_parents"] for j in jobs.values())
    assert {j["language"] for j in jobs.values() if j["stage"] == "embed"} == {
        None,
        "de",
        "en",
        "es",
        "fr",
        "ja",
        "ru",
        "zh",
        "question-language",
    }


def test_campaign_dag_and_budgets(monkeypatch):
    config = load_config(launcher.CONFIG)
    monkeypatch.setattr(launcher.subprocess, "check_output", forbidden)
    plan = launcher.build_plan(launcher.CONFIG, config, config.datasets)
    assert plan["tasks"] == {"cpu": 755, "gpu": 548}
    assert len(set(plan["results"])) == len(plan["results"]) == 755
    jobs = {}
    for job in plan["jobs"]:
        key = job["key"]
        assert not job["existing_parents"]
        for dep in job["afterok"] + job["aftercorr"]:
            assert dep in jobs
            assert jobs[dep]["corpus"] == job["corpus"]
            assert jobs[dep]["language"] == job["language"]
            if dep in job["aftercorr"]:
                assert jobs[dep]["aliases"] == job["aliases"]
        jobs[key] = job
    assert len(jobs) == 218
    assert jobs["un-translate-fr-hybrid"]["afterok"] == ["un-translate-fr-bm25"]
    assert jobs["un-translate-fr-hybrid"]["aftercorr"] == ["un-translate-fr-dense"]
    assert jobs["un-translate-fr-score-hybrid"]["aftercorr"] == ["un-translate-fr-hybrid"]
    assert jobs["un-translate-fr-score-bm25"]["aftercorr"] == ["un-translate-fr-bm25"]
    assert jobs["un-translate-fr-compare-dense"]["aftercorr"] == ["un-translate-fr-score-dense"]
    assert jobs["un-hyde-question-language-score-dense"]["aftercorr"] == [
        "un-hyde-question-language-dense"
    ]
    assert {j["baseline"] for j in jobs.values()} == set(launcher.MODES)


def test_parallel_plan_keeps_serial_identity_and_selects_only_lexical_lanes(monkeypatch, capsys):
    monkeypatch.setattr(launcher.subprocess, "check_output", forbidden)
    config = load_config(launcher.CONFIG)
    serial = launcher.build_plan(launcher.CONFIG, config, ["chemistry"])
    assert all("bm25_workers" not in j for j in serial["jobs"])
    launcher.main(["plan", "--corpus", "chemistry", "--bm25-workers", "8"])
    parallel = json.loads(capsys.readouterr().out)
    assert parallel == launcher.build_plan(
        launcher.CONFIG, replace(config, bm25_workers=8), ["chemistry"]
    )
    for job in parallel["jobs"]:
        if job["baseline"].endswith(("bm25", "hybrid")):
            assert job.pop("bm25_workers") == 8
    assert parallel == serial
    with pytest.raises(SystemExit):
        launcher.main(["plan", "--bm25-workers", "0"])


def test_parallel_resources_and_resume(tmp_path, monkeypatch):
    config = replace(
        load_config(launcher.CONFIG),
        baselines=("dense", "bm25", "hybrid", "rerank-hybrid"),
        bm25_workers=8,
    )
    plan = launcher.build_plan(launcher.CONFIG, config, ["chemistry"])
    state = tmp_path / "state"
    calls = {}

    def fake_slurm(args, text):
        assert text
        if args[0] == "sacct":
            return "40|COMPLETED|0:0\n"
        assert args[0] == "sbatch"
        cmd = shlex.split(args[-1].removeprefix("--wrap="))
        key = cmd[cmd.index("--key") + 1]
        calls[key] = (args, cmd)
        return str(100 + len(calls))

    monkeypatch.setattr(launcher.subprocess, "check_output", fake_slurm)
    submit = partial(launcher.schedule, launcher.CONFIG, state, tmp_path)
    submit(plan, {"chemistry": "40"})
    for job in plan["jobs"]:
        args, cmd = calls[job["key"]]
        if job["stage"] == "bm25":
            assert {"--ntasks=1", "--cpus-per-task=8", "--mem=48G", "--tmp=160G"} <= set(args)
            assert cmd[:2] == ["env", "CLIR_BM25_PARALLEL=1"]
        else:
            assert f"--cpus-per-task={launcher.RESOURCES[job['stage']][0]}" in args
            assert cmd[0] == "bash"
    alternate = launcher.build_plan(launcher.CONFIG, replace(config, bm25_workers=1), ["chemistry"])
    with pytest.raises(ValidationError, match="BM25 workers"):
        submit(alternate, {"chemistry": "40"}, resume=True)


def test_parallel_workers_obey_plan_and_validate_bm25_resources(tmp_path, monkeypatch):
    config = replace(load_config(launcher.CONFIG), baselines=("dense", "bm25", "hybrid"))
    plan = launcher.build_plan(launcher.CONFIG, replace(config, bm25_workers=8), ["chemistry"])
    write_json(tmp_path / "plan.json", plan)
    calls = []

    def fake_lane(cfg, job, index):
        calls.append((job["stage"], cfg.bm25_workers))
        return {"ok": True}

    monkeypatch.setattr(launcher, "run_lane", fake_lane)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    run = partial(launcher.worker, launcher.CONFIG, config, tmp_path)
    with pytest.raises(ValidationError, match="SLURM_CPUS_PER_TASK"):
        run("chemistry-bm25")
    run("chemistry-hybrid")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    run("chemistry-bm25")
    run("chemistry-dense")
    assert calls == [("hybrid", 8), ("bm25", 8), ("dense", 1)]


def test_subset_has_no_implicit_parent_or_generation_stages(monkeypatch):
    config = replace(load_config(launcher.CONFIG), baselines=("rerank-bm25",))
    monkeypatch.setattr(launcher, "translation_languages", forbidden)
    monkeypatch.setattr(launcher, "hyde_languages", forbidden)
    jobs = launcher.plan_jobs(config, ["eurlex"])
    assert [job["stage"] for job in jobs] == ["score", "compare"]
    assert jobs[0]["existing_parents"] == ["bm25"]
    assert jobs[0]["aliases"] == [None]
    variant = replace(config, baselines=("hybrid",))
    jobs = launcher.plan_jobs(variant, ["eurlex"])
    assert len(jobs) == 1
    assert jobs[0]["existing_parents"] == ["bm25", "dense"]
    with pytest.raises(ValidationError, match="compact_chunk_rerank_cache"):
        launcher.plan_jobs(replace(config, compact_chunk_rerank_cache=False), ["eurlex"])


def test_submission_orders_matching_arrays_and_can_resume(tmp_path, monkeypatch):
    config = replace(
        load_config(launcher.CONFIG), baselines=("hybrid", "dense", "bm25", "rerank-hybrid")
    )
    plan = launcher.build_plan(launcher.CONFIG, config, ["un"])
    state, logs = tmp_path / "state", tmp_path / "logs"
    calls = {}
    active = []

    def fake_slurm(args, text):
        assert text
        if args[0] == "squeue":
            return "\n".join(active)
        if args[0] == "sacct":
            return "40|RUNNING|0:0\n"
        assert args[0] == "sbatch"
        if any(a.startswith("--dependency=") for a in args):
            assert "--kill-on-invalid-dep=yes" in args
        number = str(101 + len(calls))
        calls[number] = args
        return number + ";narval\n"

    monkeypatch.setattr(launcher.subprocess, "check_output", fake_slurm)
    submit = partial(launcher.schedule, launcher.CONFIG, state, logs, plan)
    with pytest.raises(ValidationError, match="--after"):
        submit({})
    result = submit({"un": "40"})
    assert result["afterok"] == ["106"]
    assert "--dependency=afterok:40" in calls["101"]
    assert "--dependency=afterok:40" in calls["102"]
    assert "--dependency=aftercorr:101" in calls["103"]
    assert "--dependency=afterok:102,aftercorr:103" in calls["104"]
    assert "--dependency=aftercorr:104" in calls["105"]
    assert "--array=0-7%2" in calls["105"] and "--gpus=a100:1" in calls["105"]
    assert "--dependency=aftercorr:105" in calls["106"]
    with pytest.raises(ValidationError, match="resume"):
        submit({"un": "40"})
    active[:] = list(calls)
    assert submit({"un": "40"}, resume=True) == result
    assert len(calls) == 6
    active.clear()
    for job in plan["jobs"][:4]:
        for i in range(len(job["aliases"])):
            write_json(launcher.receipt(state, job, i), {"done": True})
    retry = submit({"un": "40"}, resume=True)
    assert retry["afterok"] == ["108"]
    assert "--dependency=aftercorr:107" in calls["108"]
    assert len(calls) == 8


def test_completed_preparation_can_expire_from_slurm(tmp_path, monkeypatch):
    config = replace(load_config(launcher.CONFIG), baselines=("bm25",))
    plan = launcher.build_plan(launcher.CONFIG, config, config.datasets)
    dependencies = {}

    def fake_slurm(args, text):
        assert args[0] == "sacct"
        return "40|COMPLETED|0:0\n41|RUNNING|0:0\n42_0|COMPLETED|0:0\n"

    def fake_launch(config, logs, job, dependency):
        dependencies[job["corpus"]] = dependency
        return str(len(dependencies))

    monkeypatch.setattr(launcher.subprocess, "check_output", fake_slurm)
    monkeypatch.setattr(launcher, "submit_array", fake_launch)
    gates = {"chemistry": "40", "un": "41", "eurlex": "42"}
    launcher.schedule(launcher.CONFIG, tmp_path, tmp_path, plan, gates)
    assert dependencies == {"chemistry": "", "un": "afterok:41", "eurlex": "afterok:42"}


@pytest.mark.parametrize("bm25_workers", [1, 2])
def test_workers_end_to_end_with_cached_generations_and_no_live_models(
    tmp_path, tokenizer, monkeypatch, bm25_workers
):
    config, path = fixture_hyde(tmp_path, tokenizer)
    config = replace(
        config,
        baselines=launcher.MODES,
        cache_hybrid_candidates=True,
        compact_chunk_rerank_cache=True,
        hyde=replace(config.hyde, output_languages=("fr",)),
    )
    prepare_bm25(config, "eurlex")
    embed(config, "eurlex", "bge-m3", kind="document", encoder_factory=FixtureEncoder)
    generator, translator = FixtureGenerator("preuve"), FixtureTranslator()
    prepare_hyde(config, "eurlex", "fr", generator_factory=generator.factory)
    for lang in ("en", "fr"):
        prepare_translations(config, "eurlex", lang, translator_factory=translator.factory)
    scorer = FixtureReranker()
    monkeypatch.setattr(launcher, "embed", partial(embed, encoder_factory=FixtureEncoder))
    monkeypatch.setattr(launcher, "rerank", partial(rerank, reranker_factory=scorer.factory))
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", str(bm25_workers))
    state = tmp_path / "job_status/retrieval"
    plan = launcher.build_plan(path, replace(config, bm25_workers=bm25_workers), ["eurlex"])
    write_json(state / "plan.json", plan)
    for job in plan["jobs"]:
        launcher.worker(path, config, state, job["key"])
    assert len(generator.calls) == len(translator.calls) == 1
    files = sorted(state.glob("*.done.json"))
    assert {f.name for f in files} == set(plan["results"])
    rows = [read_json(f) for f in files]
    assert {r["baseline"] for r in rows} == set(launcher.MODES)
    assert {r["language"] for r in rows if r["baseline"] == "translate-bm25"} == {"en", "fr"}
    assert len({r["run"] for r in rows}) == len(rows)
    for r in rows:
        if bm25_workers > 1 and r["baseline"].endswith(("bm25", "hybrid")):
            assert r["bm25_workers"] == bm25_workers
        else:
            assert "bm25_workers" not in r
        assert (Path(r["report"]) / "analysis_manifest.json").is_file()
        assert (Path(r["run"]) / "run.parquet").is_file()
        per_query = read_json(Path(r["report"]) / "per_query.json")
        assert {item["query_id"] for item in per_query} == {"qbest"}
        if r["baseline"].startswith("rerank-"):
            report = read_json(Path(r["comparison"]) / "report.json")
            assert report["parent_baseline"] == r["baseline"].removeprefix("rerank-")
            assert report["reranked_report"] == r["report"]
            parent = next(
                p
                for p in rows
                if (p["baseline"], p["alias"], p["language"])
                == (report["parent_baseline"], r["alias"], r["language"])
            )
            assert report["parent_report"] == parent["report"]
        else:
            assert r["comparison"] is None
    assert scorer.calls and len(scorer.calls) == len(set(scorer.calls))
    monkeypatch.setattr(launcher, "run_lane", forbidden)
    for job in plan["jobs"]:
        launcher.worker(path, config, state, job["key"])
    path.write_text(path.read_text() + "\n# changed\n")
    with pytest.raises(ValidationError, match="changed"):
        launcher.worker(path, config, state, plan["jobs"][0]["key"])
