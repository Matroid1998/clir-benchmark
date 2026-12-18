"""Exercise live campaign replacement offline using real plan and receipt layouts."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from clir_benchmark.config import load_config
from clir_benchmark.errors import ValidationError
from clir_benchmark.util import file_digest, read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
KEY = "chemistry-bm25"
HYBRID = "chemistry-hybrid"
HYDE = "chemistry-hyde-question-language"


class Slurm:
    def __init__(self):
        self.live = {}
        self.submitted = {}
        self.actions = []

    def check_output(self, args, text):
        assert text
        if args[0] == "squeue":
            return "".join(
                f"{jid}|{name}|{state}\n"
                for jid, (name, state, size) in self.live.items()
                for _ in range(size)
            )
        assert args[0] == "sbatch"
        jid = str(1000 + len(self.submitted))
        self.submitted[jid] = args
        name = next(s.split("=", 1)[1] for s in args if s.startswith("--job-name="))
        self.live[jid] = (name, "PENDING", 8 if "--array=0-7%8" in args else 1)
        return f"{jid};narval\n"

    def run(self, args, check):
        *command, jid = args
        assert jid in self.live
        if command == ["scancel"]:
            assert not check
            self.live.pop(jid)
        else:
            assert check
            assert command == ["scontrol", "release"]
            assert "--hold" in self.submitted[jid]
        self.actions.append((args[0], jid))
        return SimpleNamespace(returncode=0)


@pytest.fixture
def campaign(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import rollout_bm25_workers as rollout
    from submit_reviewed_retrieval import build_plan

    slurm = Slurm()
    monkeypatch.setattr(rollout, "subprocess", slurm)
    monkeypatch.setattr(rollout, "serial_outcome", lambda jid: "CANCELLED", raising=False)
    raw = yaml.safe_load((ROOT / "configs/verified-20261217-chemistry-retrieval.yaml").read_text())
    raw["output_dir"] = "artifacts"
    raw["baselines"] = [b for b in raw["baselines"] if "translate" not in b]
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(raw))
    state = tmp_path / "job_status/retrieval"
    plan = build_plan(cfg, load_config(cfg), ["chemistry"])
    write_json(state / "plan.json", plan)
    c = rollout.Rollout(cfg)
    ids = {k: str(i) for i, k in enumerate(c.jobs, 100)}
    for key, job in c.jobs.items():
        if job["stage"] in ("embed", "dense") or key.endswith("-dense"):
            for i in range(len(job["aliases"])):
                write_json(rollout.receipt(state, job, i), {"done": True})
        else:
            status = "RUNNING" if key == KEY else "PENDING"
            slurm.live[ids[key]] = ("clir-" + key, status, len(job["aliases"]))
    terminal = [
        "chemistry-compare-hybrid",
        "chemistry-compare-bm25",
        "chemistry-compare-dense",
        HYDE + "-hybrid",
    ]
    write_json(c.final, {"jobs": ids, "afterok": [ids[k] for k in terminal]})
    write_json(c.gates, {"summary": "99", "ready-chemistry": "98"})
    slurm.live["99"] = ("clir-summary", "PENDING", 1)
    (state / "submissions.tsv").write_text("")
    write_json(tmp_path / "inputs/selection.json", {"chemistry": {"selected": 2, "eligible": 3}})
    index = tmp_path / "index"
    write_json(index / "manifest.json", {"chunk_count": 1})
    monkeypatch.setattr(rollout, "bm25_path", lambda *args: index)
    pilot = tmp_path / "pilot.json"
    write_json(
        pilot,
        dict(
            corpus="chemistry",
            workers=8,
            config_sha256=file_digest(cfg),
            lexical_sha256=file_digest(ROOT / "src/clir_benchmark/lexical.py"),
            index_manifest=file_digest(index / "manifest.json"),
            candidate_depth=1000,
            samples=[{}, {}],
            serial_seconds=2,
            parallel_seconds=1,
        ),
    )
    return SimpleNamespace(
        c=c,
        ids=ids,
        pilot=pilot,
        slurm=slurm,
        rollout=rollout,
        target=rollout.receipt(state, c.jobs[KEY], 0),
    )


def start(f):
    f.c.start("chemistry", f.pilot)
    return f.c.record(KEY)


def verified(f, key=KEY):
    start(f)
    race = f.c.record(key)
    f.slurm.live.pop(race["parallel"])
    run = f.c.root / "artifacts/runs" / key
    report = f.c.root / "artifacts/reports" / key
    files = [
        run / "manifest.json",
        run / "run.parquet",
        run / "timings.parquet",
        run / "candidates.parquet",
        report / "per_query.json",
        report / "report.json",
    ]
    for p in files:
        write_json(p, {"ok": True})
    item = dict(
        plan=f.c.signature,
        job=race["parallel"],
        result=dict(
            corpus="chemistry",
            baseline=f.c.jobs[key]["baseline"],
            language=f.c.jobs[key]["language"],
            bm25_workers=8,
            run=str(run),
            report=str(report),
        ),
        verification=dict(eligible=3, questions=2, sha256={p.name: file_digest(p) for p in files}),
    )
    path = f.c.path(key).with_name("verified.json")
    write_json(path, item)
    return path


def serial_result(f):
    report = f.c.root / "artifacts/reports/original"
    write_json(report / "per_query.json", [])
    write_json(f.target, {"report": str(report)})
    f.slurm.live.pop(f.ids[KEY], None)


def test_only_running_jobs_start_once_after_callbacks_armed(campaign):
    f = campaign
    race = start(f)
    assert start(f) == race
    assert not f.c.path(HYDE + "-bm25").exists()
    assert len(f.slurm.submitted) == 3
    assert {"--cpus-per-task=8", "--mem=48G", "--tmp=160G", "--hold", "--array=0"} <= set(
        f.slurm.submitted[race["parallel"]]
    )
    assert "--dependency=afterok:" + race["parallel"] in f.slurm.submitted[race["handoff"]]
    assert "--dependency=afterany:" + race["serial"] in f.slurm.submitted[race["retire"]]
    assert f.slurm.actions == [("scontrol", race["parallel"])]


@pytest.mark.parametrize(
    "field,value",
    [
        ("serial_seconds", 1),
        ("parallel_seconds", 0),
        ("workers", 4),
        ("corpus", "eurlex"),
        ("lexical_sha256", "bad"),
        ("config_sha256", "bad"),
        ("index_manifest", "bad"),
        ("candidate_depth", 100),
        ("samples", []),
    ],
)
def test_reject_unverified_launch(campaign, field, value):
    f = campaign
    write_json(f.pilot, {**read_json(f.pilot), field: value})
    with pytest.raises(ValidationError, match="benchmark"):
        start(f)
    assert not f.slurm.submitted and not f.slurm.actions


@pytest.mark.parametrize("wrong_job,cpus", [(True, 8), (False, 7)])
def test_search_rejects_unexpected_allocation(campaign, monkeypatch, wrong_job, cpus):
    f = campaign
    race = start(f)
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", race["serial"] if wrong_job else race["parallel"])
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", str(cpus))
    monkeypatch.setattr(f.rollout, "run_lane", lambda *args: pytest.fail("search ran"))
    with pytest.raises(ValidationError, match="allocation"):
        f.c.search(KEY)


def test_retire_requires_a_published_serial_result(campaign):
    f = campaign
    race = start(f)
    f.c.retire(KEY)
    assert race["parallel"] in f.slurm.live
    serial_result(f)
    f.c.retire(KEY)
    f.c.retire(KEY)
    f.c.handoff(KEY)
    assert f.c.record(KEY)["winner"] == "serial"
    assert f.slurm.actions == [("scontrol", race["parallel"]), ("scancel", race["parallel"])]
    assert read_json(f.c.final)["jobs"] == f.ids
    assert read_json(f.c.gates)["summary"] == "99"


@pytest.mark.parametrize("problem", ["missing", "stale", "hash", "coverage", "child", "dense"])
def test_failed_verification_never_cancels_original(campaign, problem):
    f = campaign
    p = verified(f)
    item = read_json(p)
    if problem == "missing":
        p.unlink()
    elif problem == "stale":
        write_json(p, {**item, "job": "99999"})
    elif problem == "hash":
        write_json(Path(item["result"]["report"]) / "per_query.json", ["changed"])
    elif problem == "coverage":
        item["verification"]["eligible"] = 2
        write_json(p, item)
    elif problem == "child":
        f.slurm.live[f.ids[HYBRID]] = ("clir-" + HYBRID, "RUNNING", 8)
    else:
        f.rollout.receipt(f.c.state, f.c.jobs["chemistry-dense"], 7).unlink()
    with pytest.raises((FileNotFoundError, ValidationError)):
        f.c.handoff(KEY)
    assert not f.target.exists() and f.ids[KEY] in f.slurm.live
    assert read_json(f.c.final)["jobs"] == f.ids
    assert not any(command == "scancel" for command, _ in f.slurm.actions)


def test_parallel_winner_preserves_graph_and_summary_on_retry(campaign):
    f = campaign
    result = read_json(verified(f))["result"]
    f.c.handoff(KEY)
    race = f.c.record(KEY)
    assert race["winner"] == "parallel" and read_json(f.target) == result
    jobs = race["replacements"]
    assert read_json(f.c.final)["jobs"] == f.ids | jobs
    assert jobs[KEY] == race["parallel"]
    assert f.slurm.actions[1] == ("scancel", race["serial"])
    assert set(f.slurm.actions[2:]) == {
        ("scontrol", jid) for jid in [race["summary"], *[v for k, v in jobs.items() if k != KEY]]
    }
    for k, jid in jobs.items():
        cmd = f.slurm.submitted[jid]
        assert "--hold" in cmd
        if k.endswith("-hybrid"):
            assert "--array=0-7%8" in cmd
        if "-score-" in k:
            assert "--gpus=a100:1" in cmd
        if k in (HYBRID, "chemistry-score-bm25"):
            assert not any(arg.startswith("--dependency=") for arg in cmd)
    assert (
        "--dependency=aftercorr:" + jobs[HYBRID]
        in f.slurm.submitted[jobs["chemistry-score-hybrid"]]
    )
    for kind in ("hybrid", "bm25"):
        assert (
            "--dependency=aftercorr:" + jobs["chemistry-score-" + kind]
            in f.slurm.submitted[jobs["chemistry-compare-" + kind]]
        )
    expected = [
        jobs["chemistry-compare-hybrid"],
        jobs["chemistry-compare-bm25"],
        f.ids[HYDE + "-hybrid"],
    ]
    assert read_json(f.c.gates) == {"summary": race["summary"], "ready-chemistry": "98"}
    assert "--dependency=afterok:" + ":".join(expected) in f.slurm.submitted[race["summary"]]
    assert read_json(f.c.final)["afterok"] == expected
    actions = list(f.slurm.actions)
    f.c.handoff(KEY)
    f.c.retire(KEY)
    start(f)
    assert f.slurm.actions == actions
    assert len((f.c.state / "submissions.tsv").read_text().splitlines()) == len(jobs)


def test_serial_finishes_while_replacements_are_held(campaign, monkeypatch):
    f = campaign
    verified(f)
    prepare = f.c.prepare

    def original_finishes(*args):
        result = prepare(*args)
        serial_result(f)
        return result

    monkeypatch.setattr(f.c, "prepare", original_finishes)
    f.c.handoff(KEY)
    race = f.c.record(KEY)
    assert race["winner"] == "serial"
    assert read_json(f.c.final)["jobs"] == f.ids
    assert read_json(f.c.gates)["summary"] == "99"
    assert all(jid not in f.slurm.live for jid in [*race["replacements"].values(), race["summary"]])
    assert all(jid not in f.ids.values() for _, jid in f.slurm.actions)


@pytest.mark.parametrize("outcome", ["COMPLETED", "CANCELLED"])
def test_late_serial_receipt_during_cancel(campaign, monkeypatch, outcome):
    f = campaign
    result = read_json(verified(f))["result"]

    def late_receipt(jid):
        assert f.slurm.actions[-1] == ("scancel", jid)
        serial_result(f)
        return outcome

    monkeypatch.setattr(f.rollout, "serial_outcome", late_receipt)
    f.c.handoff(KEY)
    race = f.c.record(KEY)
    assert race["serial_state"] == outcome
    original = {"report": str(f.c.root / "artifacts/reports/original")}
    if outcome == "COMPLETED":
        assert race["winner"] == "serial" and read_json(f.target) == original
        assert read_json(f.c.final)["jobs"] == f.ids
        assert read_json(f.c.gates)["summary"] == "99"
        assert all(
            jid not in f.slurm.live for jid in [*race["replacements"].values(), race["summary"]]
        )
    else:
        assert race["winner"] == "parallel" and read_json(f.target) == result
        assert read_json(f.c.path(KEY).with_name("late-serial.json")) == original


@pytest.mark.parametrize("reverse", [False, True])
def test_two_verified_branches_retain_each_others_dependencies(campaign, reverse):
    f = campaign
    second = HYDE + "-bm25"
    f.slurm.live[f.ids[second]] = ("clir-" + second, "RUNNING", 1)
    verified(f)
    verified(f, second)
    first, last = (second, KEY) if reverse else (KEY, second)
    f.c.handoff(first)
    first_race = f.c.record(first)
    f.c.handoff(last)
    last_race = f.c.record(last)
    assert first_race["winner"] == last_race["winner"] == "parallel"
    assert last_race["old_summary"] == first_race["summary"]
    updated = f.ids | first_race["replacements"] | last_race["replacements"]
    assert read_json(f.c.final)["jobs"] == updated
    assert read_json(f.c.gates)["summary"] == last_race["summary"]
    expected = [
        updated["chemistry-compare-hybrid"],
        updated["chemistry-compare-bm25"],
        updated[HYDE + "-hybrid"],
    ]
    assert read_json(f.c.final)["afterok"] == expected
    assert "--dependency=afterok:" + ":".join(expected) in f.slurm.submitted[last_race["summary"]]


def test_interrupted_handoff_resumes_without_duplicate_releases(campaign, monkeypatch):
    f = campaign
    verified(f)
    release = f.rollout.release

    def interrupt(jid):
        if f.c.record(KEY).get("activated"):
            raise RuntimeError("interrupted release")
        release(jid)

    with monkeypatch.context() as m:
        m.setattr(f.rollout, "release", interrupt)
        with pytest.raises(RuntimeError, match="interrupted release"):
            f.c.handoff(KEY)
    partial = f.c.record(KEY)
    assert partial["switching"] and len(partial["activated"]) == 1
    original_submissions = dict(f.slurm.submitted)
    ledger = f.c.state / "submissions.tsv"
    original_ledger = ledger.read_text()
    f.c.retire(KEY)
    f.c.handoff(KEY)
    race = f.c.record(KEY)
    assert race["winner"] == "parallel"
    assert f.slurm.submitted == original_submissions
    assert ledger.read_text() == original_ledger
    released = [jid for action, jid in f.slurm.actions if action == "scontrol"]
    assert len(released) == len(set(released))
    assert set(released) == set(race["replacements"].values()) | {race["summary"]}


def test_resume_reuses_winning_workers_only_on_replaced_branch(campaign, monkeypatch):
    import submit_reviewed_retrieval as launcher

    f = campaign
    c = f.c
    verified(f)
    args = (c.cfg, c.state, c.root / "logs", c.plan, {"chemistry": "98"})
    with pytest.raises(ValidationError, match="Resolve active BM25"):
        launcher.schedule(*args, resume=True)
    c.handoff(KEY)
    race = c.record(KEY)
    assert launcher.migrated_workers(c.state) == dict.fromkeys(race["replacements"], 8)

    # Model an expired Slurm ledger. Only the missing lanes need resubmission.
    pending = {}

    def submit(cfg, logs, job, dependency):
        pending[job["key"]] = job
        return str(2000 + len(pending))

    monkeypatch.setattr(launcher, "completed_gates", lambda gates: set(gates.values()))
    monkeypatch.setattr(launcher, "subprocess", SimpleNamespace(check_output=lambda *a, **kw: ""))
    monkeypatch.setattr(launcher, "submit_array", submit)
    launcher.schedule(*args, resume=True)
    assert KEY not in pending
    assert pending[HYBRID]["bm25_workers"] == 8
    assert pending["chemistry-compare-hybrid"]["migrated"]
    assert "bm25_workers" not in pending[HYDE + "-bm25"]
    assert "migrated" not in pending[HYDE + "-hybrid"]
    assert file_digest(c.state / "plan.json") == c.signature
    write_json(c.path(KEY), {**race, "plan": "wrong"})
    with pytest.raises(ValidationError, match="Invalid BM25 rollout state"):
        launcher.migrated_workers(c.state)
