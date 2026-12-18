"""Race reviewed serial BM25 jobs against verified eight-worker replacements.

Deploy alongside an existing campaign. The original project, YAML, plan, and
all published result paths stay immutable. Only a winning, verified replacement
can retire its corresponding serial job and its still-blocked dependents.
"""

import argparse
import fcntl
import json
import logging
import os
import shlex
import subprocess
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from submit_reviewed_retrieval import GPU, RESOURCES, atomic_json, receipt, run_lane

from clir_benchmark.config import load_config
from clir_benchmark.errors import ValidationError
from clir_benchmark.lexical import bm25_path
from clir_benchmark.util import file_digest, read_json

HERE = Path(__file__).resolve().parent
WRAPPER = HERE / "narval_bm25_workers.sh"
WORKERS = 8
EXTRA = {
    "handoff": (1, 4, "00:30:00", 1),
    "retire": (1, 4, "00:10:00", 1),
    "summary": (2, 48, "12:00:00", 1),
}


def require(ok, message):
    if not ok:
        raise ValidationError(message)


def branch(plan, key):
    """Downstream closure, in the original topological submission order."""
    jobs = {}
    for job in plan["jobs"]:
        if job["key"] == key or any(p in jobs for p in job["afterok"] + job["aftercorr"]):
            jobs[job["key"]] = job
    require(key in jobs and jobs[key]["stage"] == "bm25", f"Unknown BM25 job {key}")
    require(
        all(j["stage"] in {"hybrid", "compare", "score"} for k, j in jobs.items() if k != key),
        "Unexpected dependent stage",
    )
    return jobs


def dependency(job, replacements):
    # Only edges internal to the replacement branch remain. Other component
    # results must have been completed and verified before cutover.
    return ",".join(
        kind + ":" + ":".join(ids)
        for kind in ("afterok", "aftercorr")
        if (ids := [replacements[k] for k in job[kind] if k in replacements])
    )


def status():
    out = subprocess.check_output(["squeue", "--me", "-h", "--array", "-o", "%F|%j|%T"], text=True)
    live = {}
    for line in out.splitlines():
        jid, name, state = line.split("|")
        live.setdefault(jid, []).append((name, state))
    return live


def active(live, jid, name, states):
    return bool(live.get(jid)) and all(n == name and state in states for n, state in live[jid])


def verified_pilot(config, config_path, corpus, pilot):
    require(
        pilot["corpus"] == corpus
        and pilot["workers"] == WORKERS
        and pilot["config_sha256"] == file_digest(config_path)
        and pilot["lexical_sha256"] == file_digest(HERE.parent / "src/clir_benchmark/lexical.py")
        and pilot["index_manifest"] == file_digest(bm25_path(config, corpus) / "manifest.json")
        and pilot["candidate_depth"] == config.hybrid.candidate_k
        and len(pilot["samples"]) == 2
        and pilot["serial_seconds"] > pilot["parallel_seconds"] > 0,
        "Missing or incompatible benchmark, or no speedup",
    )


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def cancel(jid):
    require(jid.isdecimal(), "Expected one Slurm job ID")
    result = subprocess.run(["scancel", jid], check=False)
    if result.returncode and jid in status():
        result.check_returncode()


def serial_outcome(jid):
    """An output can appear between the last check and Slurm cancelling the job."""
    for _ in range(30):
        lines = subprocess.check_output(
            ["sacct", "-XnP", "--array", "-j", jid, "-o", "JobID%40,State%50,ExitCode"],
            text=True,
        ).splitlines()
        for line in lines:
            task, state, exit_code = line.split("|")
            if task != jid + "_0":
                continue
            if state == "COMPLETED" and exit_code == "0:0":
                return "COMPLETED"
            if state.split()[0] in {"CANCELLED", "FAILED", "NODE_FAIL", "TIMEOUT", "OUT_OF_MEMORY"}:
                return state.split()[0]
        time.sleep(4)
    raise ValidationError(f"Could not verify final state of original {jid}. Retry handoff.")


def release(jid):
    subprocess.run(["scontrol", "release", jid], check=True)


def submit(campaign, cfg, action, key="", *, job=None, deps="", hold=False):
    stage = job["stage"] if job else action
    cpus, mem, wall, _ = (RESOURCES | EXTRA)[stage]
    name = "mc8-" + (key if job else (action + "-" + key).rstrip("-"))
    logs = campaign / "logs"
    if stage == "bm25":
        cpus = WORKERS
    cmd = [
        "sbatch",
        "--parsable",
        "--nodes=1",
        "--ntasks=1",
        "--account=def-mahyarh_" + ("gpu" if stage in GPU else "cpu"),
        f"--job-name={name}",
        f"--chdir={HERE.parent}",
        f"--cpus-per-task={cpus}",
        f"--mem={mem}G",
        f"--time={wall}",
        f"--output={logs}/{name}-%A_%a.out",
        f"--error={logs}/{name}-%A_%a.err",
    ]
    if stage in GPU:
        cmd.append("--gpus=a100:1")
    if stage == "bm25":
        cmd.append("--tmp=160G")
    if stage == "summary":
        cmd.append("--tmp=30G")
    if job:
        count = len(job["aliases"])
        cmd.append("--array=0" if count == 1 else f"--array=0-{count - 1}%8")
    if hold:
        cmd.append("--hold")
    if deps:
        cmd.extend(["--dependency=" + deps, "--kill-on-invalid-dep=yes"])
    args = ["bash", str(WRAPPER), str(campaign), "rollout", action, "--config", str(cfg)]
    if key:
        args.extend(["--key", key])
    cmd.append("--wrap=" + shlex.join(args))
    jid = subprocess.check_output(cmd, text=True).strip().split(";")[0]
    require(jid.isdecimal(), f"Invalid sbatch response {jid}")
    print("submitted", name, jid, deps, flush=True)
    return jid


class Rollout:
    def __init__(self, cfg):
        self.cfg = cfg.resolve()
        self.config = replace(load_config(self.cfg), bm25_workers=WORKERS)
        self.root = self.config.output_dir.parent
        self.state = self.root / "job_status/retrieval"
        self.plan = read_json(self.state / "plan.json")
        require(
            file_digest(self.cfg) == self.plan["configuration_sha256"]
            and self.config.cache_hybrid_candidates
            and self.config.retrieval_unit == "chunk",
            "Use the original reviewed configuration with cached chunk retrieval",
        )
        self.config = replace(self.config, baselines=tuple(self.plan["baselines"]))
        self.jobs = {j["key"]: j for j in self.plan["jobs"]}
        self.lock = self.state / "submit.lock"
        self.final = self.state / "final.json"
        self.gates = self.state.parent / "reviewed-jobs.json"
        self.audit = self.state / "bm25-workers"
        self.signature = file_digest(self.state / "plan.json")

    def path(self, key):
        return self.audit / key / "race.json"

    def record(self, key):
        race = read_json(self.path(key))
        require(
            race["plan"] == self.signature and race["key"] == key and race["workers"] == WORKERS,
            "Replacement record differs from pinned plan",
        )
        return race

    def save(self, race):
        atomic_json(self.path(race["key"]), race)

    def submit(self, *args, **kwargs):
        return submit(self.root, self.cfg, *args, **kwargs)

    def start(self, corpus, pilot_path):
        pilot = read_json(pilot_path)
        verified_pilot(self.config, self.cfg, corpus, pilot)
        with locked(self.lock):
            final = read_json(self.final)
            live = status()
            for key, job in self.jobs.items():
                if job["stage"] != "bm25" or job["corpus"] != corpus or key not in final["jobs"]:
                    continue
                serial = final["jobs"][key]
                if self.path(key).exists():
                    race = self.record(key)
                    if race.get("released") or race.get("winner"):
                        print("existing", key, race["parallel"])
                        continue
                else:
                    if receipt(self.state, job, 0).exists() or not active(
                        live, serial, "clir-" + key, {"RUNNING"}
                    ):
                        print("skipping", key)
                        continue
                    directory = self.path(key).parent
                    directory.mkdir(parents=True, exist_ok=True)
                    race = dict(
                        key=key,
                        serial=serial,
                        plan=self.signature,
                        workers=WORKERS,
                        pilot=pilot,
                        parallel=self.submit("search", key, job=job, hold=True),
                    )
                    self.save(race)
                # Arm the two one-shot callbacks before letting the search start.
                if "handoff" not in race:
                    race["handoff"] = self.submit(
                        "handoff", key, deps="afterok:" + race["parallel"]
                    )
                    self.save(race)
                if "retire" not in race:
                    race["retire"] = self.submit("retire", key, deps="afterany:" + race["serial"])
                    self.save(race)
                release(race["parallel"])
                race["released"] = True
                self.save(race)

    def search(self, key):
        from verify_bm25_workers import verify_result

        job = self.jobs[key]
        race = self.record(key)
        require(
            os.environ["SLURM_ARRAY_JOB_ID"] == race["parallel"]
            and int(os.environ["SLURM_CPUS_PER_TASK"]) >= WORKERS,
            "Wrong job or CPU allocation",
        )
        if receipt(self.state, job, 0).exists():
            return
        result = run_lane(self.config, job, 0)
        selection = read_json(self.root / "inputs/selection.json")[job["corpus"]]
        verification = verify_result(self.config, job, result, selection)
        atomic_json(
            self.path(key).with_name("verified.json"),
            {
                "plan": self.signature,
                "job": race["parallel"],
                "result": result,
                "verification": verification,
            },
        )
        print(json.dumps(verification))

    def retire(self, key):
        # This callback is also released on a failed or cancelled original.
        with locked(self.lock):
            race = self.record(key)
            path = receipt(self.state, self.jobs[key], 0)
            if race.get("winner") == "parallel" or race.get("switching") or not path.exists():
                return
            original = read_json(path)
            require(
                original.get("bm25_workers", 1) == 1
                and (Path(original["report"]) / "per_query.json").is_file(),
                "Missing serial report",
            )
            if active(status(), race["parallel"], "mc8-" + key, {"PENDING", "RUNNING"}):
                cancel(race["parallel"])
            self.discard(race)

    def downstream(self, key):
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])
        job = self.jobs[key]
        path = receipt(self.state, job, index)
        with locked(path.with_suffix(".lock")):
            final = read_json(self.final)
            require(
                final["jobs"][key] == os.environ["SLURM_ARRAY_JOB_ID"], "Superseded downstream job"
            )
            if not path.exists():
                atomic_json(path, run_lane(self.config, job, index))

    def summary(self):
        from summarize_reviewed import summarize

        require(
            read_json(self.gates)["summary"] == os.environ["SLURM_JOB_ID"], "Superseded summary"
        )
        counts = summarize(self.root, self.cfg)
        atomic_json(
            self.state.parent / "summary.done.json",
            dict(**counts, job=os.environ["SLURM_JOB_ID"], config_sha256=file_digest(self.cfg)),
        )
        print(counts)

    def validate_winner(self, race):
        item = read_json(self.path(race["key"]).with_name("verified.json"))
        require(
            item["plan"] == self.signature and item["job"] == race["parallel"],
            "Stale replacement verification",
        )
        result = item["result"]
        verification = item["verification"]
        job = self.jobs[race["key"]]
        selected = read_json(self.root / "inputs/selection.json")[job["corpus"]]
        require(
            result["corpus"] == job["corpus"]
            and result["baseline"] == job["baseline"]
            and result["language"] == job["language"]
            and result["bm25_workers"] == WORKERS
            and verification["eligible"] == selected["eligible"]
            and verification["questions"] == selected["selected"],
            "Wrong result or coverage",
        )
        for name in (
            "manifest.json",
            "per_query.json",
            "report.json",
            "candidates.parquet",
            "run.parquet",
            "timings.parquet",
        ):
            path = (
                Path(
                    result["report"] if name in ("per_query.json", "report.json") else result["run"]
                )
                / name
            )
            require(file_digest(path) == verification["sha256"][name], "Verified output changed")
        return result

    def prepare(self, race, final, gates, live):
        key = race["key"]
        jobs = branch(self.plan, key)
        original = final["jobs"]
        require(original[key] == race["serial"], "Serial parent changed")
        for child, job in jobs.items():
            if child == key:
                continue
            require(
                active(live, original[child], "clir-" + child, {"PENDING"})
                and len(live[original[child]]) == len(job["aliases"]),
                f"Original dependent no longer pending: {child}",
            )
            for parent in job["afterok"] + job["aftercorr"]:
                if parent not in jobs:
                    base = self.jobs[parent]
                    require(
                        all(
                            receipt(self.state, base, i).exists()
                            for i in range(len(base["aliases"]))
                        ),
                        f"Missing saved parent {parent}",
                    )
        require(
            active(live, gates["summary"], "clir-summary", {"PENDING"})
            or active(live, gates["summary"], "mc8-summary", {"PENDING"}),
            "Expected the pending campaign summary",
        )
        # The ID of every newly held job is persisted before any serial work
        # can be stopped. All descendants are still blocked on this parent.
        require(
            race.get("old_summary", gates["summary"]) == gates["summary"],
            "Summary changed since partial handoff. Rebuild held jobs before retry.",
        )
        race["old_jobs"] = {k: original[k] for k in jobs}
        race["old_summary"] = gates["summary"]
        replacements = race.setdefault("replacements", {key: race["parallel"]})
        for child, job in jobs.items():
            if child not in replacements:
                # This callback already ran after the verified BM25 job. Its
                # ID may now be older than Slurm's completed-job retention.
                deps = dependency(job, {k: v for k, v in replacements.items() if k != key})
                replacements[child] = self.submit(
                    "downstream", child, job=job, deps=deps, hold=True
                )
                self.save(race)
        changes = {original[k]: jid for k, jid in replacements.items()}
        by_id = {jid: self.jobs[k] for k, jid in original.items()}
        needed = []
        for jid in final["afterok"]:
            if jid in changes or jid in live:
                needed.append(changes.get(jid, jid))
            else:
                job = by_id[jid]
                require(
                    all(receipt(self.state, job, i).exists() for i in range(len(job["aliases"]))),
                    f"Missing terminal results {jid}",
                )
        require(needed, "No pending terminal jobs")
        if not race.get("summary"):
            race["afterok"] = needed
            race["summary"] = self.submit("summary", deps="afterok:" + ":".join(needed), hold=True)
            self.save(race)
        return jobs

    def discard(self, race):
        # Never touch the original graph if its result was published first.
        live = status()
        if race.get("summary") and active(live, race["summary"], "mc8-summary", {"PENDING"}):
            cancel(race["summary"])
        for k in reversed(list(branch(self.plan, race["key"]))):
            jid = race.get("replacements", {}).get(k)
            if k != race["key"] and active(live, jid, "mc8-" + k, {"PENDING"}):
                cancel(jid)
        race["switching"] = False
        race["winner"] = "serial"
        self.save(race)

    def publish(self, race, result, final, gates):
        key = race["key"]
        target = receipt(self.state, self.jobs[key], 0)
        with locked(target.with_suffix(".lock")):
            if target.exists() and read_json(target) != result:
                # A serial job cancelled during finalization has no live
                # descendants. Preserve its receipt but use the verified branch.
                require(
                    race.get("serial_state")
                    in {"CANCELLED", "FAILED", "NODE_FAIL", "TIMEOUT", "OUT_OF_MEMORY"},
                    "Unexpected serial result",
                )
                atomic_json(self.path(key).with_name("late-serial.json"), read_json(target))
            atomic_json(target, result)
        # The old array dependencies use kill-on-invalid-dep. A cancelled
        # parent invalidates only this branch and its pending summary.
        final["jobs"].update(race["replacements"])
        final["afterok"] = race["afterok"]
        gates["summary"] = race["summary"]
        atomic_json(self.final, final)
        atomic_json(self.gates, gates)
        ledger = self.state / "submissions.tsv"
        seen = {line.split("\t")[1] for line in ledger.read_text().splitlines()}
        with ledger.open("a") as handle:
            for child, jid in race["replacements"].items():
                if jid not in seen:
                    job = self.jobs[child]
                    print(
                        child,
                        jid,
                        len(job["aliases"]),
                        dependency(job, race["replacements"]),
                        sep="\t",
                        file=handle,
                    )
        # Idempotent recovery if the submitter exits between two releases.
        launched = race.setdefault("activated", [])
        for jid in [*(v for k, v in race["replacements"].items() if k != key), race["summary"]]:
            if jid not in launched:
                release(jid)
                launched.append(jid)
                self.save(race)
        race["winner"] = "parallel"
        race["switching"] = False
        self.save(race)

    def handoff(self, key):
        race = self.record(key)
        if race.get("winner"):
            return
        if not race.get("switching") and receipt(self.state, self.jobs[key], 0).exists():
            return self.retire(key)
        result = self.validate_winner(race)
        with locked(self.lock):
            race = self.record(key)
            if race.get("winner"):
                return
            for record in self.audit.glob("*/race.json"):
                other = read_json(record)
                require(
                    other["key"] == key or not other.get("switching"),
                    f"Finish interrupted handoff of {other['key']} first",
                )
            final, gates = read_json(self.final), read_json(self.gates)
            serial = race["serial"]
            path = receipt(self.state, self.jobs[key], 0)
            if not race.get("switching"):
                if path.exists():
                    return self.discard(race)
                live = status()
                require(
                    active(live, serial, "clir-" + key, {"RUNNING"}), "Serial job no longer running"
                )
                self.prepare(race, final, gates, live)
                live = status()
                if path.exists():
                    return self.discard(race)
                require(
                    active(live, serial, "clir-" + key, {"RUNNING"}), "Serial job state changed"
                )
                for child, jid in race["replacements"].items():
                    if child != key:
                        require(
                            active(live, jid, "mc8-" + child, {"PENDING"}),
                            "Replacement not pending",
                        )
                require(
                    active(live, race["summary"], "mc8-summary", {"PENDING"}), "Missing summary"
                )
                race["switching"] = True
                self.save(race)
            else:
                require(
                    gates["summary"] in (race["old_summary"], race["summary"]),
                    "Another handoff changed the summary during recovery",
                )
            if active(status(), serial, "clir-" + key, {"RUNNING"}):
                if not path.exists():
                    cancel(serial)
            race["serial_state"] = serial_outcome(serial)
            self.save(race)
            if race["serial_state"] == "COMPLETED":
                require(path.exists(), "Completed serial job missing receipt")
                return self.discard(race)
            self.publish(race, result, final, gates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("start", "search", "retire", "handoff", "downstream", "summary")
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--corpus")
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--key")
    args = parser.parse_args()
    campaign = Rollout(args.config)
    if args.action == "start":
        if not args.pilot or not args.corpus:
            parser.error("start requires --pilot and --corpus")
        campaign.start(args.corpus, args.pilot)
    elif args.action == "summary":
        campaign.summary()
    else:
        require(args.key in campaign.jobs, "Missing or unknown job key")
        getattr(campaign, args.action)(args.key)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
