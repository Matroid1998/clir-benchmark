"""Offline tests for reviewed cohort, dependencies and pooled comparisons."""

import csv
from pathlib import Path

import pytest

from clir_benchmark.util import file_digest, read_json, write_json


@pytest.fixture
def stages(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import reviewed_campaign
    import stage_reviewed_inputs
    import summarize_reviewed

    return reviewed_campaign, stage_reviewed_inputs, summarize_reviewed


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


def test_summary_separates_current_and_matched_un_and_counts_cost_once(
    stages, tmp_path, monkeypatch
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
            dict(corpus_fingerprint="f", query_fingerprint="q", relevance_hash="r"),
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
