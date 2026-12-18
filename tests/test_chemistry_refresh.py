import runpy
import tarfile
from pathlib import Path

import pytest
from test_assemble_reviewed_generations import assemble, make_cohort

from clir_benchmark.config import load_config
from clir_benchmark.util import digest, file_digest, read_json, write_json

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
refresh = runpy.run_path(str(SCRIPTS / "stage_chemistry_refresh.py"))
packaging = runpy.run_path(str(SCRIPTS / "stage_reviewed_inputs.py"))
campaign = runpy.run_path(str(SCRIPTS / "run_generation_shards.py"))["campaign"]


def test_only_new_questions_enter_paid_shards():
    split = refresh["split_questions"]
    old = {"_id": "old", "question": "old text", "question_language": "en"}
    new = {**old, "_id": "added"}
    removed = {**old, "_id": "removed"}
    assert split([old, removed], [new, old], [new]) == {
        "retained": ["old"],
        "added": ["added"],
        "removed": ["removed"],
    }
    for change in [{"question_language": "de"}, {"question": "new text"}]:
        with pytest.raises(ValueError, match="changed"):
            split([old], [{**old, **change}], [])
    with pytest.raises(ValueError, match="Duplicate"):
        split([old], [old, old], [])
    with pytest.raises(ValueError, match="Refresh shard"):
        split([old], [old, new], [old, new])


@pytest.mark.parametrize("stage", ["translate", "generate-hyde"])
def test_offline_package_only_selected_stage(tmp_path, monkeypatch, stage):
    cfg, previous, addition, receipt = make_cohort(tmp_path, monkeypatch, "chemistry", refresh=True)
    translating = stage == "translate"
    assemble(
        cfg,
        previous,
        addition,
        receipt,
        baselines=["translate-dense" if translating else "hyde-dense"],
    )
    config = load_config(cfg)
    root = config.output_dir
    write_json(
        root / "cohort.json",
        {
            "chemistry": {
                "added": ["added", "old"],
                "revision": config.datasets["chemistry"].qa.revision,
            }
        },
    )
    plan = campaign(config, [stage], 250)
    jobs = root / "jobs" / digest(plan)
    write_json(jobs / "plan.json", plan)
    verified = [
        {
            "path": lane["artifact"],
            "stage": stage,
            "manifest_sha256": file_digest(Path(lane["artifact"]) / "manifest.json"),
        }
        for lane in plan["lanes"]
    ]
    write_json(jobs / "verified.json", verified)
    (root / ".env").write_text("never package")
    (root / "unused.lock").touch()
    disabled = "hyde" if translating else "translation"
    write_json(root / f"{disabled}_requests/unused.json", {})
    target = tmp_path / "transfer"
    package = packaging["package_generations"]
    package(root, target)
    package(root, target)
    summary = read_json(root / "generation-summary.json")
    assert summary["total_requests"] == 2
    assert summary["total_work"]["attempts"] == (2 if translating else 3)
    assert summary["total_work"]["failed_attempts"] == 1
    assert summary["total_work"]["provider_cost_usd"] == (0.02 if translating else 0.03)
    with tarfile.open(target / "december.tar.gz") as f:
        names = f.getnames()
    assert not any(disabled in name or name.endswith((".env", ".lock")) for name in names)
    assert len([n for n in names if "_requests/" in n]) == summary["total_work"]["attempts"]
    write_json(jobs / "verified.json", verified[:-1])
    with pytest.raises(ValueError):
        package(root, target)


def test_unpriced_retry_keeps_total_unknown():
    history = [
        {"status": "failed", "response": None, "seconds": None},
        {
            "status": "success",
            "response": {"usage": {"cost": 0.1, "prompt_tokens": 10}},
            "seconds": 3,
        },
    ]
    result = packaging["request_work"](history)
    assert result["unpriced_attempts"] == 1 and result["priced_subtotal_usd"] == 0.1
    assert result["provider_cost_usd"] is result["input_tokens"] is result["seconds"] is None
