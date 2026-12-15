import json
import runpy
from pathlib import Path

import pytest
import yaml
from test_pipeline import write_rows

from clir_benchmark import hyde, translation
from clir_benchmark.config import QUESTION_LANGUAGE, load_config
from clir_benchmark.errors import ValidationError
from clir_benchmark.generation import ChatCompletionsClient, output_model
from clir_benchmark.util import digest, file_digest, read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
assemble = runpy.run_path(str(ROOT / "scripts/assemble_reviewed_generations.py"))["assemble"]


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("offline assembly initialized an API client")

    monkeypatch.setattr(ChatCompletionsClient, "__init__", forbidden)
    previous = tmp_path / "previous/artifacts"
    december = tmp_path / "generations/december"
    recipe = ROOT / "configs/verified-20261213-query-generation.yaml"
    raw = yaml.safe_load(recipe.read_text())
    raw["read_only_artifact_roots"] = [str(previous), str(december)]
    raw["output_dir"] = "output"
    raw["baselines"] = ["translate-dense", "rerank-translate-hybrid", "hyde-bm25"]
    raw["datasets"] = {"un": raw["datasets"]["un"]}
    raw["datasets"]["un"]["qa"]["local_dir"] = "inputs"
    raw["query_generation"]["corpus_languages"] = {"un": ["fr", "zh"]}
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    config = load_config(config_path)
    old = {"_id": "old", "question_language": "fr", "question": "Quelle règle ?"}
    new = {"_id": "new", "question_language": "zh", "question": "有什么规定？"}
    write_rows(tmp_path / "inputs", "qas", [old, new])

    def ledger(root, row, target, *, limit=16384, status="success", parent=None):
        native = target == QUESTION_LANGUAGE
        namespace = "hyde" if native else "translation"
        language = row["question_language"] if native else target
        route = output_model(config, language, getattr(config, namespace))
        payload = (hyde if native else translation).request_payload(route, "un", row, language)
        payload["max_tokens"] = limit
        key = digest(
            {
                "schema": 1,
                "query_id": row["_id"],
                "endpoint": route.endpoint,
                "payload": payload,
                **({"corpus": "un"} if native else {}),
            }
        )
        field = "hypothetical_document" if native else "translation"
        response = {
            "model": route.model,
            "choices": [
                {
                    "finish_reason": {"refused": "content_filter", "failed": "length"}.get(
                        status, "stop"
                    ),
                    "message": {"content": json.dumps({field: "cached response"})},
                }
            ],
            "usage": {"cost": 0.01, "prompt_tokens": 12, "completion_tokens": 3},
        }
        outcome = "success" if status == "success" else "failed"
        write_json(
            root / f"{namespace}_requests/{key}.json",
            {
                "request_key": key,
                "payload": payload,
                "status": outcome,
                "attempts": [{"status": outcome, "seconds": 3, "response": response}],
                "text": "cached response" if status == "success" else None,
                "prior_request_keys": [parent] if parent else [],
            },
        )
        return key

    ledger(previous, old, "zh", limit=8192, status="refused")
    ledger(december, new, "fr")
    ledger(december, {**new, "_id": "removed"}, "fr")
    retry = ledger(previous, old, QUESTION_LANGUAGE, limit=8192, status="failed")
    ledger(previous, old, QUESTION_LANGUAGE, parent=retry)
    ledger(december, new, QUESTION_LANGUAGE)
    return config_path, previous, december, tmp_path / "receipts/assembled.json"


def test_replay_preserves_identity_refusal_and_retry_accounting(cohort):
    config_path, previous, _, receipt = cohort
    config = load_config(config_path)
    result = assemble(*cohort)
    assert result == read_json(receipt) == assemble(*cohort)
    assert result["questions"] == {"un": 2}
    assert result["new_api_attempts"] == 0
    assert len(result["tables"]) == 3
    assert result["requests"]["translation_requests"]["unique_ledgers"] == 2
    assert result["requests"]["hyde_requests"]["unique_ledgers"] == 3
    assert not list(config.output_dir.rglob("*.lock"))
    for source in previous.glob("*_requests/*.json"):
        assert source.samefile(config.output_dir / source.relative_to(previous))
    _, records, manifest = translation.load_translations(config, "un", "zh")
    assert manifest["summary"]["provider_refused_count"] == 1
    identity, refusal = records
    assert identity["status"] == "identity" and identity["text"] == identity["original_text"]
    assert refusal["text"] is None and refusal["api_cost_usd"] == 0.01
    assert refusal["estimated_cost_usd"] is None
    _, records, manifest = hyde.load_hyde(config, "un", QUESTION_LANGUAGE)
    assert manifest["summary"]["api_attempts"] == 3
    assert manifest["new_api_attempts"] == 0 and manifest["cached_requests"] == 2
    assert records[1]["attempts"] == 2 and records[1]["generation_seconds"] == 6
    assert records[1]["api_cost_usd"] == 0.02


def test_missing_cache_fails_closed_and_disabled_stage_is_ignored(cohort):
    config_path, _, december, receipt = cohort
    next((december / "hyde_requests").glob("*.json")).unlink()
    with pytest.raises(ValidationError, match="Missing cached generation"):
        assemble(*cohort, baselines=["hyde-dense"])
    assert not receipt.exists()
    result = assemble(*cohort, baselines=["rerank-translate-bm25"])
    assert {row["language"] for row in result["tables"]} == {"fr", "zh"}
    assert not (load_config(config_path).output_dir / "hyde").exists()


def test_wrong_transfer_checksum_and_corrupt_published_accounting(cohort):
    _, _, december, receipt = cohort
    path = next((december / "hyde_requests").glob("*.json"))
    checksums = receipt.parent / "december.sha256"
    checksums.parent.mkdir()
    checksums.write_text(f"{'0' * 64}  {path.relative_to(december)}\n")
    with pytest.raises(ValidationError, match="checksum mismatch"):
        assemble(*cohort, baselines=["hyde-dense"])
    assert not receipt.exists()
    checksums.write_text(f"{file_digest(path)}  {path.relative_to(december)}\n")
    result = assemble(*cohort, baselines=["hyde-dense"])
    manifest = Path(result["tables"][0]["path"]) / "manifest.json"
    data = read_json(manifest)
    data["summary"]["api_attempts"] = 0
    write_json(manifest, data)
    with pytest.raises(ValidationError, match="disagrees with cached requests"):
        assemble(*cohort, baselines=["hyde-dense"])


def test_missing_local_mirror_cannot_trigger_a_download(cohort):
    config_path, _, _, receipt = cohort
    raw = yaml.safe_load(config_path.read_text())
    del raw["datasets"]["un"]["qa"]["local_dir"]
    config_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError, match="local verified-qas"):
        assemble(*cohort)
    assert not receipt.exists()
