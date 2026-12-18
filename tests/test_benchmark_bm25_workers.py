from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("mismatch", [None, "score", "order", "empty"])
def test_benchmark_compares_every_result_in_both_orders(tmp_path, monkeypatch, mismatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_bm25_workers as pilot

    local = tmp_path / "local"
    local.mkdir()
    for name in ("index.sqlite", "manifest.json"):
        (tmp_path / name).write_bytes(b"fixture")
    monkeypatch.setattr(pilot, "bm25_path", lambda *args: tmp_path)
    samples = [("pair", ("en",), ["one", "two"]), ("mixed", ("en", "fr"), ["three"])]
    monkeypatch.setattr(pilot, "samples", lambda *args: samples)
    order = []

    def create(path, config, workers):
        assert path == local

        def search(queries, languages, k):
            order.append(workers)
            assert k == 1000
            ranking = [("first", 2.0), ("second", 1.0)]
            if len(languages) == 2:
                if mismatch == "empty":
                    ranking = []
                if workers == 8 and mismatch == "score":
                    ranking[1] = ("second", 1.000000000000001)
                if workers == 8 and mismatch == "order":
                    ranking.reverse()
            return [ranking for _ in queries]

        return nullcontext(SimpleNamespace(search=search))

    monkeypatch.setattr(pilot, "search_index", create)
    ticks = iter([0, 8, 8, 10, 10, 12, 12, 20])
    monkeypatch.setattr(pilot, "perf_counter", lambda: next(ticks))
    config = SimpleNamespace(bm25=None, hybrid=SimpleNamespace(candidate_k=1000))
    if mismatch:
        with pytest.raises(ValueError, match="failed verification at mixed"):
            pilot.benchmark(config, "fixture", 8, local)
    else:
        receipt = pilot.benchmark(config, "fixture", 8, local)
        assert receipt["speedup"] == 4
        assert [s["setting"] for s in receipt["samples"]] == ["pair", "mixed"]
    assert order == [1, 8, 8, 1]
