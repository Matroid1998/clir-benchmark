"""Render cross-language Recall@10, generation costs, and reranking latency."""

import argparse
import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reranker_table import DIM, combine
from score import ART, CACHE, HERE, evaluate

RERANKED = HERE.parent / "question_23_cross_language_recall" / "reranker_recall_by_setting.csv"
PAIR_INVENTORY = RERANKED.with_name("recall_by_language_pair.csv")
CORPORA = {"chemistry": "Google Patents Chemistry", "eurlex": "EUR-Lex", "un": "United Nations"}
MODELS = {
    "BM25": "BM25",
    "embeddinggemma": "EmbeddingGemma",
    "bge-m3": "BGE-M3",
    "qwen3-0.6B": "Qwen3 Embedding 0.6B",
    "nomic-v2-moe": "Nomic Embed v2 MoE",
    "granite-278m": "Granite 278M",
    "gte-multilingual-base": "GTE Multilingual Base",
    "arctic-embed-l-v2": "Arctic Embed L v2.0",
    "e5-large-instruct": "E5 Large Instruct",
}


def table_data():
    d = pd.read_csv(HERE.parent / "question_20_local_results/retrieval_settings.csv")
    d = d.loc[d.regime.eq("cross_language")].copy()
    d["method"] = d.baseline.str.extract(r"^(translate|hyde)-")[0].fillna("original")
    d["backend"] = d.baseline.str.split("-").str[-1]
    d["model"] = d.model.fillna("BM25")
    d = d.loc[d.method.ne("translate") | d.translation_language.eq(d.target_languages)]
    dims = ["corpus", "model", "backend", "method", "report_status"]
    main = d.groupby(dims)["Recall@10"].mean().mul(100).rename("recall10_percent").reset_index()
    parent = ART / "narval-20261120-transformed-retrieval/artifacts"
    component_paths = set()
    for p in (parent / "reports").glob("*/*/report.json"):
        m = json.loads(p.read_bytes())["run"]
        if m["baseline"].endswith("hybrid"):
            component_paths.add(
                parent / "runs" / m["corpus"] / Path(m["component_runs"]["bm25"]).name
            )
    assert len(component_paths) == 20
    lexical = []
    with tempfile.TemporaryDirectory() as tmp:
        for run in sorted(component_paths):
            f = CACHE / (run.name + ".csv")
            if not f.exists():
                f = Path(tmp) / (run.name + ".csv")
                evaluate(parent, run, f)
            lexical.append(pd.read_csv(f))
    lexical_scores = pd.concat(lexical).query("regime=='cross_language'")
    lexical_scores = lexical_scores[
        lexical_scores.method.ne("translate")
        | lexical_scores.language.eq(lexical_scores.target_languages)
    ].rename(columns={"retriever": "backend"})
    bm25 = (
        lexical_scores.groupby(dims)
        .recall10.mean()
        .mul(100)
        .rename("recall10_percent")
        .reset_index()
    )
    out = pd.concat([main, bm25], ignore_index=True)
    control = out[out.method == "original"][
        ["corpus", "model", "backend", "recall10_percent"]
    ].rename(columns={"recall10_percent": "original_percent"})
    out = out.merge(control, on=["corpus", "model", "backend"], how="left", validate="many_to_one")
    out["delta_pp"] = out.recall10_percent - out.original_percent
    assert len(out) == 150 and not out.duplicated(["corpus", "model", "backend", "method"]).any()
    return out


def with_reranking(scores):
    data = pd.read_csv(RERANKED).assign(
        model=lambda rows: rows.model.fillna("BM25"),
        backend=lambda rows: rows.baseline.str.removeprefix("rerank-"),
    )
    data = data.loc[data.regime.eq("cross_language")].copy()
    keys = [*DIM, "setting_id"]
    original = pd.read_csv(HERE / "by_setting.csv").query(
        "method == 'original' and regime == 'cross_language'"
    ).rename(columns={"retriever": "backend"})
    expected = {
        (corpus, model, backend)
        for corpus in CORPORA
        for model in MODELS
        for backend in (("bm25",) if model == "BM25" else ("dense", "hybrid"))
    }
    directions = data.groupby(DIM).setting_id.nunique()
    per_corpus = original.groupby("corpus").setting_id.nunique()
    if set(directions.index) != expected or not directions.eq(
        directions.index.get_level_values("corpus").map(per_corpus)
    ).all():
        raise ValueError("Reranker table is missing cross-language results")
    paired = original[keys + ["run_id", "qrels_hash", "queries", "recall10"]].merge(
        data, on=keys, how="left", validate="one_to_one", suffixes=("_original", "")
    )
    for left, right in (
        ("run_id_original", "parent_run_id"), ("qrels_hash_original", "qrels_hash"),
        ("queries", "query_count"),
    ):
        if not paired[left].eq(paired[right]).all():
            raise ValueError(f"Rerank parent mismatch for {left}")
    pd.testing.assert_series_equal(
        paired.recall10_original, paired.control10, check_names=False, atol=1e-12, rtol=0,
    )
    for cutoff in (10, 50):
        for kind in ("recall", "control"):
            data[f"{kind}{cutoff}_percent"] = data[f"{kind}{cutoff}"].mul(100)
    return combine(data, scores)


def equal_pair_scores():
    inventory = pd.read_csv(PAIR_INVENTORY).query(
        "regime == 'cross_language' and baseline == 'bm25'"
    ).rename(columns={"question_language": "query_language", "document_language": "target_languages"})
    eligible = inventory.loc[inventory.eligible_questions.gt(0)]
    coverage = pd.concat(
        [eligible.groupby("corpus").size().rename("eligible"),
         inventory.groupby("corpus").size().rename("total")],
        axis=1,
    )
    data = pd.read_csv(HERE / "by_setting.csv").rename(columns={"retriever": "backend"})
    data = data.loc[
        data.regime.eq("cross_language")
        & (~data.method.eq("translate") | data.language.eq(data.target_languages))
    ]
    pair_keys = ["corpus", "setting_id", "query_language", "target_languages"]
    rows = data.merge(
        eligible[pair_keys + ["eligible_questions"]],
        on=pair_keys, how="left", validate="many_to_one",
    )
    identity = [*DIM, "method"]
    if (
        rows.duplicated([*identity, "setting_id"]).any()
        or not rows.queries.eq(rows.eligible_questions).all()
        or not rows.recall10.between(0, 1).all()
    ):
        raise ValueError("Invalid cross-language direction scores or query counts")
    groups = rows.groupby([*identity, "report_status"])
    counts = groups.size()
    if not counts.eq(counts.index.get_level_values("corpus").map(coverage.eligible)).all():
        raise ValueError("Recall cells must cover all eligible directions for their corpus")
    return groups.recall10.mean().mul(100).rename("recall10_percent").reset_index(), coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--saved", action="store_true", help="Read the saved original scores.")
    mode.add_argument(
        "--equal-pairs", action="store_true",
        help="Rebuild from direction-level scores and label each corpus's denominator.",
    )
    args = parser.parse_args()
    if args.equal_pairs:
        scores, coverage = equal_pair_scores()
        combined, timings = with_reranking(scores)
        combined.assign(eligible_directions=combined.corpus.map(coverage.eligible)).drop(
            columns=["previously_reported_percent"]
        ).to_csv(HERE / "recall_cost_latency_table_equal_pairs.csv", index=False)
        render(
            combined, stem="recall_cost_latency_table_equal_pairs",
            rerank_timings=timings, pair_coverage=coverage,
            route_note="Average Recall@10 across eligible question → document language directions. "
                       "Directions with zero eligible questions are excluded.",
        )
        return
    if args.saved:
        scores = pd.read_csv(HERE / "table_values.csv")
    else:
        scores = table_data()
        scores.to_csv(HERE / "table_values.csv", index=False)
    combined, timings = with_reranking(scores)
    render(combined, rerank_timings=timings)


def render(scores, *, title="Cross-language", stem="recall_cost_latency_table", route_note=None,
           monolingual=False, rerank_timings=None, pair_coverage=None):
    data = scores.set_index(["corpus", "model", "backend", "method"])
    costs = pd.read_csv(HERE / "generation_by_corpus.csv").set_index(["corpus", "method"])
    with_reranker = rerank_timings is not None
    fig, ax = plt.subplots(figsize=(16, 18.8) if with_reranker else (12.7, 14.9))
    fig.subplots_adjust(left=0.025, right=0.978, bottom=0.018, top=0.992)
    ax.set(xlim=(0, 100), ylim=(111, 0))
    ax.axis("off")
    ink = "#172c39"
    muted = "#455d69"
    teal = "#006657"
    rust = "#9c392a"
    blue = "#214b66"

    def txt(x, y, s, sz=10, **kw):
        ax.text(x, y, s, fontsize=sz, va="center", color=kw.pop("color", ink), **kw)

    def rect(x, y, w, h, color):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="none", zorder=-1))

    def line(x1, x2, y, color="#c5cfd3", lw=0.65):
        ax.plot([x1, x2], [y, y], color=color, lw=lw)

    txt(0.8, 2, f"{title} chunk Recall@10", 23, weight="bold")
    txt(
        0.8,
        4.7,
        "Recall in %. Parentheses show the change from the corresponding original ranking in percentage points.",
        11,
        color=muted,
    )
    txt(
        0.8,
        6.7,
        route_note or "Translation uses the searched language. HyDE uses the original question language. Language directions have equal weight.",
        10.2,
        color=muted,
    )
    methods = ["original", "translate", "hyde"]
    centers = [25.7, 38.6, 52.8, 65.7, 78.6, 92.8]
    if with_reranker:
        methods.append("rerank")
        centers = [24.8, 34.6, 44.5, 54.4, 64.7, 74.6, 84.5, 94.4]
    rect(0, 8.4, 100, 5.65, "#e9eff2")
    txt(0.9, 12.6, "Retriever / model", 10.2, weight="bold")
    txt(39.2, 9.9, "Single retriever", 12, ha="center", weight="bold", color=blue)
    txt(79.2, 9.9, "Hybrid  ·  BM25 + dense", 12, ha="center", weight="bold", color=blue)
    headers = {"original": "Original", "translate": "Translate", "hyde": "HyDE", "rerank": "Rerank"}
    for x, method in zip(centers, methods * 2, strict=True):
        h = headers[method]
        txt(x, 12.5, h, 10, ha="center", color=muted, weight="bold")
    line(21.2, 59, 11.1)
    line(60.7, 99.3, 11.1)
    y = 14.5
    for corpus, title in CORPORA.items():
        rect(0, y, 100, 2.25, "#dce8ed")
        txt(0.9, y + 1.12, title, 12, weight="bold", color=blue)
        if pair_coverage is not None:
            coverage = pair_coverage.loc[corpus]
            txt(
                99.1, y + 1.12, f"{coverage.eligible} of {coverage.total} directions · "
                f"1/{coverage.eligible} weight each",
                10.2, ha="right", color=blue, weight="bold",
            )
        y += 2.3
        for i, (model, label) in enumerate(MODELS.items()):
            if i % 2 == 1:
                rect(0, y, 100, 2.05, "#f5f7f7")
            cy = y + 1.03
            txt(0.9, cy, label, 10.1, weight="bold" if model == "BM25" else "normal")
            for j, x in enumerate(centers):
                method = methods[j % len(methods)]
                backend = ("bm25" if model == "BM25" else "dense") if j < len(methods) else "hybrid"
                key = (corpus, model, backend, method)
                if key not in data.index:
                    txt(x, cy, "—", 10, ha="center", color="#86959c")
                    continue
                row = data.loc[key]
                val = f"{row.recall10_percent:.1f}" + (
                    "†" if row.report_status == "incomplete" else ""
                )
                if method == "original" or pd.isna(row.delta_pp):
                    txt(x, cy, val, 10.7, ha="center")
                else:
                    txt(x - 0.35, cy, val, 10.7, ha="right")
                    delta = round(row.delta_pp, 1)
                    txt(
                        x + 0.12,
                        cy,
                        f"({delta:+.1f})" if delta else "(0.0)",
                        8.7,
                        color=teal if delta > 0 else rust if delta < 0 else muted,
                    )
            y += 2.05
        line(0, 100, y)
        y += 0.7
    ax.plot([60.1, 60.1], [8.4, y - 0.7], color="#b8c7ce", lw=0.8)
    y += 1.0
    txt(0.8, y, "Cost and latency added by query generation", 16, weight="bold")
    y += 2.7
    rect(0, y, 100, 4.5, "#e9eff2")
    txt(0.9, y + 3.0, "Corpus", 10.2, weight="bold")
    txt(39, y + 1.1, "Translate then retrieve", 11.4, ha="center", weight="bold", color=blue)
    txt(79, y + 1.1, "HyDE", 11.4, ha="center", weight="bold", color=blue)
    for x, label in [
        (29.5, "USD / API call"),
        (48.6, "Added s / paid query"),
        (69.5, "USD / API call"),
        (88.6, "Added s / paid query"),
    ]:
        txt(x, y + 3.1, label, 9.8, ha="center", color=muted)
    y += 4.6
    for i, (c, name) in enumerate(CORPORA.items()):
        if i % 2:
            rect(0, y, 100, 2.2, "#f5f7f7")
        txt(0.9, y + 1.1, name, 10.1)
        for method, x in [("translate", 29.5), ("hyde", 69.5)]:
            row = costs.loc[c, method]
            call = row.known_attempt_usd / (row.attempts - row.missing_attempt_costs)
            txt(x, y + 1.1, ("No call" if monolingual and method == "translate" else f"${call:.6f}"), 10.6, ha="center")
            txt(x + 19.1, y + 1.1, ("0 s / query" if monolingual and method == "translate" else f"{row.mean_known_paid_generation_s:.2f} s"), 10.6, ha="center")
        y += 2.2
    line(0, 100, y)
    if with_reranker:
        y += 2.0
        txt(0.8, y, "Latency added by Qwen3-Reranker-0.6B", 16, weight="bold")
        y += 1.65
        txt(0.8, y, "Seconds per query on Narval A100 · $0 in external API charges · GPU cost unknown", 10.2, color=muted)
        y += 1.3
        rect(0, y, 100, 3.9, "#e9eff2")
        txt(0.9, y + 2.7, "Retriever / model", 10.2, weight="bold")
        timing_centers = [27.2, 39.3, 52.8, 64.9, 78.4, 90.5]
        for index, name in enumerate(("Chemistry", "EUR-Lex", "United Nations")):
            single, hybrid = timing_centers[index * 2 : index * 2 + 2]
            txt((single + hybrid) / 2, y + 1.0, name, 11.4, ha="center", weight="bold", color=blue)
            txt(single, y + 2.7, "Single", 9.8, ha="center", color=muted)
            txt(hybrid, y + 2.7, "Hybrid", 9.8, ha="center", color=muted)
        y += 4.1
        for i, (model, label) in enumerate(MODELS.items()):
            if i % 2:
                rect(0, y, 100, 1.8, "#f5f7f7")
            txt(0.9, y + 0.9, label, 10.1)
            single = "bm25" if model == "BM25" else "dense"
            keys = [(corpus, model, backend) for corpus in CORPORA for backend in (single, "hybrid")]
            for x, seconds in zip(timing_centers, rerank_timings.added_seconds.reindex(keys), strict=True):
                txt(x, y + 0.9, "—" if pd.isna(seconds) else f"{seconds:.3f}", 10.6, ha="center")
            y += 1.8
        line(0, 100, y)
    availability_note = "— No corresponding measurement. Parentheses require an available original score."
    if scores.report_status.eq("incomplete").any():
        availability_note = "† Final report verification failed. " + availability_note
    for i, s in enumerate(
        [
            availability_note,
            "Cost is mean reported USD per API attempt. Added time is mean LLM time per query requiring a call, including recorded retries.",
            "Same-language translation costs $0 and adds 0 s. Means exclude unreported prices or durations (8 translation attempts, 6 HyDE attempts).",
            "Generation is shared across models. Retrieval, indexing and queue time are excluded from the added LLM latency.",
        ]
    ):
        txt(0.9, y + 1.5 + 1.55 * i, s, 8.9, color=muted)
    if with_reranker:
        txt(0.9, y + 7.7, "Reranking reorders up to 100 candidates from the original question. Inference time is batch-amortized and averaged equally across directions.", 8.9, color=muted)
        txt(0.9, y + 9.25, "Reranking time includes tokenization and excludes model loading. End-to-end latency was not measured.", 8.9, color=muted)
    if pair_coverage is not None:
        txt(0.9, y + 10.8, "Reverse directions count separately. Translation uses the searched language. HyDE uses the original question language.", 8.9, color=muted)
    ax.set_ylim(y + (10.9 if with_reranker else 7.3) + (1.55 if pair_coverage is not None else 0), 0)
    for suffix in ("png", "pdf"):
        fig.savefig(HERE / (stem + "." + suffix), dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
