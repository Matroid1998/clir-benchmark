"""Plot cross-language recall gaps after pooling matched questions across corpora."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze import HERE, summarize
from matplotlib.ticker import MultipleLocator

STEM = "directional_gaps_pooled"
LANGUAGES = {
    "ar": "Arabic",
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "ja": "Japanese",
    "ru": "Russian",
    "zh": "Chinese",
}


def aggregate():
    raw = pd.read_csv(HERE / "matched_queries.csv.gz")
    coverage = pd.read_csv(HERE / "coverage.csv")
    keys = ["corpus", "a", "b"]
    eligible = coverage.loc[coverage.n.gt(0) & coverage.paired_sources.gt(0)]
    assert not raw.duplicated(keys + ["query_id"]).any()
    counts = raw.groupby(keys).size().sort_index()
    pd.testing.assert_series_equal(
        counts, eligible.set_index(keys).n.sort_index(), check_names=False
    )
    summary, _ = summarize(raw.assign(corpus="combined"))
    metrics = summary.loc[summary.metric.isin(["recall10", "recall50"])].copy()
    columns = [
        "a",
        "b",
        "metric",
        "n",
        "aa",
        "ab",
        "ba",
        "bb",
        "ab_minus_bb",
        "ab_minus_bb_lo",
        "ab_minus_bb_hi",
        "ba_minus_aa",
        "ba_minus_aa_lo",
        "ba_minus_aa_hi",
    ]
    representation = eligible.groupby(["a", "b"]).agg(
        contributing_corpora=("corpus", "nunique"),
        original_a=("original_a", "sum"),
        original_b=("original_b", "sum"),
    )
    return metrics[columns].join(representation, on=["a", "b"], validate="many_to_one")


def render(metrics):
    pairs = metrics.query("metric == 'recall10'").set_index(["a", "b"]).sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 9.5), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.30, right=0.97, top=0.82, bottom=0.16, wspace=0.12)
    fig.text(
        0.035,
        0.948,
        "How much recall changes across languages",
        fontsize=22,
        weight="bold",
        color="#173746",
    )
    fig.text(
        0.035,
        0.908,
        "BGE-M3 dense retrieval  ·  Matched questions pooled across corpora",
        fontsize=12,
        color="#45606b",
    )
    fig.text(
        0.035,
        0.865,
        "Each direction is compared with a query in the document language. Negative values indicate lower cross-language recall.",
        fontsize=11,
    )
    y = np.arange(len(pairs))
    labels = [
        f"{LANGUAGES[a]} / {LANGUAGES[b]}     {int(row.n):,}  ·  {int(row.contributing_corpora)}"
        for (a, b), row in pairs.iterrows()
    ]
    for ax, k in zip(axes, (10, 50), strict=True):
        d = metrics.loc[metrics.metric.eq(f"recall{k}")].set_index(["a", "b"]).loc[pairs.index]
        for gap, offset, color, label in (
            ("ab_minus_bb", -0.16, "#176f75", "First → second language"),
            ("ba_minus_aa", 0.16, "#a64d25", "Second → first language"),
        ):
            ax.hlines(y + offset, d[gap + "_lo"], d[gap + "_hi"], color=color, lw=1.6)
            ax.scatter(d[gap], y + offset, color=color, s=23, label=label, zorder=3)
        ax.axvline(0, color="#4b575e", lw=1.1)
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.grid(axis="x", alpha=0.18)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.set_title(f"Chunk Recall@{k}", loc="left", fontsize=13, weight="bold")
        ax.set_xlabel("Change from target-language baseline (pp)")
    axes[0].set_yticks(y, labels)
    axes[0].set_ylim(len(y) - 0.45, -0.55)
    fig.text(
        0.287,
        0.831,
        "Language pair     Questions  ·  Corpora",
        ha="right",
        fontsize=10,
        weight="bold",
    )
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, legend, loc="lower left", bbox_to_anchor=(0.04, 0.071), ncol=2, frameon=False
    )
    fig.text(
        0.046,
        0.048,
        "Dot = mean paired gap. Line = 95% paired bootstrap confidence interval. Zero = equal recall.",
        fontsize=11,
    )
    fig.text(
        0.046,
        0.022,
        "Within each pair, each represented original-question language has equal weight. Corpora contribute their available matched questions.",
        fontsize=10,
        color="#45606b",
    )
    for extension in ("png", "pdf"):
        fig.savefig(HERE / f"{STEM}.{extension}", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    results = aggregate()
    results.to_csv(HERE / f"{STEM}.csv", index=False)
    render(results)
