"""Score matched 2 × 2 language comparisons using saved translations and BGE-M3 vectors."""

import itertools
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from vectors import ART, CORPORA, HERE, MODEL, SHARED, TRANSFORMED, documents, embedding, load

CELLS = ("aa", "ab", "ba", "bb")
METRICS = ("recall10", "recall50", "positive_cosine", "full_pool_recall10")
CONTRASTS = {
    "ab_minus_bb": [0, 1, 0, -1],
    "ba_minus_aa": [-1, 0, 1, 0],
    "query_b_minus_a": [-0.5, -0.5, 0.5, 0.5],
    "target_b_minus_a": [-0.5, 0.5, -0.5, 0.5],
    "same_language_advantage": [0.5, -0.5, -0.5, 0.5],
}
TITLES = {"chemistry": "Google Patents Chemistry", "eurlex": "EUR-Lex", "un": "United Nations"}


def query_inputs(corpus, relevance, queries, model):
    """Resolve the actual query embedding and full-pool ranking for each wording."""
    catalog = pd.read_csv(HERE.parent / "question_20_local_results/retrieval_settings.csv")
    selection = catalog.loc[
        catalog.corpus.eq(corpus)
        & catalog.model.eq(MODEL)
        & catalog.report_status.eq("published")
        & catalog.baseline.isin(["dense", "translate-dense"])
    ].drop_duplicates("run_id")
    vectors, full, provenance = {}, {}, {}
    for run in selection.itertuples():
        directory = HERE.parents[2] / run.report_dir
        manifest = load(directory / "report.json")["run"]
        if manifest["relevance_hash"] != relevance.name or manifest["model"] != model:
            raise ValueError("Published scores refer to a different cohort or encoder")
        if manifest["similarity"] != "cosine_float32":
            raise ValueError("Expected cosine retrieval")
        lane = manifest["translation_language"] or "original"
        if lane == "original":
            fingerprint = load(relevance / "manifest.json")["query_fingerprint"]
            emb = embedding(SHARED, "query", fingerprint)
            accepted = set(queries.index)
        else:
            fingerprint = manifest["translation"]["query_fingerprint"]
            emb = embedding(TRANSFORMED, "query", fingerprint)
            (translation,) = (
                ART / "verified-20261118-query-generation/translations" / corpus / lane
            ).glob("*/queries.parquet")
            tr = pd.read_parquet(translation).set_index("id").loc[queries.index]
            assert load(translation.with_name("manifest.json"))["query_fingerprint"] == fingerprint
            assert (
                tr.source_language.eq(queries.question_language).all()
                and tr.original_text.eq(queries.question).all()
            )
            assert (
                tr.language.eq(lane).all()
                and tr.status.isin(["translated", "identity", "provider_refused"]).all()
            )
            accepted = set(tr.index[tr.status.ne("provider_refused")])
        ids = pd.read_parquet(emb / "rows.parquet", columns=["id"]).id
        matrix = np.load(emb / "vectors.npy", mmap_mode="r")
        assert ids.is_unique and set(ids) == accepted and len(matrix) == len(ids)
        assert load(emb / "manifest.json")["model"] == model
        np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5)
        vectors[lane] = dict(zip(ids, matrix, strict=True))
        scores = pd.read_csv(
            directory / "per_query.csv", usecols=["query_id", "setting_id", "Recall@10"]
        )
        saved_scores = scores.set_index(["query_id", "setting_id"])["Recall@10"]
        assert saved_scores.index.is_unique
        full[lane] = saved_scores.to_dict()
        provenance[lane] = {
            "query_embedding": emb.name,
            "full_pool_run": run.run_id,
            "query_fingerprint": fingerprint,
            "translation_model": None
            if lane == "original"
            else manifest["translation"]["configuration"]["model"],
        }
    return vectors, full, provenance


def gold_editions(relevance, chunks):
    settings = load(relevance / "settings.json")
    targets = {k: v["target_languages"][0] for k, v in settings.items() if v["kind"] != "mixed"}
    matches = pd.read_parquet(relevance / "matches.parquet")
    matches = matches.loc[matches.setting_id.isin(targets)].copy()
    matches["target"] = matches.setting_id.map(targets)
    matches["anchor"] = matches.annotation_json.map(lambda text: json.loads(text)["anchor_id"])
    matches = matches.merge(
        chunks[["id", "source_id", "language"]],
        left_on="chunk_id",
        right_on="id",
        how="left",
        validate="many_to_one",
    )
    assert matches.target.eq(matches.language).all()
    qrels = pd.read_parquet(relevance / "qrels.parquet").query("relevance > 0")
    keys = ["query_id", "setting_id", "chunk_id"]
    assert set(matches[keys].itertuples(index=False, name=None)) == set(
        qrels.loc[qrels.setting_id.isin(targets), keys].itertuples(index=False, name=None)
    )
    return {
        (qid, lang): (frozenset(zip(g.source_id, g.anchor, strict=True)), set(g.chunk_id))
        for (qid, lang), g in matches.groupby(["query_id", "target"])
    }


def score_target(qvectors, docvectors, pool, positive_ids):
    """Exact cosine ranks for every positive, with chunk ID as the secondary sort."""
    pool = pool.sort_values("id")
    position = dict(zip(pool.id, range(len(pool)), strict=True))
    matrix = docvectors[pool.index]
    results = []
    for start in range(0, len(qvectors), 64):
        scores = qvectors[start : start + 64] @ matrix.T
        for i, values in enumerate(scores):
            pos = [position[c] for c in positive_ids[start + i]]
            ranks = np.array(
                [1 + np.sum(values > values[j]) + np.sum(values[:j] == values[j]) for j in pos]
            )
            results.append((np.mean(ranks <= 10), np.mean(ranks <= 50), values[pos].mean()))
    return np.array(results)


def run_corpus(corpus):
    chunks, directory, cache, relevance = documents(corpus)
    path = directory / "vectors.npy"
    if path.exists():
        docvectors = np.load(path, mmap_mode="r")[chunks.position]
    else:
        docvectors = np.load(cache / "vectors.npy", mmap_mode="r")
    model = load(directory / "manifest.json")["model"]
    assert docvectors.shape == (len(chunks), model["dimension"])
    for start in range(0, len(chunks), 4096):
        np.testing.assert_allclose(
            np.linalg.norm(docvectors[start : start + 4096], axis=1), 1, atol=1e-5
        )
    queries = pd.read_parquet(relevance / "queries.parquet").set_index("id")
    assert queries.index.is_unique
    vectors, full, provenance = query_inputs(corpus, relevance, queries, model)
    gold = gold_editions(relevance, chunks)
    rows, coverage = [], []
    origins = queries.question_language.to_dict()
    for a, b in itertools.combinations(sorted(set(origins.values())), 2):
        ids = [
            q for q in sorted(origins) if origins[q] in (a, b) and (q, a) in gold and (q, b) in gold
        ]
        aligned = [q for q in ids if gold[q, a][0] == gold[q, b][0]]
        usable = [q for q in aligned if q in vectors[b if origins[q] == a else a]]
        common = set(chunks.loc[chunks.language.eq(a), "source_id"]) & set(
            chunks.loc[chunks.language.eq(b), "source_id"]
        )
        record = dict(
            corpus=corpus,
            a=a,
            b=b,
            bilingual_evidence=len(ids),
            equivalent_anchors=len(aligned),
            missing_translation=len(aligned) - len(usable),
            n=len(usable),
            original_a=sum(origins[q] == a for q in usable),
            original_b=sum(origins[q] == b for q in usable),
            paired_sources=len(common),
        )
        coverage.append(record)
        if not usable:
            continue
        runs = [
            {
                **{k: record[k] for k in ("corpus", "a", "b")},
                "query_id": q,
                "original_language": origins[q],
            }
            for q in usable
        ]
        query_matrices = {}
        for qlang in (a, b):
            query_matrices[qlang] = np.stack(
                [vectors["original" if origins[q] == qlang else qlang][q] for q in usable]
            )
        cosines = (query_matrices[a] * query_matrices[b]).sum(axis=1)
        for r, val in zip(runs, cosines, strict=True):
            r["query_translation_cosine"] = val
        for target, tcode in ((a, "a"), (b, "b")):
            pool = chunks.loc[chunks.language.eq(target) & chunks.source_id.isin(common)]
            record[f"chunks_{tcode}"] = len(pool)
            positive_ids = [gold[q, target][1] for q in usable]
            for qlang, qcode in ((a, "a"), (b, "b")):
                cell = qcode + tcode
                values = score_target(query_matrices[qlang], docvectors, pool, positive_ids)
                for r, vals in zip(runs, values, strict=True):
                    q = r["query_id"]
                    lane = "original" if origins[q] == qlang else qlang
                    parent = full[lane][q, f"{corpus}__{origins[q]}__{target}"]
                    if vals[0] + 1e-10 < parent:
                        raise ValueError(
                            f"Restricted pool lost a top-ten positive: {q}, {cell}, {vals[0]}, {parent}"
                        )
                    for metric, value in zip(METRICS, (*vals, parent), strict=True):
                        r[f"{cell}_{metric}"] = value
        rows.extend(runs)
    return (
        rows,
        coverage,
        {
            "relevance": relevance.name,
            "model": model,
            "document_embedding": directory.name,
            "selected_document_rows_sha256": cache.name,
            "lanes": provenance,
        },
    )


def summarize(raw):
    rows, strata = [], []
    for (corpus, a, b), pair in raw.groupby(["corpus", "a", "b"]):
        groups = list(pair.groupby("original_language"))
        rng = np.random.default_rng(6143)
        samples = [rng.integers(len(g), size=(1000, len(g))) for _, g in groups]
        for metric in METRICS:
            cols = [f"{c}_{metric}" for c in CELLS]
            scale = 1 if metric == "positive_cosine" else 100
            values = [g[cols].to_numpy() * scale for _, g in groups]
            means = np.mean([v.mean(axis=0) for v in values], axis=0)
            bootstrap = np.mean(
                [v[s].mean(axis=1) for v, s in zip(values, samples, strict=True)], axis=0
            )
            row = dict(
                corpus=corpus,
                a=a,
                b=b,
                metric=metric,
                n=len(pair),
                query_translation_cosine=np.mean(
                    [g.query_translation_cosine.mean() for _, g in groups]
                ),
                **dict(zip(CELLS, means, strict=True)),
            )
            for name, contrast in CONTRASTS.items():
                row[name] = means @ contrast
                row[name + "_lo"], row[name + "_hi"] = np.quantile(
                    bootstrap @ contrast, [0.025, 0.975]
                )
            rows.append(row)
            for (origin, g), v in zip(groups, values, strict=True):
                strata.append(
                    dict(
                        corpus=corpus,
                        a=a,
                        b=b,
                        metric=metric,
                        original_language=origin,
                        n=len(g),
                        **dict(zip(CELLS, v.mean(axis=0), strict=True)),
                    )
                )
    return pd.DataFrame(rows), pd.DataFrame(strata)


def contrasts_table(pdf, corpus, figures, counts):
    recall = figures.loc[figures.metric.eq("recall10")].set_index(["a", "b"])
    cosine = figures.loc[figures.metric.eq("positive_cosine")].set_index(["a", "b"])
    records = []
    for pair, row in recall.iterrows():
        n = counts.loc[pair]
        records.append(
            [
                " / ".join(x.upper() for x in pair),
                f"{int(n.original_a)} / {int(n.original_b)}",
                *[f"{row[col]:.1f}" for col in CELLS],
                *[
                    f"{row[col]:+.1f}"
                    for col in ("query_b_minus_a", "target_b_minus_a", "same_language_advantage")
                ],
                f"{cosine.loc[pair, 'same_language_advantage']:+.3f}",
            ]
        )
    fig = plt.figure(figsize=(14, max(6, 3.2 + 0.35 * len(records))))
    fig.text(
        0.035,
        0.92,
        TITLES[corpus] + "   |   The four language conditions",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.035,
        0.85,
        "Chunk Recall@10 in percent. Query and target effects average over the other language factor.",
        fontsize=11,
    )
    ax = fig.add_axes([0.035, 0.24, 0.93, 0.52])
    ax.axis("off")
    table = ax.table(
        cellText=records,
        colLabels=[
            "A / B",
            "Original\nA / B (n)",
            "A → A",
            "A → B",
            "B → A",
            "B → B",
            "Query\nB − A (pp)",
            "Target\nB − A (pp)",
            "Same-language\ngain (pp)",
            "Same-language\ngain (cosine)",
        ],
        cellLoc="center",
        bbox=[0, 0, 1, 1],
        colWidths=[0.10, 0.11, 0.07, 0.07, 0.07, 0.07, 0.11, 0.11, 0.14, 0.15],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (i, _), cell in table.get_celld().items():
        cell.set_linewidth(0)
        cell.set_facecolor("#dce9ec" if i == 0 else "#f0f5f5" if i % 2 == 0 else "white")
        if i == 0:
            cell.set_text_props(weight="bold", color="#274856")
    fig.text(
        0.035,
        0.15,
        "Same-language gain averages (A → A minus B → A) and (B → B minus A → B). Positive values favor matching languages.",
        fontsize=10,
    )
    fig.text(
        0.035,
        0.095,
        "Cosine uses all judged positive chunks. Each represented original-question language has equal weight. All four cells use the same questions.",
        fontsize=10,
    )
    pdf.savefig(fig)
    plt.close(fig)


def plot(summary, coverage):
    colors = ["#176f75", "#a64d25"]
    with PdfPages(HERE / "directional_gaps.pdf") as pdf:
        for corpus in CORPORA:
            figures = summary.loc[summary.corpus.eq(corpus)]
            counts = coverage.loc[coverage.corpus.eq(corpus)].set_index(["a", "b"]).sort_index()
            fig, axes = plt.subplots(
                1, 2, figsize=(13, max(5.4, 2.7 + 0.33 * len(counts))), sharey=True
            )
            fig.subplots_adjust(left=0.20, right=0.97, bottom=0.17, top=0.81, wspace=0.09)
            labels = [f"{a.upper()} / {b.upper()}     {int(n):,}" for (a, b), n in counts.n.items()]
            y = np.arange(len(labels))
            for ax, k in zip(axes, (10, 50), strict=True):
                d = (
                    figures.query("metric == @metric", local_dict={"metric": f"recall{k}"})
                    .set_index(["a", "b"])
                    .reindex(counts.index)
                )
                for gap, offset, color, label in zip(
                    ("ab_minus_bb", "ba_minus_aa"),
                    (-0.14, 0.14),
                    colors,
                    ("A → B minus B → B", "B → A minus A → A"),
                    strict=True,
                ):
                    ax.hlines(y + offset, d[gap + "_lo"], d[gap + "_hi"], color=color, lw=1.4)
                    ax.scatter(d[gap], y + offset, s=21, color=color, label=label, zorder=3)
                ax.axvline(0, color="#3a444b", lw=1)
                ax.grid(axis="x", alpha=0.2)
                ax.set_title(f"Chunk Recall@{k}", loc="left", weight="bold")
                ax.set_xlabel("Cross-language minus target monolingual (pp)")
                ax.spines[["top", "right", "left"]].set_visible(False)
            left = min(ax.get_xlim()[0] for ax in axes)
            right = max(ax.get_xlim()[1] for ax in axes)
            for ax in axes:
                ax.set_xlim(left, right)
            axes[0].set_yticks(y, labels)
            axes[0].invert_yaxis()
            fig.suptitle(
                TITLES[corpus] + "   |   Matched language directions",
                x=0.035,
                y=0.97,
                ha="left",
                weight="bold",
                fontsize=19,
            )
            fig.text(
                0.035,
                0.885,
                "A / B and matched question count at left. Negative values indicate lower recall across languages.",
                fontsize=11,
            )
            handles, leg = axes[0].get_legend_handles_labels()
            fig.legend(
                handles, leg, loc="lower left", bbox_to_anchor=(0.03, 0.05), ncol=2, frameon=False
            )
            fig.text(
                0.035,
                0.025,
                "BGE-M3 dense · Identical candidate source IDs across languages · 95% paired bootstrap intervals · Empty rows have no matched questions.",
                fontsize=9,
            )
            pdf.savefig(fig)
            plt.close(fig)
            contrasts_table(pdf, corpus, figures, counts)


def main():
    all_rows, counts, provenance = [], [], {}
    for corpus in CORPORA:
        rows, coverage, provenance[corpus] = run_corpus(corpus)
        all_rows.extend(rows)
        counts.extend(coverage)
        print(corpus, len(rows), "matched question–pair observations", flush=True)
    raw, coverage = pd.DataFrame(all_rows), pd.DataFrame(counts)
    summary, strata = summarize(raw)
    raw.to_csv(HERE / "matched_queries.csv.gz", index=False)
    coverage.to_csv(HERE / "coverage.csv", index=False)
    summary.to_csv(HERE / "directional_results.csv", index=False)
    strata.to_csv(HERE / "by_original_language.csv", index=False)
    (HERE / "inputs.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    plot(summary, coverage)


if __name__ == "__main__":
    main()
