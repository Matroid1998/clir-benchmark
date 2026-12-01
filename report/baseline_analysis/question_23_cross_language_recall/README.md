# Recall by language pair

Each PDF shows the November 20 original-query rankings and the November 24 Narval rankings after Qwen3-Reranker-0.6B reorders up to 100 candidates. Rows are question languages and columns are document languages. Each cell averages recall over eligible queries for that direction. Dense and hybrid then average BGE-M3, E5 Large Instruct, GTE Multilingual Base, and Qwen3-0.6B with equal weight before and after reranking. The CSVs report percentage-point changes against the corresponding original rankings.

The pairwise reranker export contains all 51 saved comparison identities, including the parent run, relevance fingerprint, query cohort checksum, reranker revision, and stage timing. The plot uses the 27 comparisons for its existing BM25, dense, and hybrid panels. It checks the parent identities, chunk corpus, query cohorts, and recall of the matched controls before plotting.

From the repository root, regenerate both sets of plots using the saved artifacts and the local analysis dependencies.

```bash
python report/baseline_analysis/question_23_cross_language_recall/plot.py --cutoff 10
python report/baseline_analysis/question_23_cross_language_recall/plot.py --cutoff 50
```

The cross-language recall, cost, and latency table uses all 51 comparisons. Regenerate its PNG and PDF from the saved inputs with `python report/baseline_analysis/question_21_retrieval_tradeoffs/table_figure.py --saved`.

Run the same script with `--equal-pairs` to rebuild the recall scores from direction-level results and render a separate table with the number and equal weight of eligible question-to-document language directions. Reverse directions count separately. Directions with zero eligible questions do not contribute.

The equal-weight table’s CSV includes chunk Recall@10 and its percentage-point change from the original retriever.

The checked-in `reranker_recall_by_setting.csv` can be reproduced from the Narval campaign. From this directory, pipe the exporter into Python on Narval.

```bash
ssh narval 'python3 - "$SCRATCH/clir-benchmark/runs/narval-20261124-verified-rerank"' \
  < export_rerank.py > reranker_recall_by_setting.csv
```
