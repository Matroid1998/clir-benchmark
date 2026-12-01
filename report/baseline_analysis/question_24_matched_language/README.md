# Matched query and document languages

[Directional gap plots and four-condition tables](directional_gaps.pdf) · [Numerical results](directional_results.csv) · [Coverage by pair](coverage.csv)

The [pooled plot](directional_gaps_pooled.pdf) combines matched question observations across corpora for each of the 20 pairs with both matched documents and usable questions. Each represented original-question language receives equal weight after pooling. The whiskers give the 2.5th and 97.5th percentiles of 1,000 paired bootstrap means, resampling questions within original language. The [pooled results](directional_gaps_pooled.csv) include the number of contributing corpora. Regenerate the figure from the saved per-question scores with `python report/baseline_analysis/question_24_matched_language/pooled_plot.py`.

For each corpus and unordered language pair A/B, we compare the exact same question IDs and corresponding editions of the same documents in all four conditions. A → B means query wording in A searching chunks in B. The two primary gaps are Recall(A → B) − Recall(B → B) and Recall(B → A) − Recall(A → A). A negative gap means that changing the query to a different language reduced recall while the target collection and relevant chunks were fixed.

## Results

The table below averages the same-language advantage equally across measured language pairs in each corpus. Positive values mean that a query in the document language retrieved more of the relevant chunks. The full-pool column uses the same information needs but restores each language’s original search collection.

| Corpus | Measured pairs | Matched-pool Recall@10 advantage (pp) | Matched-pool Recall@50 advantage (pp) | Full-pool Recall@10 advantage (pp) |
| --- | ---: | ---: | ---: | ---: |
| Google Patents Chemistry | 11 of 21 | 4.73 | 1.38 | 15.76 |
| EUR-Lex | 6 of 6 | 4.71 | 1.46 | 10.39 |
| United Nations | 15 of 15 | 7.34 | 5.10 | 8.65 |

The French/Chinese Chemistry comparison uses 302 information needs and the French and Chinese editions of the same 305 patents. For Chinese targets, French queries scored 84.7% Recall@10 and Chinese queries scored 95.7%, a difference of −11.0 pp (95% interval −14.4 to −7.7). For French targets, Chinese queries scored 80.4% and French queries scored 97.1%, a difference of −16.7 pp (−20.5 to −13.3). Query–positive-chunk cosine fell by 0.139 in both directions. In contrast, the English/French Chemistry gaps were −3.4 pp for French targets and −0.03 pp for English targets.

The mean same-language advantage at Recall@10 was positive for all 32 measured pairs. This is a statement about point estimates averaged over the two directions. Four Chemistry pairs had usable original questions in only one of the two languages. The four search conditions are observable there, but switching wording also switches between original and machine-translated text.

## What is matched

- Each information need was originally written in A or B. Its other wording comes from the saved Qwen query translation. We require a usable translation and identical nonempty sets of verified evidence anchor IDs and canonical source IDs in both editions. Chunk boundaries can differ between editions. Translation fidelity has no independent human judgment in this analysis.
- For the controlled search pool, start with all canonical sources supplying a judged relevant chunk anywhere in the corpus benchmark. Retain sources with indexed editions in both A and B and search **all chunks** of those editions, including unjudged chunks. All queries for a pair search the same candidate sources. This benchmark-associated pool can be smaller and easier than production-scale retrieval. The full-pool Recall@10 sensitivity result uses the original published language-specific rankings on exactly the same question IDs and wordings.
- The retriever is the saved BGE-M3 dense encoder. The original wording uses its original query embedding. The translated wording uses its translation-specific embedding. Each target uses its document embeddings. We compute exact cosine ranks within that pool and break ties by chunk ID. For each question and target, the denominator for chunk recall is the number of distinct judged relevant chunks in that edition.
- A question contributes its four scores together. Within a pair we first average within each original-question language, then weight each represented original language equally. This balances the direction of translation when both origins are available. Counts in the tables show any one-origin pairs. A pair with no matched questions has no estimate. Different language pairs can cover different questions and sources.
- Intervals are percentile intervals from 1,000 paired bootstrap samples of question IDs within each original-language group. They describe sampling variability for this pair and model, conditional on the observed translations and candidate collection. Questions sharing a source can be correlated.

## Reading the contrasts

For a metric R, write AA, AB, BA, BB for the four mean scores. The query-language contrast for B relative to A is [(BA − AA) + (BB − AB)] / 2. The target-language contrast for B relative to A is [(AB − AA) + (BB − BA)] / 2. The advantage of matching languages is [(AA − BA) + (BB − AB)] / 2, half the interaction contrast. These are conditional comparisons. Translation quality, edition content and length, chunking, and how BGE-M3 represents each language can all contribute.

The main CSV includes all four cells, directional gaps, the three contrasts, and their uncertainty intervals for chunk Recall@10, chunk Recall@50, mean positive-chunk cosine, and full-pool chunk Recall@10. Recall scores are percentages, recall differences are percentage points, and cosine differences are in raw cosine units. Positive-chunk cosine averages the query’s cosine to every judged positive in the target edition, including positives outside the top ranks. Query–translation cosine measures similarity between the two query wordings. A high positive-chunk cosine alone does not determine rank among competing chunks.

[Origin-specific means](by_original_language.csv) show the effects of using original and translated wordings. [Per-question scores](matched_queries.csv.gz) are fractions for recall and raw values for cosine. [Input identities](inputs.json) record the model revision, relevance artifact, document and query embeddings, original or translated full-pool runs, and selection hash. [Coverage](coverage.csv) includes eligible originals with evidence on both sides, anchor-matched questions, absent usable translations, scored counts per original language, and candidate source and chunk counts.

## Reproduction

From the repository root, run the following with the existing benchmark and plotting dependencies.

```sh
OPENBLAS_NUM_THREADS=3 python report/baseline_analysis/question_24_matched_language/analyze.py
```

The analysis reads existing vectors, judgments, translation artifacts and reports. With a complete archive it reads the original document vector arrays directly. This checkout also supports an exact row subset for each document embedding. Running `vectors.py` writes the ordered `positions.json` under `artifacts/analysis-matched-language/<embedding ID>/<selection hash>/`. The adjacent `vectors.npy` contains those rows of the archived document embedding in precisely that order and its original float32 dtype. The shared cache is independent of the plot outputs.
