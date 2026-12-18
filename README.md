# CLIR benchmark

A Python package for reproducible, span-grounded dense, BM25, hybrid, translate-then-retrieve, HyDE, ADORE, and Qwen3-reranked baselines
over EUR-Lex, UN documents, and chemistry patent abstracts. It prepares one fixed
chunk corpus and relevance judgments shared by every baseline.

Preparation, generation, embedding, retrieval, reranking, and scoring are separate CLI commands. Nothing
runs a benchmark automatically. ADORE's explicit `run-adore` command coordinates
generation, query embedding, and retrieval stages within its feedback loop.
Tests use synthetic corpora and lightweight
encoders; the tokenizer integration test downloads only BGE-M3 tokenizer files.

## Install and inspect

Requires Python 3.11+. Dependencies are pinned in `uv.lock`.

```bash
uv sync --extra test
uv run clir-benchmark --help
uv run clir-benchmark validate
uv run clir-benchmark list-models
```

The default configuration is [`configs/benchmark.yaml`](configs/benchmark.yaml).
Paths inside YAML resolve relative to the YAML file. The global `--config` flag
precedes the subcommand:

```bash
uv run clir-benchmark --config configs/benchmark.yaml validate --inputs
```

`validate` checks configuration/model definitions without downloading models.
`--inputs` additionally reads QA exports, validates multilingual annotation shapes
and overlays, and verifies candidate selection. Source associations and literal
span matching are checked during relevance preparation.

`HF_TOKEN` is read from the environment or configured `.env` file. The explicit
`translate` command also reads the single variable named by
`translation.api_key_env` (default `TRANSLATION_API_KEY`); `generate-hyde` reads
`hyde.api_key_env` (default `HYDE_API_KEY`); `run-adore` reads
`adore.api_key_env` (default `ADORE_API_KEY`). Unrelated API keys are
not loaded into the process environment. `.env`, data, vectors,
and reports are ignored by Git. The token must have access to BASF and any gated
model being used.

## Prepare sources and chunks

### Small laptop smoke test

[`configs/laptop-smoke.yaml`](configs/laptop-smoke.yaml) selects all 20 baselines
with the pinned `minilm-l6` encoder
([all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
22,713,216 parameters, 384 dimensions). It uses CPU inference, small batches,
English/French retrieval settings, GPT-6 Luna for translation/HyDE/ADORE, and the
Qwen3 reranker with three candidates and a 512-token pair budget. ADORE retains
the original query language and allows at most three expansion rounds, with one
passage and two feedback documents per round. The ordinary benchmark defaults
remain unchanged. MiniLM is English-trained; this intentionally small experiment
checks execution and artifacts, not representative multilingual effectiveness.

On a Linux CPU laptop, install the model dependencies without CUDA wheels:

```bash
uv sync --extra test
uv pip install --python .venv/bin/python --torch-backend cpu -e '.[models,test]'

# No generation or embedding inference: select two eligible questions and
# at most 12 source units, preserving required documents and adding distractors.
.venv/bin/clir-benchmark --config configs/laptop-smoke.yaml prepare-subset \
  --corpus eurlex --max-questions 2 --max-sources 12 --seed 0 \
  --destination artifacts/laptop-smoke/subset

# Explicit live execution, including paid calls using OPENAI_API_KEY from .env.
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/clir-benchmark \
  --config artifacts/laptop-smoke/subset/config.yaml smoke --corpus eurlex
```

Subset preparation supports EUR-Lex and UN. It freezes exact upstream QA/corpus
rows, complete candidate groups, source associations, selection/rejection reasons,
revision pins, and file hashes. It retains questions eligible in every selected
setting. Initial preparation may download the original corpus shards to find
those sources; only the bounded subset is embedded or searched. The smoke runner
requires local inputs and checks question/source/chunk limits before inference.
The generated configuration writes results under the subset's `artifacts/`.

All 20 baseline selections yield 28 runs because translation and HyDE are tested
separately in English and French. Use repeated `--baseline` flags to select fewer,
for example `smoke --corpus eurlex --baseline dense --baseline bm25`. Only selected
modes and required rerank parents execute. Shared generation, embeddings, and
indexes are reused; comparisons execute when their matching controls are present.
A failed stage blocks its dependents while independent controls continue.
The printed `smoke_invocations/<id>/status.json` records every outcome, dependency,
resolved configuration, current invocation timing, errors, and result locations.
The command exits nonzero unless all requested work succeeds. Rerun the same
command to reuse completed work; use `--retry-failed` explicitly to retry failed
generation requests while retaining their previous attempts and costs.

GPT-6 Luna's configured Standard rates are $0.10 input, $0.01 cached input, and
$0.50 output per million tokens, verified against the
[official OpenAI model documentation](https://developers.openai.com/api/docs/models/gpt-6-luna).
Recorded provider responses retain the actual returned model ID and token usage.
These are API cost estimates; local compute prices remain unknown.

### Fir cluster runs

`clir_benchmark.cluster` plans and executes the original `dense`, `bm25`, and
`hybrid` baselines under Slurm. `write_plan()` accepts a resolved configuration,
remote source/configuration/environment paths, CPU/GPU accounts, and resource
requests. With eight encoders and three corpora, `split_embedding=True` creates
54 independent jobs: three shared preparation/index jobs, three BM25 jobs,
24 GPU embedding jobs, and 24 CPU dense/hybrid retrieval and evaluation jobs.
Exact dense search uses NumPy on CPU, so splitting releases GPUs before scoring.
CPU scoring uses the same encoder configuration as its embedding dependency,
preserving vector cache identity without loading an encoder.

Every job defaults to **one CPU**, including GPU embedding and dense scoring.
Preparation and BM25 use serial loops; embedding sends sequential batches to
the GPU. Dense scoring can use threaded matrix multiplication, but that alone
does not justify extra CPUs for its complete retrieval/evaluation job. Increase
a stage's request only when profiling shows a useful improvement across that
stage. `write_plan()` accepts independent `JobResources` through
`prepare_resources`, `bm25_resources`, `model_resources`, and `score_resources`;
for example, `score_resources=JobResources(cpus=2)` affects dense/hybrid scoring
without increasing BM25's allocation. These scheduler settings do not change
the selected modes, query cohort, model settings, or embedding cache identities.
The generated scripts set OpenMP, MKL, and OpenBLAS thread limits from the actual
`SLURM_CPUS_PER_TASK` allocation and disable tokenizer parallelism. Job journals
retain those thread settings together with Slurm allocation metadata. Existing
submitted plans remain the original request record; record any later scheduler
changes separately instead of regenerating the submitted plan.

GPU requests can vary by encoder: pass
`model_resources_by_alias={"LaBSE": JobResources(gpus="nvidia_h100_80gb_hbm3_1g.10gb:1")}`
to `write_plan()` to request that MIG profile for LaBSE jobs. Each mapping entry
replaces the complete `model_resources` request for that configured alias;
other aliases retain the shared request, which defaults to `h100:1`.
Unknown aliases are rejected, and resource overrides never enable disabled
baselines or add encoders. Choose a MIG profile after measuring model memory
and throughput with the intended batch size and inputs; changing the GPU
allocation does not change batch size, precision, or cache identities.

Use `candidate_mode: all` for every generated question candidate; all selected
questions are embedded. Retrieval metrics still require eligible query/setting
pairs. Keep `eligibility.parquet`, settings, and generator breakdowns to audit
questions without usable exact evidence. Preparation stops on blocked annotation
settings unless explicitly invoked with `--allow-blocked-settings`.

Stage pinned data, model weights, and Nomic's pinned external implementation in
the shared Hugging Face cache before execution. Preparation needs HF metadata
access; embedding and scoring jobs run with the staged cache offline. Prefer HF
source specifications over `local_dir` for full snapshots, avoiding repeated
large local-file hashing. The environment script should load the same Python,
Arrow, and CUDA modules in every job and set `SQLITE_TMPDIR=$SLURM_TMPDIR`.
Only the HF credential is needed; generation and reranking remain disabled.

After copying the plan, scripts, source tree, and configurations to Fir, submit
the whole dependency graph from Fir:

```bash
python -m clir_benchmark.cluster submit --plan /remote/run/plan.json --workers 16
python -m clir_benchmark.cluster status --submission /remote/run/submission.json
```

`--workers` controls concurrent submission calls, not running jobs. There is no
additional array/concurrency cap; Slurm controls execution according to available
resources and account policy. Submission records every job ID and dependency,
and rerunning a completed submission reuses those IDs. Incomplete submissions
require inspecting the scheduler before retrying, preventing duplicate jobs.
After fixing a failed job, explicitly select it and any cancelled dependents with
`python -m clir_benchmark.cluster retry --submission /remote/run/submission.json
--label <job-label> --label <dependent-label> --cpus 1 --reason "repair description"`.
Optional `--time 03:00:00` overrides the new jobs' walltime. `--cpus 1` explicitly
overrides CPUs per task, including when the original script requested more.
Optional `--gpus nvidia_h100_80gb_hbm3_1g.10gb:1` overrides the GPU request only
for selected jobs that originally requested GPUs; CPU dependents retain their
CPU-only allocation. Selecting only CPU jobs with `--gpus` is rejected.
`--memory 16G` overrides host RAM for all selected retries. For example, after
profiling confirms a model fits the chosen MIG profile and host memory:

```bash
python -m clir_benchmark.cluster retry --submission /remote/run/submission.json \
  --label clir-embed-un-LaBSE --cpus 1 --memory 16G \
  --gpus nvidia_h100_80gb_hbm3_1g.10gb:1 --reason "Resource profile verified"
```

Omitting these options retains the original script's requests. The overrides
are journaled separately without rewriting original scripts or allocations.
Retries verify that
old jobs are terminal, preserve their IDs and scheduler accounting, and connect
children to the new parent IDs. Already completed dependencies are verified
without referencing job IDs Slurm may have purged. Running or ambiguous jobs
are never resubmitted automatically.
Each job saves stage outcomes, errors, configuration, library versions, node and
allocation metadata, and measured wall time. Scheduler CPU/GPU allocation time
remains separate from model/retrieval timings and unpriced local compute.

To keep just the final retrieval results on a laptop, pull the campaign's reports,
comparisons, MTEB scores and Parquet runs. The run tables contain query IDs,
retrieved IDs, ranks and scores. The annotated rankings in the reports also
include query and retrieved text where available. For example, from the project root:

```bash
campaign=narval-20261120-transformed-retrieval
mkdir -p "artifacts/$campaign/artifacts"
rsync -rtm --exclude='.*' \
  --include='/reports/***' --include='/comparisons/***' --include='/mteb/***' \
  --include='/runs/' --include='/runs/*/' --include='/runs/*/*/' \
  --include='/runs/*/*/run.parquet' --include='/runs/*/*/timings.parquet' \
  --include='/runs/*/*/manifest.json' --include='/runs/*/*/traces.json' --exclude='*' \
  "narval:/scratch/matroid/clir-benchmark/runs/$campaign/artifacts/" \
  "artifacts/$campaign/artifacts/"
```

For a full local campaign copy, run the collector in a persistent local process:

```bash
.venv/bin/python -m clir_benchmark.cluster_monitor \
  --host fir --remote-directory /remote/run \
  --local-directory artifacts/my-fir-run \
  --remote-environment /remote/env.sh --remote-python /remote/venv/bin/python \
  --interval 30
```

The collector polls status while one independent `rsync` transfers completed
artifacts, logs, source/configuration snapshots, rankings, MTEB metrics, and full
embedding vectors. It excludes unfinished temporary artifacts and credentials,
preserves existing local files, and retries transient connection failures. Keep
the local machine awake and connected. Its PID, heartbeat, transfer history,
and latest scheduler status are saved in `.local-monitor/`. When all jobs finish,
it performs a final sync and verifies report counts and all indexed checksums,
writing `verification.json`. Remote paths remain unchanged as provenance;
relative analysis inventories work in the local copy.

### Standard preparation commands

The November 18 verified releases have one row per canonical source, with text
and edition IDs keyed by language. Select `corpus_format: verified-multilingual-v1`
for these releases. [The BM25 configuration](configs/verified-20261118-bm25.yaml)
pins all three revisions and selects chunk retrieval. It indexes each published
edition, including EUR-Lex annexes and the combined patent title/abstract text.
For patents, a language edition may contain just a title. UN documents and
individual EUR-Lex articles and annexes each keep their own chunk boundaries.

On Narval, the campaign directory is
`$SCRATCH/clir-benchmark/runs/narval-20261119-verified-bm25`. Place the checkout
in `project/` and the pinned corpus shards in
`inputs/{chemistry,eurlex,un}/data/corpus/`, plus `inputs/eurlex/data/annexes/`.
From the campaign checkout, run:

```bash
bash scripts/submit_verified_bm25.sh
```

The launcher uses `prepare-corpus --work-dir "$SLURM_TMPDIR"` to build the corpus
on node-local disk. It copies the closed SQLite database and Parquet files to
shared scratch before publishing the corpus. The BM25 stage can then reuse the
node-local space for its own build.

The three CPU jobs prepare the chunks and write one SQLite BM25 index per corpus
under `artifacts/lexical/<corpus>/<fingerprint>/`. Job IDs, validated index
paths, and logs are under the campaign's `job_status/` and `logs/`. Each index
can be reused across QA cohorts that search the same chunks with the same
analyzer. Reading the new release's QA evidence and scoring runs are later
stages. To prepare a single corpus directly with the same checkout layout:

```bash
clir-benchmark --config configs/verified-20261118-bm25.yaml prepare-corpus --corpus chemistry
clir-benchmark --config configs/verified-20261118-bm25.yaml index-bm25 --corpus chemistry
```

The original releases use the default corpus format and configuration:

```bash
uv run clir-benchmark prepare-corpus --corpus eurlex
uv run clir-benchmark prepare-relevance --corpus eurlex
```

Repeat `--corpus` to select multiple corpora, or omit it for all configured corpora.
Preparation never loads an embedding model or computes retrieval scores.

| Corpus | Retrieval input | Independent source unit |
| --- | --- | --- |
| EUR-Lex | `MehdiAstaraki/eurlex-generated-qa`, `corpus` | One article or annex in one language |
| UN | `MehdiAstaraki/un-generated-qa`, `corpus` | One complete document in one language |
| Chemistry | Both endpoints of `BASF-AI/ai4chem-clir-google-patents-within-document-abstract-pairs` | One publication's stored abstract in one language |

Questions come from each `MehdiAstaraki/*-generated-qa` dataset's `qas`
configuration. Chemistry's small QA-associated `corpus` is used only to verify
source IDs, exact text, language, and upstream revision against the full corpus.
The specified BASF snapshot contains abstracts and no titles.

Source text is retained exactly as stored, including markup and upstream cleanup;
the benchmark performs no additional cleanup. Repeated chemistry
`(doc_id, language)` endpoints are deduplicated only if their text agrees;
conflicts are errors. Identical text in distinct units remains separate.
Rejected pair endpoints remain retrievable. Only `pair_ok=true` with verdict
`exact/high` creates a direct translation association. Neither transitive links
nor patent-family relationships create positives. Original pair rows are saved.

UN generation blocks remain provenance only. Every corpus unit is retained,
regardless of QA selection or eligibility. Empty sources remain single empty chunks.

All revisions must be full commit SHAs. The default QA pins include the published
`cross_language_evidence_terra_v1` annotations from
[EUR-Lex](https://huggingface.co/datasets/MehdiAstaraki/eurlex-generated-qa/tree/c924c03d0ac73ee45a3b6910d420fe523e433d2d),
[UN](https://huggingface.co/datasets/MehdiAstaraki/un-generated-qa/tree/677117c2e82908933821ba68dfd122d273c20be0), and
[chemistry](https://huggingface.co/datasets/MehdiAstaraki/chemistry-generated-qa/tree/bb2657593e877d75e747a4602468eb0add634895).
The corpus files are unchanged, so their pins and chunk caches are preserved.
Update `qa.revision` for later QA releases; retain `corpus.revision` if source
documents are unchanged. A source
can instead specify `local_dir`, with the same `data/<configuration>/*.parquet`
layout or `data/train-*.parquet` for BASF. Local file hashes are recorded.

### Chunking contract

The 30-document pilot configuration selects `shared-sentences-v1`. [Pilot configuration](report/baseline_analysis/question_15_shared_chunks/tokenizers.yaml)

The [verified release indexing campaign](configs/verified-20261118-shared-indexes.yaml)
uses at most 200 ICU words per chunk, up to 30 words of overlap, and the eight
encoders' native token limits (`max_tokens: null`). The saved corpus contains source
offsets and stable chunk IDs. Each corpus gets one BM25 index and one document
vector index per selected model. Span mapping records complete and partial snippet
matches in the annotated edition.

From the staged Narval checkout, submit the chunking jobs first, then queue the
indexes. The launcher records the Slurm dependencies and job IDs in
`job_status/submissions.tsv`. Use `bm25` or `dense` in place of `indexes` to
select just one backend, and repeat `--corpus` or `--model` to select a subset.

```bash
bash scripts/submit_shared_indexes.sh chunks
bash scripts/submit_shared_indexes.sh indexes
```

### Updating the chemistry indexes on Narval

The December 9 chemistry campaign searches all 709,308 publications in the
pinned release, including the six `corpus_added_jev_exact` shards. Stage the
eleven `data/corpus/*.parquet` files, `report.json`, and `manifest.json`
under `inputs/chemistry/` in the new campaign. Verify the shard hashes against
the pinned release manifest. The staged checkout goes in `project/`, with
the original Narval PyICU package available under `python-deps/`.
[Chemistry configuration](configs/verified-20261209-chemistry-indexes.yaml)

```bash
export CLIR_SHARED_RUN="$SCRATCH/clir-benchmark/runs/narval-20261209-chemistry-indexes"
cd "$CLIR_SHARED_RUN/project"
bash scripts/submit_shared_indexes.sh all --config configs/verified-20261209-chemistry-indexes.yaml
```

`prior_index_campaign` selects the read-only control campaign. Override it
with `--prior-campaign PATH`. Incremental preparation uses current metadata,
translation pairs, and edition membership. It reuses boundaries for matching
source text and identities. BM25 reuses postings and updates language and term
statistics over the full current collection. Dense jobs reuse document vectors
and token audits by chunk ID and encode the remaining chunks per model.
Index updates do not require question data or evidence mapping.

For a release that only removes indexed chunks, pass `--reuse-only` to
`scripts/submit_shared_indexes.sh`. Each dense job uses a CPU allocation,
checks that every current chunk has a vector in the prior model index, and
copies those vectors with their original encoding settings. A missing vector
stops that model's job. Omit the flag to allow GPU encoding of new chunks.
Use the same flag for both commands when submitting `chunks` and `indexes` separately.

Use `--baseline bm25` or `--baseline dense` with `all` or `indexes`, or
repeat `--baseline` to enable both. Repeat `--model` to select individual
encoders. The default selection comes from the campaign configuration. All
selected backends share the same chunk boundaries. For comparisons with the
November 19 control, use the same query cohort and retrieval settings and
record the change in corpus membership. Each index manifest records reused,
new, and retired chunks, prior build time, and current build time. Dense
manifests also distinguish a cached delta from a newly encoded delta. Job IDs,
dependencies, and validated artifact paths are under `job_status/`.

### IPC section C expansion and exact duplicate removal

The IPC section C configuration pins the expanded release at
`69a167661053d44e43e7ae375f345a3fd0b537b1`. Stage all 25 full-corpus shards,
the `duplicate_documents` and `duplicate_abstracts` tables, and the published
QA, evidence, source qrels, release manifest and report under
`inputs/chemistry/`, preserving the release layout. The previous December 9
campaign supplies reusable chunks, postings and vectors. [Campaign configuration](configs/verified-20261209-chemistry-ipc-c-indexes.yaml)

```bash
export CLIR_SHARED_RUN="$SCRATCH/clir-benchmark/runs/narval-20261209-chemistry-ipc-c-dedup"
cd "$CLIR_SHARED_RUN/project"
bash scripts/submit_shared_indexes.sh all \
  --config configs/verified-20261209-chemistry-ipc-c-indexes.yaml \
  --verify-chemistry-evidence
```

`deduplication_rules` defaults to an empty list. A configuration or repeated
`--dedup-rule RULE` options can select any subset. The selected rules run on
the **entire** chemistry corpus in this order:

| Rule | What is indexed once |
| --- | --- |
| `whole-document` | All available language retrieval texts of a publication jointly, grouped by `full_retrieval_text_fingerprint`. |
| `language-abstract` | One edition per matching `(language, abstract_sha256)`. Editions in other languages remain independently eligible. |
| `language-text` | One edition per language and exact nonempty title-and-abstract retrieval text among remaining editions. |

Each group keeps the lowest remaining publication ID. Source records retain
the published IDs and metadata. An edition alias maps each suppressed edition
to its indexed representative. `deduplication_additions_config: corpus_added_family_ipc_c`
selects the 859,905 new publications for the duplicate audit. For each
enabled lookup, the audit matches their `_id`s against `publication_id` and
exports every member of the matching groups, including older publications.
The prepared corpus includes `duplicate-audit.json`, `added-duplicate-members.parquet`,
and `edition-aliases.parquet`. The optional `--verify-chemistry-evidence`
checks the published QA evidence against the canonical chunks before the
dependent index jobs can start. Use the same selection flags for separate
`chunks` and `indexes` submissions.

### Current chemistry retrieval on Narval

Use `$SCRATCH/clir-benchmark/runs/chemistry-current/project/configs/chemistry-current.yaml`
as the CLI's `--config` for current chemistry retrieval. The campaign's
`index-inventory.json` lists the BM25 and dense index paths and the counts
of indexed, reused and retired chunks. Dated campaign configurations select
specific releases for historical comparisons.

The December 10 configuration pins the release with 1,093,359 publications
and 4,000 verified questions. It uses the December 9 deduplicated campaign
as the source for surviving document vectors and BM25 postings. To rebuild
or verify this release from its staged campaign directory:

```bash
export CLIR_SHARED_RUN="$SCRATCH/clir-benchmark/runs/narval-20261210-chemistry-pruned"
cd "$CLIR_SHARED_RUN/project"
bash scripts/submit_shared_indexes.sh all \
  --config configs/verified-20261210-chemistry-pruned-indexes.yaml \
  --reuse-only
```

After the jobs finish, `scripts/verify_pruned_patent_indexes.py` accepts the
same `--config` and `--removed-publications "$CLIR_SHARED_RUN/inputs/removed-publications.parquet"`.
It checks the exact set of removed publication IDs, the surviving editions
and their aliases, BM25 membership, and the ordered rows in every dense index.

To compare with the full, undeduplicated release, use `--dedup-rule none`.
Use the same control selection (or the same selected rules) in subsequent
benchmark CLI commands so that retrieval resolves the matching indexes.
Keep the release, queries, retrieval models and chunk settings matched when
measuring differences in ranking and indexing time.

### Original-question retrieval on the December 10 chemistry corpus

The [retrieval configuration](configs/verified-20261210-chemistry-retrieval.yaml)
uses all 3,938 questions in QA revision `ed8c485d7f9ce0eff7f1f85dfce0cc625b719112`.
It reuses the deduplicated corpus, BM25 postings and eight document embedding
indexes from `narval-20261210-chemistry-pruned`. Evidence in a linked patent
publication is checked against the question's published exact pair, the
target edition and the quoted text. Each setting uses the same eligible
questions and chunk judgments for BM25, dense and hybrid.

The staged Narval campaign is
`$SCRATCH/clir-benchmark/runs/narval-20261210-chemistry-retrieval-ed8c485d`.
Its `artifacts/runs/chemistry` directory stores rankings, timings and reusable
component candidates. The corresponding `artifacts/reports/chemistry`
directories contain per-query scores, settings summaries and annotated rankings.
The campaign archives results under the same campaign name in
`/project/def-mahyarh/matroid/clir-benchmark/`.

### Reviewed December 13 Narval campaign

The [reviewed configuration](configs/verified-20261213-retrieval.yaml) selects
the original, translated and native HyDE queries for eight encoders. The
chemistry review removed patents and EUR-Lex added articles and annexes, so
the campaign searches all 3,938 and 3,991 questions respectively. All ten UN
corpus shards match November. Search the 2,294 new UN questions and keep the
1,698 older questions separate until aggregation.

The release pins and selected IDs are recorded in `inputs/selection.json`.
The UN input directory is a filtered mirror. Its published `manifest.json`
describes the complete release, while the selection records the subset hashes.
The expected eligible pairwise plus mixed counts are 12,757 for chemistry,
19,852 for EUR-Lex and 15,859 for UN additions. An empty evidence list drops a
setting only if no selected target language has a positive. Recorded generation
refusals keep their original eligibility and receive an empty ranking.

**Local staging.** Start with the completed December generation directory and a
fresh campaign name. These commands package the verified Parquets, manifests,
request and invocation records, then check the reviewed releases against the
original questions. No generator is contacted.

```bash
campaign=narval-20261213-verified-retrieval
work="artifacts/$campaign"
remote="/scratch/matroid/clir-benchmark/runs/$campaign"
.venv/bin/python scripts/stage_reviewed_inputs.py --root "$work" --package-generations
.venv/bin/python scripts/stage_reviewed_inputs.py --root "$work"
ssh narval "mkdir -p '$remote/project' '$remote/receipts' '$remote/generations/december' '$remote/logs' '$remote/job_status'"
rsync -rtR --checksum --exclude=__pycache__ --exclude='*.pyc' \
  src/clir_benchmark/ scripts/ configs/verified-20261213-retrieval.yaml pyproject.toml \
  "narval:$remote/project/"
(cd "$work" && sha256sum december.tar.gz receipts/december.sha256 > receipts/upload.sha256 &&
  rsync -rtR --checksum december.tar.gz inputs/ receipts/{inputs,december,upload}.sha256 "narval:$remote/")
```

**Narval preparation and launch.** Use the staged project, the original
November generation cache and the installed offline environment. The two
commands ending in `--submit` and `launch` schedule work. The preview commands
only inspect inputs and print the plan.

```bash
base="$SCRATCH/clir-benchmark"
cd "$base/runs/narval-20261213-verified-retrieval"
ln -s ../narval-20261119-shared-indexes/python-deps python-deps
sha256sum -c receipts/upload.sha256 &&
  tar -xzf december.tar.gz --no-same-owner -C generations/december &&
  (cd generations/december && sha256sum --quiet -c ../../receipts/december.sha256) &&
  sha256sum receipts/december.sha256 > receipts/december-verified.sha256
sha256sum --quiet -c receipts/inputs.sha256 &&
  sha256sum receipts/inputs.sha256 > receipts/inputs-verified.sha256
cd project
source "$base/env.sh"
export PYTHONPATH="$PWD/src:$PWD/../python-deps" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$base/venv/bin/python" scripts/submit_reviewed_indexes.py
bash scripts/submit_reviewed_retrieval.sh plan
"$base/venv/bin/python" scripts/submit_reviewed_indexes.py --submit
bash scripts/reviewed_campaign.sh launch
```

For a smaller campaign set `baselines` in its own config before staging.
Use repeated `--baseline` options with `submit_reviewed_retrieval.sh plan`,
`submit` or `resume` to select from prepared artifacts. Omitted parents must
already have matching saved results. Each hybrid fuses the corresponding
BM25 and dense top 1,000 lists. Each Qwen reranker scores its parent's top 100
with the original question. Array dependencies use successful completion,
matching individual encoder tasks wherever possible. There are no ADORE jobs.

The launch command reuses recorded job IDs and successful task receipts on
retry. Retry failed index jobs with the index command first. Let a partially
failed array leave the queue before resuming it. See `job_status/reviewed-jobs.json`
and `job_status/retrieval/submissions.tsv` under the campaign. Keep the deployed
config and index code fixed throughout the run.

The final CPU job writes `summary/settings.csv` and `summary/manifest.json`.
The current cohort covers just the scheduled questions. Combined UN rows
recompute scores over matching, disjoint per-query results, including historical
BM25 rankings recovered without another search. Transformed rerankers have
only new UN rows. Deltas compare query transformations to the same original
retriever, reranking to its parent, hybrid to dense, and dense to BM25.
Generation accounting deduplicates original request keys across settings and
retrievers. Missing prices and times stay unknown. Pipeline latency is estimated
from recorded generation times and amortized retrieval, encoding and reranking.

### December 17 chemistry refresh

The [chemistry retrieval configuration](configs/verified-20261217-chemistry-retrieval.yaml)
pins the refreshed release, the eight previously evaluated encoders and the
same 16 modes. The December 13 campaign supplies read-only indexes and request
histories. Changed documents require a fresh search for all 4,000 questions.
The new indexes keep 1,705,884 editions after deduplication. Removed editions
are omitted, aliases are remapped and unchanged matching chunks can reuse
postings and vectors. The 13,172 eligible pairwise and mixed evaluations use
the refreshed evidence. Empty evidence for one language contributes no
positive for that language.

**Local preparation** uses the release alongside its published verification
receipt in `../work/verified.json` relative to the release directory. The
staging command checks the previous selection, the release checksums and all
retained question texts and languages. It writes just the 593 additions to
the [generation configuration's](configs/verified-20261217-chemistry-query-generation.yaml)
QA directory and excludes the 531 retired IDs. Keep the campaign layout shown
below. Use a fresh destination for a different mode selection.

```bash
campaign=narval-20261217-chemistry-retrieval
work="artifacts/$campaign"
remote="/scratch/matroid/clir-benchmark/runs/$campaign"
cfg=configs/verified-20261217-chemistry-retrieval.yaml
gen=artifacts/verified-20261217-query-generation
.venv/bin/python scripts/stage_chemistry_refresh.py
generate=(.venv/bin/python scripts/run_generation_shards.py
  --config configs/verified-20261217-chemistry-query-generation.yaml
  --state-dir "$gen/jobs" --workers 4 --shard-size 250 --record-refusals)
"${generate[@]}" --plan
ssh narval "mkdir -p '$remote'/{project,generations/december,artifacts,logs,job_status,receipts}"
rsync -rtR --checksum --exclude=__pycache__ --exclude='*.pyc' \
  src/clir_benchmark/ scripts/ "$cfg" pyproject.toml "narval:$remote/project/"
(cd "$work" && rsync -rtR --checksum inputs/ receipts/inputs.sha256 "narval:$remote/")
```

**On Narval** verify the inputs before scheduling the index updates.
The relevance job depends on shared chunks. It can run alongside BM25 and
the eight dense index jobs.

```bash
set -e
base="$SCRATCH/clir-benchmark"
cd "$base/runs/narval-20261217-chemistry-retrieval"
test -d python-deps || ln -s ../narval-20261119-shared-indexes/python-deps python-deps
sha256sum --quiet -c receipts/inputs.sha256
sha256sum receipts/inputs.sha256 > receipts/inputs-verified.sha256
cd project
source "$base/env.sh"
export PYTHONPATH="$PWD/src:$PWD/../python-deps" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cfg=configs/verified-20261217-chemistry-retrieval.yaml
"$base/venv/bin/python" scripts/submit_reviewed_indexes.py --config "$cfg"
bash scripts/submit_reviewed_retrieval.sh plan --config "$cfg"
"$base/venv/bin/python" scripts/submit_reviewed_indexes.py --config "$cfg" --submit
bash scripts/reviewed_campaign.sh relevance --config "$cfg"
```

**Local paid generation** can run during indexing. Only the command with
`--run` makes API calls. It plans 3,558 translations, 593 identity outputs
and 593 native-language HyDE passages. To select just one family add
`--stage translate` or `--stage generate-hyde` to the generator array before
planning, and select corresponding baselines in the retrieval config before
staging. Review failed shard logs before using `--retry-failed` with
`--run`. The offline steps verify table contents and retain request
histories including retries, provider refusals, usage, prices and durations.

```bash
set -e
"${generate[@]}" --run --retry-transient
"${generate[@]}" --assemble
.venv/bin/python scripts/stage_reviewed_inputs.py --package-generations \
  --generation "$gen" --root "$work"
(cd "$work" && rsync -rtR --checksum december.tar.gz \
  receipts/{december,upload}.sha256 "narval:$remote/")
```

**Launch from Narval** after the generation upload. The offline assembly
verifies and reuses retained questions from the prior campaign, including
their original generation costs. A missing request stops assembly. The
readiness check waits for successful assembly, relevance and indexing.
The full run then uses 86 arrays for 297 result sets. Each translation
language is evaluated separately. The summary uses the same control
comparisons and latency estimates as the December 13 campaign above.

```bash
set -e
cd "$SCRATCH/clir-benchmark/runs/narval-20261217-chemistry-retrieval"
sha256sum -c receipts/upload.sha256
tar -xzf december.tar.gz --no-same-owner -C generations/december
(cd generations/december && sha256sum --quiet -c ../../receipts/december.sha256)
sha256sum receipts/december.sha256 > receipts/december-verified.sha256
cd project
bash scripts/reviewed_campaign.sh launch --config configs/verified-20261217-chemistry-retrieval.yaml
```

The **EUR-Lex repair** is independent. In the December 13 campaign's
`project` directory, `bash scripts/submit_reviewed_retrieval.sh resume`
uses saved receipts to skip completed results. With the original 746 results
present this schedules just the missing native HyDE BM25 task and its eight
hybrids. Then `bash scripts/reviewed_campaign.sh summary` schedules the
original 755-result summary after those hybrids. Neither command uses the
refreshed chemistry inputs.

### Multicore BM25

Use the top-level YAML setting `bm25_workers: 8` or override it with
`--bm25-workers 8`. The default of one preserves the previous serial run
identities. The index, relevance data, translations, HyDE passages and dense
results are shared. Keep the same worker count when selecting saved BM25
results for evaluation, hybrid fusion, reranking and comparisons.

For example, with a prepared campaign and its saved native-language HyDE passages,

```bash
cfg=configs/verified-20261217-chemistry-retrieval.yaml
for n in 1 8; do
  for stage in retrieve evaluate; do
    python -m clir_benchmark --config "$cfg" "$stage" --corpus chemistry \
      --baseline hyde-bm25 --hyde-language question-language --bm25-workers "$n"
  done
done
```

Run retrieval on a compute node with at least the requested CPUs. Each
process opens its own read-only connection to one SQLite index. The parent
writes the results in input order. Concurrency is bounded by the number of
nonrefused queries in each batch (`runtime.query_batch_size`, default 16).
Dense retrieval and fusion from cached candidates start no search workers.

Compare rankings, retrieval metrics and total run seconds across worker
counts. Per-query search seconds are amortized batch wall times. Count
`batch_wall_seconds` once per setting and batch start when aggregating.
A difference in throughput does not establish a difference in individual
query latency. Mixed campaign summaries flag differences in worker count.
No new generation calls are needed.

For a fresh reviewed campaign set the worker count before launching or
pass the override to `scripts/submit_reviewed_retrieval.sh` on plan, submit
and resume. Only the BM25 searches request the extra CPUs.

#### Existing Narval campaigns

The December rollout uses a separate staged checkout and the original absolute
config path. For each corpus the benchmark compares every score and ID for
the first 1,000 results of 32 searches in two settings. It uses a single
eight-core node, the same local index copy and alternating execution order.
The following commands are explicit live operations. Run the benchmark
inside an eight-CPU allocation with node-local scratch. Use the resulting
receipt to start the rollout from the staged checkout.

```bash
campaign="$SCRATCH/clir-benchmark/runs/narval-20261217-chemistry-retrieval"
cfg="$campaign/project/configs/verified-20261217-chemistry-retrieval.yaml"
receipt="$campaign/receipts/chemistry.pilot.json"
bash scripts/narval_bm25_workers.sh "$campaign" benchmark --corpus chemistry \
  --config "$cfg" --output "$receipt"
bash scripts/narval_bm25_workers.sh "$campaign" rollout start --corpus chemistry \
  --config "$cfg" --pilot "$receipt"
```

The rollout only selects running single-core BM25 jobs with matching
verified inputs and a measured pilot speedup. Each replacement searches
from the beginning. Its output and verification records are independent of
the original. A one-shot Slurm job keeps a completed original and stops
redundant work. If the replacement wins, another job verifies its full
coverage and checksums and queues the new downstream tasks and summary on
hold before cancelling the superseded parent. It then publishes the winning
receipt and releases the new tasks. Unaffected tasks keep their IDs.

Inspect `job_status/retrieval/bm25-workers/<key>/race.json` and
`verified.json` for both sets of IDs, the winning result and checksums.
Repeating `rollout start` reuses registered jobs. An interrupted handoff can
be retried with `rollout handoff --config "$cfg" --key "$key"` from the
same staged wrapper. Finish any interrupted switch before resuming downstream
work. For downstream retries use the staged launcher with the original
configuration after all races have resolved. It restores the selected worker
count for each branch from these records.

### Shared chunk preparation details

Install `uv sync --extra shared-chunks` for preparation. The configuration pins
Narval's ICU 73.2. Set `chunking.icu_version` to the installed ICU version to
run a different segmentation experiment. The ICU word iterator uses dictionaries
for Chinese and Japanese. Numbers count as words and punctuation is retained.

- `prepare-corpus` appends whole sentences up to `max_words`. It tests the exact
  source slice with every tokenizer listed under `chunking.models`. Each complete
  document input, including its prefix and special tokens, must fit the
  model's native limit. A numeric `max_tokens` sets an additional ceiling.
  The pilot limits are 200 words and 512 tokens.
- An overlong sentence is split at an ICU word boundary. An overlong word can
  be split at a Unicode code-point boundary. The stored half-open offsets
  preserve source text, punctuation, whitespace and complete edition coverage.
- `overlap_words` sets an upper bound of 64 words for the pilot.
  The chunker prefers complete trailing
  sentences and can repeat a long sentence's suffix. It drops overlap when
  needed to preserve the next complete sentence. The resolved policy, model
  revisions, prefixes, limits and tokenizer versions identify the shared chunks.
- `index-bm25` and `embed --kind document` read the published `chunks.parquet`.
  Each selected encoder writes one vector per chunk. Selecting a single
  retriever via `--model` reuses the same eight-tokenizer chunk boundaries.
- On a verified release, `map-verified-spans --corpus un` (or another corpus)
  joins the published evidence offsets to these chunks. `span-map.jsonl` includes
  every intersection with source and chunk offsets. `known-chunk-qrels.tsv`
  includes each query/chunk pair that contains a complete original-edition span.
  Its manifest counts spans that require multiple chunks.

The earlier BGE-only chunk configurations use `source-token-windows-v1`, with a pinned
BGE-M3 tokenizer, a 512-token ceiling and 64 content tokens of overlap.

## Candidates and multilingual evidence

`candidate_mode: best` selects one candidate per original generation task **and
generator model**. Legal task identity uses the generation file and provenance
task ID. Chemistry uses the generation file and `decider_routing_task`.

A unique exported `is_best=true` wins. Without one, select the highest grader
`total_score`, then ascending candidate rank, then QA ID; missing ranks sort
last. Missing task identity, multiple marked winners, or scores needed for
selection are errors. `candidate_mode: all` retains all candidates without
requiring scores. Selection precedes relevance filtering: a dropped winner is
never replaced. There are no additional quality thresholds.

At the included snapshot pins, read-only QA validation found **23 EUR-Lex task
groups and 22 UN task groups** without an explicit winner and with missing grader
scores. Chemistry candidate selection validates. Strict `best` mode stops on
these groups as specified; it never silently drops them or switches to `all`.
Correct the selection/grading metadata before preparing these best-mode cohorts,
or deliberately choose the supported all-candidates experiment. The local
`artifacts/input-validation-latest.json` report lists affected QA IDs and task
identities from the updated exports. All 10,691 exported QAs pass annotation-shape
validation; this does not assert that every QA has support in every setting.

The published QA field contains individual, source-specific spans:

```json
{
  "evidence_alignment_contract": "cross_language_evidence_terra_v1",
  "evidence_alignment_eligibility": "eligible",
  "evidence_all_languages": {
    "fr": [
      {
        "source_unit_id": "exact corpus unit ID",
        "language": null,
        "text": "A complete verbatim supporting span.",
        "origin": "cross_language_alignment",
        "anchor_id": "source-anchor",
        "alignment_id": "alignment-id",
        "validation_status": "pending_review",
        "match_status": "exact"
      }
    ]
  }
}
```

Each `text` is checked independently; several spans may refer to the same unit.
The language key is authoritative when a record's `language` is null, and must
agree with the corpus unit. Separate indispensable articles need source-specific
records. Alignment flags never establish relevance: spans marked `pending_review`
are accepted only when the literal substring and chunk-containment checks pass.
The original span record, including anchor IDs, origin, validation status, and
generation provenance, is preserved in each match's `annotation_json`.

`evidence_alignment_status` uses the same language-keyed lists with source IDs
and `status` values. `not_found`, `uncertain`, and `invalid` are supplied outcomes
with no qualifying span. Their reasons remain diagnostics, never searchable
evidence. `matched`/`source_exact` without a span, unknown statuses, and bare empty
language lists do not establish that annotation is complete. Missing annotations
block an affected setting; a source with no version in that language is separately
reported as unavailable.

Under this published contract, `no_exact_source_passage` and
`quarantined_source_language` are completed alignment exclusions. For language keys
present in both annotation mappings they supply no translated spans. They are
recorded as provenance and do **not** suppress independently qualifying raw
answers or evidence. Other eligibility values do not imply completion.

The release covers **en, de, es, fr, zh**, now the default target languages.
All available corpus languages are still prepared and cached. Configure additional
targets when their annotations are available, or use `target_languages: []` to
request every corpus language and report missing annotations. The convenience
fields `evidence_en`, `evidence_fr`, etc. are not used because they lack source IDs.

The original overlay format remains supported: one record per source-language
unit with `source_unit_id`, an `evidence` list, and an optional string `answer`.
An explicitly supplied `evidence: []` record can establish annotation completion
without a positive span. Duplicate aggregate records, language/ID mismatches,
and unassociated sources remain validation errors.

Alternatively, set `evidence_file: ../annotations/evidence.jsonl`. Each line has
`query_id` (or `_id`) and the complete `evidence_all_languages` mapping for that
QA, in either supported format. Native overlays may also provide
`evidence_alignment_status`, `evidence_alignment_contract`, and
`evidence_alignment_eligibility`. An overlay replaces all four annotation fields
together (omitted alignment fields are cleared) and preserves raw answer/evidence.
An overlay may span configured corpora; `validate --inputs` checks its QA IDs
and annotation shapes.

Original-context-language sources use raw answer/evidence without redundant
multilingual records. Other associated language versions require annotations.
An empty record is distinct from a missing record and does not suppress exact
matches from raw fields. This pipeline does not generate or translate annotations.

### Exact relevance

Both raw `answer` and `evidence` are checked independently, together with every
source-specific multilingual span. Any nonempty string qualifies if it occurs
contiguously in an associated source and fits completely inside a chunk. No
trimming, case folding, whitespace/Unicode normalization, markup removal,
translation, or fuzzy matching is applied. Nonempty whitespace-only strings are
also treated literally.

Every occurrence and containing chunk is labeled, including repeated occurrences
and overlapping chunks. Existing evidence offsets/statuses and source-level
`source_qrels` never directly become chunk positives.

Every explicitly involved source is indispensable; language versions of the
same source are alternatives for one requirement. Separate articles can supply
separate chunks. Unresolved involvement, unavailable language versions, absent
exact spans, and boundary-crossing spans are recorded in eligibility diagnostics.

Missing multilingual annotations **block the affected setting**; no partial
qrels are published for it. Other settings remain available. Preparation returns
exit code 2 if any setting is blocked. A supplied annotation without qualifying
support drops that QA from that setting, without changing the corpus.

## Run baselines later

These are explicit benchmark execution commands; preparation and tests do not
invoke them on real datasets:

```bash
uv sync --extra models --extra test
uv run clir-benchmark embed --corpus eurlex --model bge-m3
uv run clir-benchmark retrieve --corpus eurlex --model bge-m3
uv run clir-benchmark evaluate --corpus eurlex --model bge-m3
```

`embed --kind document` works independently of QA preparation; `--kind query`
prepares only query vectors. The default is `both`. Repeat `--model` or omit it
for the configured list. Only ready settings are retrieved/scored, with blocked
settings recorded in manifests.

### Translate then retrieve

#### Verified November 18 question releases

The [query generation configuration](configs/verified-20261118-query-generation.yaml)
pins the 6,000 verified questions. It uses the `verified-qas` input mode, which
reads just the question ID, text, and language from each `qas` table. The QA sources
can point to local mirrors through `qa.local_dir`. The output directory can point
to the campaign's shared scratch storage.

```bash
.venv/bin/clir-benchmark --config configs/verified-20261118-query-generation.yaml translate --dry-run
.venv/bin/clir-benchmark --config configs/verified-20261118-query-generation.yaml generate-hyde --dry-run
```

For local execution, the generation launcher divides each corpus and variant into
groups of 250 sorted question IDs. The following command writes a plan with the
expected output and LLM request counts.

```bash
PYTHONPATH=src .venv/bin/python scripts/run_generation_shards.py \
  --config configs/verified-20261118-query-generation.yaml \
  --state-dir artifacts/generation-job-logs --workers 4 --plan
```

Use `--run` in place of `--plan` to start paid calls. Use `--stage translate` or
`--stage generate-hyde` to select either stage independently. Each worker writes
an append-only log and keeps completed responses across restarts. After all
workers finish, the launcher checks every shard against its pinned questions
and writes the canonical full-cohort artifacts, including the original API
costs and durations. Use `--assemble` to repeat this check offline from local
QA mirrors. A `verified.json` receipt lists each canonical artifact and manifest
checksum. To work on one group, the generation CLI accepts `--shard-size 250
--shard-index 0` with the desired corpus and language. Shard indices start at zero.

For the November 20 cohort, use [the updated generation configuration](configs/verified-20261120-query-generation.yaml).
It selects 5,299 questions, requests translation into each corpus language and
generates HyDE in the original question language. New requests have a 16,384-token
completion limit. Compatible 8,192-token successes retain their original request
history, timing and costs. Refusals remain recorded as terminal outcomes. The
runner saves failed shard names and lets the remaining shards finish. Use
`--retry-failed` to resume after addressing an outstanding failure.

The November 18 campaign supervisor runs one stage locally with eight workers
and transfers its verified data to the Narval campaign. For example,
`bash scripts/run_verified_generation_stage.sh translate --retry-transient`
runs translation. Select `generate-hyde` to run HyDE. The optional retry flag
allows up to three total attempts for a request after transient HTTP, transport,
or malformed-response failures. HTTP authorization and payment failures stop
the worker. The retry history survives restarts and contributes to per-query
cost and request time. The supervisor checks the transferred data and request
ledgers by SHA-256 before publishing manifests. Use `--transfer-only` to resume
verification and transfer after a connection interruption.

Add `--record-refusals` to preserve a provider's content filter or explicit
refusal as a terminal outcome for that question. Its variant has status
`provider_refused`, null text, and the original request key, cost, and latency.
Each method reports `provider_refused_count` for its full cohort and by output
language and model. This policy can also be set with
`query_generation.record_refusals: true`. Use the same policy for generation,
verification, transfer, and locating the published artifact. Cached successful
calls and provider refusals carry over from an interrupted strict run.

These commands list planned languages, models, and request counts. To make the
paid calls, run the corresponding command without `--dry-run`, with
`OPENROUTER_API_KEY` in the environment or the configured env file. Repeat
`--corpus` to select a subset. Translation also accepts repeated
`--translation-language` options from the selected corpus's language set. Use
`--verify` to check existing outputs against the pinned questions and print
their cost and latency summaries. A failed request keeps its history and can
be retried explicitly with `--retry-failed`.

Translation writes one variant per corpus language and preserves the original
verbatim for matching languages. HyDE writes one passage per question, in its
original language, in a `question-language` artifact. Arabic routes to GPT-5.6
Luna, German, English, Spanish, French, and Russian route to Claude Haiku 5.5,
and Japanese and Chinese route to Qwen3.8 27B. The model follows the output
language in each method.

Each artifact contains its QA revision, prompt, original questions, generated
text, and request references. Manifests report cost and client-measured API
request time by output language and model. Invocation records show the requests
made by that invocation. `provider_cost_usd` comes from the completion response,
`estimated_cost_usd` uses configured token rates, and `api_cost_usd` prefers the
provider's figure per attempt. Qwen pricing varies by provider, so its cost
comes from the completion response when available.
[OpenRouter Luna pricing](https://openrouter.ai/openai/gpt-5.6-luna) ·
[Haiku pricing](https://openrouter.ai/anthropic/claude-haiku-5.5) ·
[Qwen pricing](https://openrouter.ai/qwen/qwen3.8-27b)

For the later hybrid evaluation, run each translated language separately
using the same completed chunks, eligible questions, qrels, corpus pool,
dense model, BM25 settings, and fusion parameters as the original-query hybrid
control. The HyDE artifact carries the original question and its generated
passage for the later choice of BM25 input.

#### Prepared relevance workflow

The `translate-dense`, `translate-bm25`, and `translate-hybrid` baselines run each
translated query language **separately**, using the same query IDs, eligible
cohorts, full document pools, and qrels as the corresponding untranslated baseline.
For example, an English query translated into French is evaluated both against
each configured pairwise document pool and against the mixed pool. Translation
language and document-pool language are separate experiment dimensions. Rankings
from different translated languages are never fused. Hybrid still fuses its dense
and BM25 branches for one query translation.

Translation languages come from `target_languages` (currently en, de, es, fr, zh),
or all corpus languages when that list is empty. Only queries eligible in at least
one ready setting are translated. Queries already in the requested language are
copied exactly as an `identity` control with zero API calls, tokens, and cost.
Blocked settings remain blocked; translation does not create evidence or change
relevance judgments.

The supplied prompts are stored in
[`chemistry.txt`](src/clir_benchmark/prompts/chemistry.txt) and
[`law.txt`](src/clir_benchmark/prompts/law.txt), with the shared
[`query.txt`](src/clir_benchmark/prompts/query.txt) template. EUR-Lex and UN use the
law prompt. Only the original query and source/target language tags enter the
request: no answers, supporting passages, or document metadata. The prompts'
wording is preserved, with the pasted Markdown escapes removed.

The model and provider are deliberately unset. Before running live translation,
set `translation.model`, the full `translation.endpoint` URL, and your provider's
USD token prices in `configs/benchmark.yaml`. The adapter accepts the
[Chat Completions request and response format](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).
For example, the OpenAI endpoint is `https://api.openai.com/v1/chat/completions`;
an alternative provider must implement that protocol. Credentials come from
`TRANSLATION_API_KEY`, or the environment variable you select with `api_key_env`.
Set `api_key_env: null` for an unauthenticated local endpoint. No new dependency
is needed; request-cache locking uses POSIX file locks.

`response_format: json_schema` requests exactly one `translation` string. Use
`json_object` or `text` if the selected endpoint does not support JSON schema;
all modes still enforce the same JSON contract locally. `request_options` allows
model-specific `temperature`, `top_p`, `seed`, `max_completion_tokens`, `max_tokens`,
and `reasoning_effort`. None are forced by default. Choose a stable model snapshot
when available and record suitable generation options for your experiment.

After corpus and relevance preparation, this example compares French translation
against untranslated BM25:

```bash
# Only this command makes translation API calls.
uv run clir-benchmark translate --corpus chemistry --translation-language fr
uv run clir-benchmark index-bm25 --corpus chemistry
uv run clir-benchmark retrieve --corpus chemistry --baseline bm25
uv run clir-benchmark retrieve --corpus chemistry --baseline translate-bm25 --translation-language fr
uv run clir-benchmark compare-translations --corpus chemistry --baseline bm25 --translation-language fr
```

`compare-translations` evaluates the existing runs and writes `report.json`,
`per_query.json`, and `settings.csv` under `artifacts/comparisons`. It reports
absolute metric deltas (translated minus original), mean translation cost, and
timing components on exactly matched query/setting cohorts. It never translates,
loads an encoder, or executes retrieval. To score a translated run alone, use
`evaluate --baseline translate-bm25 --translation-language fr`.

Dense and hybrid reuse existing document vectors and encode translations as
queries with the selected retrieval model's normal query adapter:

```bash
uv run clir-benchmark embed --corpus chemistry --model bge-m3
uv run clir-benchmark embed --corpus chemistry --model bge-m3 --kind query --translation-language fr
uv run clir-benchmark retrieve --corpus chemistry --model bge-m3 --baseline dense
uv run clir-benchmark retrieve --corpus chemistry --model bge-m3 --baseline translate-dense --translation-language fr
uv run clir-benchmark compare-translations --corpus chemistry --model bge-m3 --baseline dense --translation-language fr
```

For hybrid, prepare the BM25 index and replace `dense`/`translate-dense` with
`hybrid`/`translate-hybrid`. Repeat `--translation-language` to select multiple
independent variants. Omitting it from `translate`, `compare-translations`, or a
`translate-*` retrieval/evaluation runs all configured target languages. For
`embed`, omission continues to mean original queries; supply each desired
translation language explicitly. Ordinary commands and `baselines: [dense]`
retain their existing behavior. No preparation, embedding, retrieval, or scoring
command implicitly calls the translation API.

Each request is cached by query ID, query text, source/target languages, exact
prompts, endpoint, model, and request options. The cache is shared across retrieval
models and baselines. The request and raw response (including reported model and
usage), elapsed time, and each attempt's status are retained under
`artifacts/translation_requests`; credentials are excluded. Completed translation
sets publish immutable query Parquet files and manifests. Changing prices can
recompute cost estimates using cached responses without calling the API again.

Malformed JSON, extra or duplicate keys, blank translations, refusals, truncation,
and transport failures stop translation without substituting the original query.
Successful requests survive an interrupted batch. Failed or interrupted requests
require an explicit `translate --retry-failed`; retries preserve prior attempts
and include their known usage and time in accounting. Concurrent processes cannot
issue the same cached request simultaneously.

Cost uses reported input/output token counts and configured USD rates per million
tokens, including a cached-input rate when supplied. Without that rate, all input
tokens are charged at the regular configured input rate. Unknown usage or prices
produce `null`, not a free request. Summaries count each query once per translation
language; do not add costs across settings or retrievers that reuse those requests.
These are API cost estimates; local embedding and retrieval compute are not priced.

Latency reports retain the original API-call duration even when translations are
reused. Retrieval timing measures search and fusion, excluding index loading and
result writing, and divides each batch's time among its queries. Query encoding
time is the cached embedding build wall time divided by its input count. The
comparison adds these **offline component measurements**; it does not claim a
measured online end-to-end latency. Historical retrieval runs without timings
remain usable for quality comparison and show `null` latency; use a fresh output
directory to measure those runs. Keep runtime, device, and batch sizes consistent
when comparing timings.

### One selected question per document

[`configs/selected-document.yaml`](configs/selected-document.yaml) is an opt-in
experiment using `candidate_mode: best-per-document`, `retrieval_unit: document`,
and `baselines: [dense, translate-dense, hyde-dense]`. It keeps all eight embedding
models and all three corpora, reusing the Fir campaign's prepared corpus and
document vectors. The original all-question and chunk retrieval experiments keep
their existing identities and behavior.

Selection pools every available generated question for a canonical source document
across generators and language versions. It chooses the largest numeric
`total_score`, ignoring the per-generator `is_best` flag. Among questions tied for
that score, the preferred generators are one equal-priority group:
`anthropic/claude-haiku-5.5`, `gpt-5.6-luna`, and `qwen/qwen3.8-27b`. A lower-scoring
preferred generator never displaces a higher-scoring question. Remaining ties use
a reproducible per-document random choice with seed `42`. Missing scores are
excluded and recorded; an entirely unscored document has no winner. The policy is
configured through `candidate_selection.seed` and
`candidate_selection.preferred_generators`, with CLI overrides through
`--candidate-mode` and `--selection-seed`.

For the pinned inputs, the selection contains **638 questions**: 197 Chemistry,
194 EUR-Lex, and 247 UN, with **2,809 eligible query/setting pairs**. The original
question languages remain English, German, Spanish, French, or Chinese according
to the selected question; selection does not balance languages. The selection
audit retains candidate IDs, scores, generators, languages, exclusions, tie pools,
and the chosen winner. Original question IDs, text, and provenance are preserved.
The selection directory also retains `input_queries.parquet`, `input_qas.jsonl`,
and `input_source_qrels.jsonl`, including rejected candidates and their original
grader/provenance fields, for analysis without re-downloading the QA exports.

Document retrieval ranks language-specific source documents by the maximum score
of their constituent chunks. Repeated hits from the same document occupy one
rank; the supporting chunk remains available in the detailed result. Relevance
and metrics use the same document unit, with the same selected question cohort and
document pools for the original dense, translated dense, and HyDE runs. Selection
and retrieval units are independent configuration choices: the new question
selection can also be used with chunk retrieval, and document retrieval can use
the existing `all` or `best` candidate modes.
Use `--retrieval-unit document` to override the retrieval unit from the CLI.
Document relevance uses known source associations, with canonical legal language
variants and directly accepted chemistry translation pairs; exact answer/evidence
spans are not required. Unavailable target-language versions still exclude the
affected query/setting. MTEB task names have a `_Document` suffix, and comparison
reports and CSVs explicitly label the retrieval unit.

The experiment explicitly selects English, German, Spanish, French, and Chinese
as separate translation and HyDE output languages, using the existing
`gpt-6-luna` generation configuration. These output languages do not replace the
original query-language metadata or change the document pool. Translations use
the query encoder adapter; HyDE passages use the document adapter. Same-language
translation reuses the original text without an API call, while HyDE still
generates a hypothetical passage. Each generation artifact is shared by all
eight embedding models. Remove a baseline from `baselines` or use repeated
`--baseline` arguments to choose a subset; disabled generation methods require no
credentials and make no calls.

The selected-document configuration allows up to **8,192 completion tokens** for
each new translation or HyDE request, including reasoning tokens. It explicitly
reuses successful requests from the earlier 2,048-token limit through
`generation_cache_reuse.translation_max_completion_tokens: [2048]` and
`generation_cache_reuse.hyde_max_completion_tokens: [2048]`. Reuse requires the
same endpoint, model, prompt, schema, and other request options. The selected
policy and new limit give generation artifacts distinct identities; their records
retain the original request keys and actual request parameters. Failed earlier
requests require `--retry-failed`, and their usage and costs remain in each
query's accounting through references to the original audits. Physical API
attempts are stored once, and invocation accounting includes only new calls.

This reuse policy is opt-in elsewhere. Set either list to `[]` to disable it,
or use repeated `--reuse-translation-token-limit 2048` and
`--reuse-hyde-token-limit 2048` CLI options. `--no-generation-cache-reuse` disables
both policies. Corpus and document embeddings remain reusable when the token
limit changes; generation still only runs through an explicit stage command.

Validation and planning are offline:

```bash
uv run clir-benchmark --config configs/selected-document.yaml validate
```

Live generation and Fir submission remain separate explicit run actions; the
configuration does not launch them. Future Fir execution also needs its own API
credential/connectivity setup. No API secrets belong in the configuration, saved
reports, or synchronized campaign directory.

For scheduling, `clir_benchmark.cluster.write_plan` selects a document graph when
`retrieval_unit` is `document`: prepare the selected relevance artifacts, generate
each enabled method once per corpus/output language, encode queries once per
model/corpus, then perform CPU retrieval, evaluation, and matching comparisons.
Each model/corpus must have an explicit `document_embedding_dependencies` entry:
an existing Slurm embedding job ID, or `None` to check the completed compatible
cache. The planner checks manifests and file presence without loading models or
vectors. The scorer verifies the cache again before retrieval. Existing document
jobs are recorded as external dependencies and are never resubmitted by this
graph; completed dependencies are verified through accounting before submission.

The plan always separates GPU query encoding from CPU scoring and never rebuilds
the corpus or schedules BM25 for this experiment. `generation_resources` controls
the API stages independently of `prepare_resources`, model resources, and
`score_resources`; each defaults to one CPU. Keep the same artifact root and exact
embedding runtime/model/version identity as the reused vectors. On Fir this means
CUDA, float32, batch size 32, query batch size 32, and corpus block size 16384.
Changing resource allocations such as GPU slices does not change embedding
identity, but the hardware is retained in job journals for timing analysis.
Before a future live launch, check a conservative memory bound for the generated
HyDE passage lengths; the earlier document-embedding probes do not validate every
possible generated input length.

Evaluation writes per-query metrics, complete rankings and source references,
selection and configuration audits, token usage, configured-price cost estimates,
failed/retried generation attempts, and MTEB-compatible metrics. Comparisons use
matching query/setting cohorts and retain original generation costs when reused.
Unknown prices or measurements remain unknown; component timings are not claimed
to be measured online end-to-end latency. Retain and synchronize the entire
shared artifact root together with the new campaign's configuration, scripts,
submission records, and stage journals.
Within one scoring process, unchanged artifact hashes are reused after checking
file identity, size, and nanosecond modification/change times. This avoids
re-reading the full shared corpus and vectors for every comparison export.

### HyDE: hypothetical document embeddings

Enable **`hyde-dense`** with `--baseline hyde-dense` or include it in the YAML
`baselines` list. Omit it to disable it. The shipped default stays `[dense]`;
disabled HyDE requires no credentials, API calls, or model loading. This baseline
generates one hypothetical passage per eligible query and output language, encodes
the passage with the selected retrieval model's **document adapter**, and searches
the existing real-document vectors. Document prefixes, normalization, and input
limits are exactly those used for corpus documents. Passages remain whole inputs,
subject to the encoder's normal truncation, with their own truncation audit.
This follows the document-to-document retrieval approach in the
[HyDE paper](https://aclanthology.org/2023.acl-long.99.pdf), using one passage per
query/language in this experiment. It does not average the original query into
the passage vector, combine output languages, or run BM25/hybrid HyDE variants.

The supplied system prompts are packaged unchanged as
[`hyde_chemistry.txt`](src/clir_benchmark/prompts/hyde_chemistry.txt) and
[`hyde_law.txt`](src/clir_benchmark/prompts/hyde_law.txt), with the shared
[`hyde_query.txt`](src/clir_benchmark/prompts/hyde_query.txt) template. EUR-Lex and
UN use the law prompt with their respective `collection` value. The request
contains only the collection, original query, source language, and output language;
it never receives answers, supporting passages, retrieved documents, or tools.
Generation is direct in the requested language, including when source and output
languages match. There is no same-language identity shortcut or translation step.

Output languages are independent of document-pool languages. Resolve them from
repeated `--hyde-language` overrides, then `hyde.output_languages`, then
`target_languages`, then discovered corpus languages. Explicit output languages
can be any valid language tag, including a language absent from the corpus.
Each language produces a separate run on the original eligible query IDs and
ready settings, with the same document pools and qrels as the control.

Set the independent `hyde.endpoint`, `hyde.model`, and USD token prices in
`configs/benchmark.yaml` before live generation. Endpoint/model remain unset by
default; they do not inherit translation's choices. The endpoint uses the same
Chat Completions protocol and `response_format`/`request_options` controls as
translation. Credentials come from `HYDE_API_KEY` or the chosen `hyde.api_key_env`;
use `api_key_env: null` for an unauthenticated local endpoint.

After corpus/relevance preparation, generate and retrieve a French variant:

```bash
# Only generate-hyde makes HyDE generation API calls.
uv run clir-benchmark generate-hyde --corpus chemistry --hyde-language fr
uv run clir-benchmark embed --corpus chemistry --model bge-m3 --hyde-language fr
uv run clir-benchmark retrieve --corpus chemistry --model bge-m3 --baseline hyde-dense --hyde-language fr
uv run clir-benchmark evaluate --corpus chemistry --model bge-m3 --baseline hyde-dense --hyde-language fr
```

`embed --kind query --hyde-language fr` builds only hypothetical-passage vectors;
the default `--kind both` also builds or reuses corpus vectors. Omitting both
language selectors from `embed` continues to encode original queries, even if
HyDE baselines are configured. Repeat `--hyde-language` to embed multiple variants.
Translation and HyDE selectors cannot be combined within one embedding invocation.
For generation, retrieval, evaluation, and comparison, omitted HyDE language
flags use the configuration/default language resolution described above.

To compare with both controls, first prepare their runs explicitly:

```bash
uv run clir-benchmark embed --corpus chemistry --model bge-m3
uv run clir-benchmark retrieve --corpus chemistry --model bge-m3 --baseline dense
uv run clir-benchmark translate --corpus chemistry --translation-language fr
uv run clir-benchmark embed --corpus chemistry --model bge-m3 --kind query --translation-language fr
uv run clir-benchmark retrieve --corpus chemistry --model bge-m3 --baseline translate-dense --translation-language fr
uv run clir-benchmark compare-hyde --corpus chemistry --model bge-m3 --hyde-language fr --control dense --control translate-dense
```

`compare-hyde` defaults to the `dense` control. The optional `translate-dense`
control uses the same language and retrieval model as HyDE, and requires that
translation variant to be prepared within the existing translation language set.
Comparison only evaluates existing runs; it never generates, embeds, or retrieves.
Reports under `artifacts/comparisons` include per-query JSON and per-setting CSV
with absolute retrieval-metric deltas, generation-cost deltas, and timing-component
deltas. All differences are **HyDE minus the selected control**. For translation
controls, translation cost and time are subtracted, rather than treating all HyDE
generation overhead as additional. Missing usage, prices, or timings remain `null`.
Costs cover generation APIs only; local embedding and retrieval compute are unpriced.
Generation duration plus amortized passage/query encoding and retrieval timings
are offline component totals, not measured online end-to-end latency.

Hypothetical passages and their vectors have separate artifact namespaces from
translations, original queries, and corpus documents. The shared request runner
preserves translation's existing request keys and artifact identities. HyDE request
keys include collection, query identity/text, source/output languages, prompts,
endpoint, model, and generation options. Cached passages are reusable across
retrieval models; repricing reuses reported usage without generating again.

HyDE strictly requires one nonempty `hypothetical_document` JSON string. Duplicate
or extra keys, refusals, truncation, and invalid output stop the stage without
substituting the original query. Resume failed/interrupted requests explicitly
with `generate-hyde --retry-failed`; all prior attempts remain in accounting.
Sentence count and language quality follow the prompts, without heuristic rewriting.

Each invocation writes an audit under `artifacts/hyde_invocations`, including
zero-new-work cache hits and failed/interrupted attempts. Passage manifests retain
the original generation totals and the work performed when that artifact was built.
Summaries count a request once per output language: do not add reused costs across
retrieval models, settings, or comparison controls.

### ADORE: iterative retrieval with relevance feedback

Enable **`adore-bm25`**, **`adore-dense`**, or **`adore-hybrid`** through the
`baselines` configuration or repeated `--baseline` flags. Omit them to disable
ADORE; the shipped default remains `[dense]`. Disabled ADORE requires no endpoint,
credentials, generation calls, or additional model loads. Each mode uses the
same corpus, eligible queries, relevance judgments, and retrieval settings as
its corresponding untranslated control.

This is a CLIR adaptation of
[ADORE](https://arxiv.org/abs/2606.13905). The loop generates five pseudo-passages
by default, retrieves with the original query plus those passages, grades newly
seen top-10 chunks from 0 to 3 against the **original question**, and feeds the
accumulated graded chunks into the next expansion. Only actual retrieved text is
used as feedback; gold answers, evidence annotations, and relevance labels are
never sent to the LLM. The LLM's grades guide retrieval and do not replace qrels.
Expansion and assessment use the same explicitly configured model.

**Every expansion stays in the original `question_language`**, including when
the retrieved chunks are in other languages. Prompts require feedback vocabulary
to be expressed in the query language. Structured outputs must declare that exact
language tag; mismatches and invalid shapes fail the request. This validates the
declared language and prompt contract, not the natural language of every token:
there is no automatic language-identification model. Stored passages and prompts
remain available for auditing. ADORE has no output-language override or translation
stage, and never fuses query languages.

**At most three expansion rounds are allowed, counting the first expansion.**
`adore.max_rounds` defaults to `3` and accepts only `1`, `2`, or `3`.
`--adore-rounds` overrides it for `run-adore`, `retrieve`, `evaluate`, and
`compare-adore`; use the same value when accessing a saved variant. Smaller caps
provide one- and two-round comparisons. Early stopping can shorten the loop when
the full feedback window is graded maximally relevant or the top document IDs
are unchanged on two successive comparisons with the previous round. Each run
records the actual rounds and stopping reason.

The returned top 100 come from the **last expanded query**. Earlier rankings are
saved in traces but are not fused or reranked by the LLM. Every round replaces the
previous expansion while preserving the original query. Unlike the paper's
length-weighted query repetition, this adaptation includes the original query
once; the existing BM25 analyzer counts repeated query terms only once. Dense
and hybrid modes apply the retriever's normal **query adapter**, normalization,
and truncation to the expanded query. They reuse the control's document vectors.

Configure `adore.endpoint` (the complete Chat Completions URL), `adore.model`, and
USD token prices before live execution. They remain unset by default and are
independent of translation and HyDE. `adore.passages_per_round` and
`adore.feedback_k` configure expansion count and assessment depth; these choices
participate in artifact identity.

After corpus and relevance preparation, compare ADORE with BM25:

```bash
uv run clir-benchmark index-bm25 --corpus chemistry
uv run clir-benchmark retrieve --corpus chemistry --baseline bm25
# This explicit command makes expansion/assessment API calls and runs retrieval.
uv run clir-benchmark run-adore --corpus chemistry --baseline adore-bm25
uv run clir-benchmark evaluate --corpus chemistry --baseline adore-bm25
uv run clir-benchmark compare-adore --corpus chemistry --baseline adore-bm25
```

For dense retrieval, prepare document embeddings explicitly first. Original-query
embeddings are needed for the control; the ADORE command creates or reuses its own
expanded-query embeddings during the loop:

```bash
uv run clir-benchmark embed --corpus chemistry --model bge-m3
uv run clir-benchmark retrieve --corpus chemistry --baseline dense --model bge-m3
uv run clir-benchmark run-adore --corpus chemistry --baseline adore-dense --model bge-m3
uv run clir-benchmark compare-adore --corpus chemistry --baseline adore-dense --model bge-m3
```

For hybrid, prepare the BM25 index as well and select `hybrid` / `adore-hybrid`.
Repeated baseline/model options select independent experiments. `run-adore` only
executes selected ADORE modes; it never prepares missing corpus/index/document
artifacts. `retrieve --baseline adore-*` only checks and returns an existing run.
`evaluate` and `compare-adore` score saved results without API calls or model loads.
The comparison reports per-query and per-setting metrics and deltas against the
same untranslated retriever, rejecting mismatched cohorts or artifact identities.

Request caches reuse compatible expansions and judgments, including shared first
expansions across settings and retrievers. Later feedback depends on the selected
retriever and document pool. Run identities distinguish all parameters and model
identities. Completed runs preserve original costs/timings; invocation audits
record new work and cache reuse. Invalid, failed, and interrupted requests require
an explicit `run-adore --retry-failed`, retaining previous attempts in accounting.

Costs include expansion and assessment calls, token usage, and configured prices;
missing usage/prices remain `null`. Summaries deduplicate shared request keys;
per-setting costs must not be summed as a bill for reused work. Component timing
totals include all rounds and original cached work. Control timings are
batch-amortized, so component-time deltas are estimates, not measured end-to-end
latency. Local embedding/retrieval compute remains unpriced.

### Qwen3-Reranker-0.6B

Enable a reranked variant by prefixing any existing baseline with `rerank-` in
`baselines` or a repeated `--baseline` option: for example, `rerank-dense`,
`rerank-bm25`, `rerank-hybrid`, `rerank-translate-dense`, `rerank-hyde-dense`, or
`rerank-adore-dense`. All translated and ADORE backends are supported. Omission
disables reranking; the shipped default remains `[dense]`. Original runs remain
available as controls, and neither validation nor scoring loads the reranker.

The model is
[`Qwen/Qwen3-Reranker-0.6B`](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B),
pinned to revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`.
The adapter follows the model card's Transformers scoring recipe: format an
instruction/query/document input with its fixed chat prefix and assistant suffix,
then normalize the final-position **yes/no logits** to obtain a relevance score.
It performs no answer generation. The default instruction is the official English
retrieval instruction; the query and document retain their original text.

Reranking is a separate stage over **saved parent-run candidates**, not a new
full-corpus search. By default, it reranks the parent's first 100 chunks and returns
those candidates in descending reranker-score order, with deterministic tie
handling. `reranker.candidate_k` or `--rerank-candidates N` selects a smaller prefix
from 1 through 100. It never inserts unseen chunks, expands the candidate set, or
fuses languages or retrieval runs. An empty parent ranking stays empty.

With `retrieval_unit: document`, the dense, translated-dense, and HyDE parents
also support reranking. The candidates are the parent's top 100 distinct
document-language versions. Qwen scores the **winning chunk already selected by
the parent** for each document, preserving that chunk and the document ID in the
output. It does not rescore every chunk in the corpus. Document qrels, cohorts,
source-recall metrics, and separately identified MTEB exports remain unchanged.
`configs/selected-document-rerank.yaml` selects only `rerank-dense` for the 638
selected questions; existing embeddings and parent runs must already exist.

Document reranking uses a resumable SQLite cache under `reranking_cache/`, with
one file per original query and scoring configuration. This avoids millions of
small files on the cluster. Concurrent retrievers preserve the first stored
measurement and retain duplicate inference attempts. Each completed run also
stores an immutable `pair_scores.parquet` containing every pair's full input,
score, token audit, timing, and model metadata. Retain the cache with invocation
records to preserve incomplete work and concurrent attempts. Legacy chunk-mode
pair artifacts and identities are unchanged.

All variants score each document against the **original question**, including
translated-query, HyDE, and ADORE parents. Translation language, HyDE language,
and ADORE round settings still identify the separate candidate-generation runs.
The reranker never receives gold answers, evidence spans, or relevance labels.
This lets us measure whether the same cross-language candidates are ordered better
for the original information need.

Install local model dependencies with `uv sync --extra models`. The `reranker`
configuration has independent `device`, `dtype`, `batch_size`, `max_length`, and
`instruction` settings; `--model` continues to select the **parent dense retriever**.
Defaults are device `auto`, float32, eight pairs per batch, and 8,192 total tokens
per pair. The token limit includes the fixed prefix/suffix. Body text is truncated
on the right while preserving the scoring suffix; padding is on the left.
Token counts, truncation, and retained query/document character ranges are audited.
The model's maximum supported limit is 32,768; corpus chunking and qrels do not
change when adjusting this limit.

After preparing the corpus/relevance and the original dense run:

```bash
uv run clir-benchmark embed --corpus chemistry --model bge-m3
uv run clir-benchmark retrieve --corpus chemistry --model bge-m3 --baseline dense
# Only rerank loads and executes Qwen3-Reranker-0.6B.
uv run clir-benchmark rerank --corpus chemistry --model bge-m3 --baseline rerank-dense
uv run clir-benchmark evaluate --corpus chemistry --model bge-m3 --baseline rerank-dense
uv run clir-benchmark compare-rerank --corpus chemistry --model bge-m3 --baseline rerank-dense
```

For BM25, prepare `index-bm25` and the `bm25` run, then select `rerank-bm25` with
no `--model` option. For hybrid, prepare its index, embeddings, and `hybrid` run
before selecting `rerank-hybrid`. For ADORE, run `run-adore` first, then select
the corresponding `rerank-adore-*` variant; use the same `--adore-rounds` value.
For translated and HyDE runs, repeat `--translation-language` or `--hyde-language`
to select independent parent variants. Reranking never runs these parent stages
or makes generation API calls implicitly.

Only selected `rerank-*` modes run under `rerank`. The `retrieve` command with a
reranked baseline only locates a completed artifact; it directs you to `rerank`
when one is missing. `evaluate` and `compare-rerank` read saved outputs. Use the
same candidate limit in all three commands when overriding the configuration.
For example, `--rerank-candidates 20` selects a distinct 20-candidate experiment.

`compare-rerank` reports deltas against the **same candidate prefix in the parent's
original order**. It also retains full-parent metrics so candidate truncation can
be distinguished from reranking. All comparisons use identical query/setting
cohorts and qrels, including queries with no retrieved candidates. The reranker
can improve ordering but cannot recover relevant documents missing from the
selected candidate set.

Run identities include the parent artifacts, candidate count, reranker checkpoint,
instruction, token limit, runtime, and scoring method. Compatible pair scores are
cached across settings and parents, while each result remains separate. Original
timings survive cache reuse and invocation audits distinguish newly performed work.
Reranking latency is measured and batch-amortized per pair; model initialization
is recorded separately. Pipeline component totals retain the parent's generation,
encoding, and retrieval overheads and add reranking time. These component sums
are not measured end-to-end latency. Local compute prices and total monetary
costs remain unknown (`null`); existing parent API-cost accounting is preserved.

The verified Narval chunk campaign uses
`configs/verified-20261124-rerank.yaml`. Its `compact_chunk_rerank_cache: true`
setting checkpoints completed query scores in Parquet under
`reranking_chunk_cache/`. Workers share identical scores across parents and
settings. Every finished ranking also contains its own immutable pair-score file.
The shared checkpoint directory needs filesystem support for cross-node flock.

From the deployed campaign project, run these commands to check the inputs and
submit the jobs:

```bash
bash scripts/submit_verified_rerank.sh check
bash scripts/submit_verified_rerank.sh submit
```

The configuration enables `rerank-bm25`, `rerank-dense` and `rerank-hybrid`.
Select a subset with repeated `--baseline` options on an initial submission.
The campaign records job IDs and result paths under `job_status/`, Slurm logs
under `logs/`, and the matched recall, cost and latency table under `report/`.
The final PDF uses the original report's cross-language direction weighting.

### BM25 and hybrid retrieval

After `prepare-corpus` and `prepare-relevance`, run BM25 without an embedding
model or model downloads:

```bash
uv run clir-benchmark index-bm25 --corpus eurlex
uv run clir-benchmark retrieve --corpus eurlex --baseline bm25
uv run clir-benchmark evaluate --corpus eurlex --baseline bm25
```

`index-bm25` builds a reusable SQLite inverted index over **every** prepared chunk,
including distractors and documents whose QAs were dropped. Indexing needs only
the corpus artifacts and can precede relevance preparation. Posting aggregation
and sorting can spill to disk; the implementation does not construct an in-memory
query-by-corpus score matrix. No new service or optional model dependency is needed.

BM25 defaults to `k1=1.2`, `b=0.75`, with positive IDF
`log(1 + (N - df + 0.5) / (df + 0.5))` and term contribution
`idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avgdl))`.
These parameter defaults and the IDF convention follow
[Lucene's BM25 documentation](https://lucene.apache.org/core/7_4_0/core/org/apache/lucene/search/similarities/BM25Similarity.html).
This implementation uses exact token counts and float64 arithmetic rather than
Lucene's encoded length norms. Statistics are computed over **all chunks in the
setting's target-language pool**, including empty chunks. Mixed settings use
pooled statistics across their target languages. Repeated query terms count once.

The `unicode-words-cjk-v1` analyzer applies NFC, Unicode case folding, then NFC;
groups Unicode letters/numbers and attached combining marks into words; and
uses individual Han and Japanese kana letters as tokens. Other characters act
as separators. It has no stop list, stemmer, tag removal, or query translation.
The analyzer and Unicode database version are recorded. Lexical analysis affects
retrieval only: stored source text, chunk offsets, and exact relevance matching
remain unchanged. This is an untranslated lexical CLIR baseline. Only chunks
with lexical matches are returned, up to 100; zero-overlap queries have empty
rankings and remain in evaluation with zero retrieval metrics.

Hybrid retrieval combines BM25 with **any existing dense checkpoint**, reusing its
cached document/query embeddings:

```bash
# Skip embedding if the selected model's vectors are already cached.
uv run clir-benchmark embed --corpus eurlex --model bge-m3
uv run clir-benchmark retrieve --corpus eurlex --baseline hybrid --model bge-m3
uv run clir-benchmark evaluate --corpus eurlex --baseline hybrid --model bge-m3
```

Prepare the BM25 index first. Hybrid retrieval independently searches the same
language-filtered full corpus with both branches. It takes up to 1,000 candidates
from each, fuses their union with weighted reciprocal rank fusion (RRF), and
returns the top 100. Its score is the sum of
`branch_weight / (rank_constant + one_based_branch_rank)` over branches containing
the chunk; an absent chunk contributes zero. Defaults are equal weights and
`rank_constant=60`, following the
[original RRF formulation](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf).
Raw cosine and BM25 score scales do not enter fusion. Empty BM25 rankings leave
the dense ranking as the sole contributor. Chunk IDs break score ties in each
branch and the fused ranking. Fusion operates on the truncated candidate lists,
not hypothetical ranks below `candidate_k`.

The YAML configuration records these experiment choices:

```yaml
baselines: [dense, bm25, hybrid]
bm25:
  k1: 1.2
  b: 0.75
  analyzer: unicode-words-cjk-v1
hybrid:
  candidate_k: 1000  # Per branch, at least 100.
  rank_constant: 60
  dense_weight: 1.0
  bm25_weight: 1.0
```

The shipped default remains `baselines: [dense]`, preserving existing commands.
Repeated `--baseline` flags override that list. Dense and hybrid run once per
selected `--model`; BM25 runs once per corpus and takes no model argument when
selected alone. BM25 parameters and fusion weights/depth have separate run cache
identities. Changing them does not change chunks, QAs, qrels, or embedding caches;
changing BM25 scores also reuses the lexical index. Evidence and candidate
selection never enter its index key.

For an original-query comparison across multiple dense models, set the top-level
`cache_hybrid_candidates: true` with chunk retrieval. Run `retrieve --baseline bm25`
once per corpus, then `retrieve --baseline dense --model MODEL` and
`retrieve --baseline hybrid --model MODEL` for each selected model. The component
runs save their full `candidate_k` rankings and expose their top 100 for evaluation.
Hybrid reads those saved rankings and records the two measured component search
times plus its measured fusion time, all amortized over the corresponding batches.
The sum estimates serial search latency. With the default value `false`, each
baseline can run its search independently.

The [November 20 transformed-query configuration](configs/verified-20261120-transformed-retrieval.yaml)
uses previously saved generation artifacts. Select `translate-dense`,
`translate-hybrid`, `hyde-dense`, or `hyde-hybrid` with `--baseline`.
Pass one `--translation-language` per translated language and use
`--hyde-language question-language` for the native-language HyDE configuration.
Run query embedding with the same language option before dense retrieval.
BM25 and dense use the same generated text within each hybrid. The cached
hybrid requires the corresponding dense candidates and the `translate-bm25`
or `hyde-bm25` candidates. The Narval launcher schedules those dependencies
and waits for the generation transfer's verified receipt.

Use the same model's original dense or hybrid report as the control. The
campaign opts into `score_generation_refusals: true`. A recorded refusal
preserves its query ID, generation outcome and request accounting, and scores
an empty ranking on the original eligibility and judgments. Its retrieval and
encoding times are unknown because no query was searched or encoded.

Each baseline produces the same Parquet/TREC runs and JSON/CSV metrics in separate
run/report directories, labeled with baseline and dense model (if applicable).
All eligibility and multi-source metrics apply unchanged. BM25 consumes full
query/chunk text and has no truncation audit; hybrid reports the existing
truncation/support-exposure audit explicitly for its **dense component**.

### Dense encoders

The active eight encoders are EmbeddingGemma, BGE-M3, Qwen3-Embedding-0.6B,
Nomic Embed Text v2 MoE, Granite Embedding 278M Multilingual, GTE Multilingual
Base, Snowflake Arctic Embed L v2.0 and multilingual E5 Large Instruct. The
registry also supports the historical LaBSE and SapBERT runs and the MiniLM
smoke test. Each entry pins the checkpoint, dimensions, input limit, pooling
and prefixes. [Model registry](src/clir_benchmark/models.yaml)

Inputs are right-truncated with each model's tokenizer, counting prompts and
special tokens. Benchmark chunks/qrels never change to accommodate an encoder.
Per-input audits record original/encoded token counts and retained character
ranges. Reports show truncation by language and whether qualifying spans and
complete source support survive. Partial Unicode token coverage is conservative.

Default inference uses float32, full dimensions, and L2 normalization. Configure
device and batch sizes in YAML. EmbeddingGemma rejects float16; use float32 or
bfloat16. The Nomic and GTE entries each pin their external implementation revision.

Exact cosine retrieval uses float32 matrix multiplication over disk-backed
document blocks, searching the entire target-language corpus including
distractors. Up to 100 chunks are returned. Ties are resolved by ascending chunk
ID before pruning. Memory scales with scoring block sizes and corpus ID/language
metadata, not a full query-by-corpus score matrix. Manifests record hardware and
library versions; floating-point results can differ across execution environments.

Add a compatible model through a `model_registry` YAML file containing its alias,
`repo_id`, commit `revision`, `dimension`, `max_length`, `pooling`, and optional
prefix/backend fields. Entries merge with the packaged registry. Different
inference APIs can implement the `Encoder` protocol and supply a factory to `embed`.

## Settings, metrics, and artifacts

Corpora are evaluated separately. Empty language lists discover corpus coverage;
explicit lists select experiment languages without deleting stored documents.
Pairwise settings search one target language, including monolingual controls.
Mixed settings search all configured target languages; different indispensable
sources may be supported in different languages.

Report nDCG@10, MRR@10, and Recall/Hit/SourceRecall/AllSourceSuccess at
1, 5, 10, 20, and 100. SourceRecall measures the fraction of indispensable sources
covered by retrieved relevant chunks. AllSourceSuccess is 1 only when all are
covered. Overlapping positives count separately in chunk recall. Source coverage
prevents repeated hits from one article from counting as complete multi-article
success. Unassociated documents are not independently judged semantic negatives.

Reports contain per-query scores, per-setting eligibility/drop counts, generator,
persona, and source-count breakdowns. Macro scores average nonempty settings
equally within each corpus/regime. Monolingual, cross-language, and mixed scores
are never combined. Empty/blocked settings retain counts/status without scores.

| Directory | Contents |
| --- | --- |
| `corpus/<corpus>/<input hash>/` | Sources/chunks Parquet, indexed SQLite lookup, original chemistry pair rows, manifest |
| `relevance/<corpus>/<config hash>/` | Selected queries, selection audit, eligibility reasons, qrels/matches Parquet, standard qrels TSV, settings/manifest |
| `translation_requests/` | Resumable request/response and attempt audits, shared across retrieval models |
| `translations/<corpus>/<language>/<hash>/` | Translated query Parquet, exact prompts/configuration, usage/cost/latency manifest |
| `hyde_requests/` | Resumable HyDE request/response and attempt audits |
| `hyde_invocations/` | Actual new generation work and cache reuse for each invocation |
| `hyde/<corpus>/<language>/<hash>/` | Hypothetical passages Parquet, prompts/configuration, usage/cost/latency manifest |
| `embeddings/hyde/<cache key>/` | Hypothetical-passage vectors keyed by original query IDs, document-adapter audits |
| `adore_requests/` | Resumable expansion/assessment requests and all attempt audits |
| `adore_invocations/` | ADORE invocation work, cache reuse, and failure accounting |
| `adore_searches/<hash>/` | Cached rankings and original search timings per expansion and document pool |
| `embeddings/adore/<hash>/` | Expanded-query vectors and query-adapter truncation audits |
| `reranking_pairs/<hash>/` | Reusable Qwen3 pair scores, original batch timings, and token/character audits |
| `reranking_invocations/` | New reranking work, model initialization time, and score reuse per invocation |
| `embeddings/<kind>/<cache key>/` | Float32 `vectors.npy`, ordered IDs/truncation audits Parquet, manifest |
| `lexical/<corpus>/<index hash>/` | SQLite postings, exact lengths and language/term statistics, analyzer manifest |
| `runs/<corpus>/<run hash>/` | Ranked Parquet/TREC output, timings, manifest; reranked runs also preserve candidate ranks and pair audits |
| `reports/<corpus>/<run hash>/` | JSON report/per-query data, per-query/per-setting CSV, MTEB-style JSON and analysis inventory |
| `reports/<corpus>/<run hash>/analysis/` | Joined ranked documents with exact text, query, language, source offsets, rank, score, and relevance |
| `input_snapshots/` | Shared immutable copies of local raw inputs and subset provenance |
| `mteb/<model>/<revision>/experiments/<baseline and run hash>/` | MTEB-style custom-task metrics, isolated by all run parameters |
| `smoke_invocations/` | Execution journal with every selected baseline, stage outcome, cache reuse, runtime environment, and result paths |
| `comparisons/<corpus>/<hash>/` | Matched translation, HyDE, ADORE, or reranking/control metric deltas, costs and timing components in JSON/CSV |

Every `evaluate` call exports `mteb.json` beside its detailed report and into the
model/revision hierarchy above. This follows the
[MTEB TaskResult layout](https://github.com/embeddings-benchmark/mteb/blob/main/mteb/results/task_result.py):
`task_name`, effective `dataset_revision`, and `scores.test` containing one record
per retrieval setting with `hf_subset`, `languages`, `main_score`, `ndcg_at_10`,
`mrr_at_10`, `recall_at_*`, and the benchmark's source-coverage metrics. Scores
remain on the 0–1 scale and `main_score` is nDCG@10. These are custom CLIR tasks;
MTEB itself is not run, so `mteb_version`, total evaluation time, and emissions
remain `null`. No incompatible scores or language variants overwrite each other.

**Retain the entire output directory for analysis.** Each report's
`analysis_manifest.json` inventories its dependencies with relative paths and
SHA-256 checksums: source/query/evidence snapshots, qrels and eligibility,
embeddings and truncation audits, ranked documents, exact generation prompts and
raw responses, all failed/retried attempts, reranker candidate scores, and original
cost/timing records. `evaluation_configs/` preserves resolved configurations for
each scoring/export invocation. Shared artifacts are stored once; references do
not imply additional cost. Cached reports receive missing analysis exports on an
offline `evaluate` call, without rerunning retrieval, inference, or generation.

Completed stages publish immutable directories only after completion; individual
translation request audits are updated as attempts finish. Compatible completed
stages are reused; changed settings produce new artifacts. Corrupt artifacts
must be explicitly removed before rebuilding. Document cache keys use the
content-based corpus fingerprint; query keys use selected IDs, languages, and
question text. Evidence and qrels are excluded. Encoder settings, model revisions,
prefixes, and dependency versions participate in cache identity.

Relevance schema version 2 preserves native alignment fields in `queries.parquet`
and span provenance in `matches.parquet`. Its cache key is separate from older
relevance artifacts; corpus and embedding cache identities remain unchanged.

Manifests record revision pins, configuration hashes, token accounting, execution
device/precision, versions, and timings. No train/dev/test split or fine-tuning is
introduced; upstream `train` is a storage convention. User-facing answer generation,
model fine-tuning, and additional QA quality filtering are excluded. Reranking is
available only through the explicitly selected Qwen3 stage described above.

## Tests

```bash
uv run --extra test pytest -q
uv run --extra test ruff check src tests
uv run --extra test ruff format --check src tests
# Optional: downloads only the pinned public tokenizer, no model weights.
uv run --extra test pytest -q -m integration
```

Offline tests cover exact slicing, selection, literal matching, multilingual and
multi-source eligibility, chemistry provenance/pairs, full-corpus search,
deterministic ranking, metrics, caches, truncation, and the CLI. Real model quality
and performance require later explicit benchmark runs.
BM25 tests compare against independent brute-force scores, including filtered and
mixed language pools; hybrid tests check RRF scores, candidate depth, empty
branches, cache independence, and end-to-end synthetic runs without model loads.
ADORE tests cover same-language expansion contracts, the three-round ceiling,
adaptive stopping, final-round rankings, shared artifact reuse, matched control
comparisons, and accounting for cached, failed, and retried calls. They use fake
generation clients and encoders; they do not measure live retrieval quality.
Reranker tests use synthetic logits, tokenizers, and candidate runs to verify the
yes/no scoring contract, suffix-preserving truncation, candidate membership,
independent modes, cache reuse, timing accounting, and matched control metrics.
