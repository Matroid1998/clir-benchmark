from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlsplit

import yaml

from .errors import ValidationError
from .fingerprints import cached_file_digest
from .util import digest, file_digest

BGE_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
RETRIEVAL_BASELINES = (
    "dense",
    "bm25",
    "hybrid",
    "translate-dense",
    "translate-bm25",
    "translate-hybrid",
    "hyde-dense",
    "hyde-bm25",
    "hyde-hybrid",
    "adore-bm25",
    "adore-dense",
    "adore-hybrid",
)
RERANK_BASELINES = tuple(
    f"rerank-{baseline}"
    for baseline in RETRIEVAL_BASELINES
    if baseline not in {"hyde-bm25", "hyde-hybrid"}
)
BASELINES = RETRIEVAL_BASELINES + RERANK_BASELINES
CANDIDATE_MODES = ("best", "all", "best-per-document")
QUESTION_LANGUAGE = "question-language"
DOCUMENT_BASELINES = (
    "dense",
    "translate-dense",
    "hyde-dense",
    "rerank-dense",
    "rerank-translate-dense",
    "rerank-hyde-dense",
)

VERIFIED_OVERLAP_POLICY = "verified-multilingual-positive-character-overlap-v1"
DEDUPLICATION_RULES = ("whole-document", "language-abstract", "language-text")
DEDUPLICATION_LOOKUPS = {
    "whole-document": "duplicate_documents",
    "language-abstract": "duplicate_abstracts",
}

QWEN3_RERANKER_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"


def pinned(revision: str, label: str) -> None:
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValidationError(
            f"{label}: revision must be a full 40-character commit SHA, not a branch/tag"
        )


def language_tag(value: str, label: str = "language") -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]+)*", value):
        raise ValidationError(f"{label}: expected a language tag such as en, fr, or zh-Hans")
    return value


@dataclass(frozen=True)
class SourceSpec:
    repo_id: str
    revision: str
    local_dir: str | None = None

    def __post_init__(self) -> None:
        pinned(self.revision, f"dataset {self.repo_id}")
        if not isinstance(self.repo_id, str) or not self.repo_id:
            raise ValidationError("Dataset repo_id must be a nonempty string")

    def identity(self, configurations: tuple[str, ...] | None = None) -> dict:
        value = asdict(self)
        if self.local_dir:
            root = Path(self.local_dir)
            if not root.is_dir():
                raise ValidationError(f"Local dataset directory does not exist: {root}")
            shards = (
                root.rglob("*.parquet")
                if configurations is None
                else (p for name in configurations for p in root.glob(f"data/{name}/*.parquet"))
            )
            value["files"] = {
                str(p.relative_to(root)): cached_file_digest(p) for p in sorted(shards)
            }
        return value


@dataclass(frozen=True)
class DatasetSpec:
    qa: SourceSpec
    corpus: SourceSpec
    corpus_format: str = "legacy"

    def __post_init__(self) -> None:
        if self.corpus_format not in ("legacy", "verified-multilingual-v1"):
            raise ValidationError(f"Unknown corpus_format: {self.corpus_format}")


@dataclass(frozen=True)
class ChunkingConfig:
    tokenizer_id: str = "BAAI/bge-m3"
    revision: str = BGE_REVISION
    max_tokens: int = 512
    overlap_tokens: int = 64
    boundary_policy: str = "source-token-windows-v1"
    special_tokens: str = "included"

    def __post_init__(self) -> None:
        pinned(self.revision, "chunking tokenizer")
        if self.tokenizer_id != "BAAI/bge-m3":
            raise ValidationError("Benchmark chunking requires BAAI/bge-m3")
        if not 2 < self.max_tokens <= 512 or not 0 <= self.overlap_tokens < self.max_tokens - 2:
            raise ValidationError(
                "Chunking requires 2 < max_tokens <= 512 and overlap < content budget"
            )
        if self.boundary_policy != "source-token-windows-v1" or self.special_tokens != "included":
            raise ValidationError("Unsupported boundary policy or special-token accounting")


@dataclass(frozen=True)
class SharedSentenceConfig:
    models: tuple[str, ...]
    icu_version: str
    boundary_policy: str = "shared-sentences-v1"
    max_words: int = 200
    # None uses each encoder's native document limit with no additional shared cap.
    max_tokens: int | None = 512
    overlap_words: int = 64

    def __post_init__(self) -> None:
        if (
            not isinstance(self.models, (tuple, list))
            or not self.models
            or not all(isinstance(m, str) and m for m in self.models)
            or len(set(self.models)) != len(self.models)
        ):
            raise ValidationError("Shared chunking requires distinct tokenizer model aliases")
        object.__setattr__(self, "models", tuple(sorted(self.models)))
        if not isinstance(self.icu_version, str) or not self.icu_version:
            raise ValidationError("Shared chunking requires an explicit ICU version")
        if (
            any(type(n) is not int for n in (self.max_words, self.overlap_words))
            or self.max_words < 1
            or (
                self.max_tokens is not None
                and (type(self.max_tokens) is not int or self.max_tokens < 2)
            )
            or not 0 <= self.overlap_words < self.max_words
        ):
            raise ValidationError("Invalid shared chunk word, token or overlap limit")


@dataclass(frozen=True)
class RuntimeConfig:
    device: str = "auto"
    dtype: str = "float32"
    batch_size: int = 32
    query_batch_size: int = 16
    corpus_block_size: int = 8192

    def __post_init__(self) -> None:
        if self.dtype not in {"float32", "bfloat16", "float16"}:
            raise ValidationError("runtime.dtype must be float32, bfloat16, or float16")
        if min(self.batch_size, self.query_batch_size, self.corpus_block_size) < 1:
            raise ValidationError("Runtime batch/block sizes must be positive")


@dataclass(frozen=True)
class BM25Config:
    k1: float = 1.2
    b: float = 0.75
    analyzer: str = "unicode-words-cjk-v1"

    def __post_init__(self) -> None:
        for name, value in (("k1", self.k1), ("b", self.b)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValidationError(f"bm25.{name} must be a finite number")
        if self.k1 < 0 or not 0 <= self.b <= 1:
            raise ValidationError("BM25 requires k1 >= 0 and 0 <= b <= 1")
        if self.analyzer != "unicode-words-cjk-v1":
            raise ValidationError("Unsupported BM25 analyzer; use unicode-words-cjk-v1")


@dataclass(frozen=True)
class HybridConfig:
    candidate_k: int = 1000
    rank_constant: int = 60
    dense_weight: float = 1.0
    bm25_weight: float = 1.0

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("candidate_k", self.candidate_k, 100),
            ("rank_constant", self.rank_constant, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValidationError(f"hybrid.{name} must be an integer >= {minimum}")
        for name, value in (("dense_weight", self.dense_weight), ("bm25_weight", self.bm25_weight)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValidationError(f"hybrid.{name} must be a positive finite number")


@dataclass(frozen=True)
class GenerationConfig:
    section: ClassVar[str] = "generation"
    model: str | None = None
    endpoint: str | None = None
    api_key_env: str | None = None
    response_format: str = "json_schema"
    request_options: dict = field(default_factory=dict)
    timeout_seconds: float = 120
    input_usd_per_million: float | None = None
    cached_input_usd_per_million: float | None = None
    output_usd_per_million: float | None = None

    def __post_init__(self) -> None:
        if self.model is not None and (not isinstance(self.model, str) or not self.model.strip()):
            raise ValidationError(f"{self.section}.model must be a nonempty model ID or null")
        if self.endpoint is not None:
            if not isinstance(self.endpoint, str):
                raise ValidationError(f"{self.section}.endpoint must be a URL or null")
            try:
                url = urlsplit(self.endpoint)
            except ValueError as exc:
                raise ValidationError(
                    f"{self.section}.endpoint must be a valid HTTP(S) URL"
                ) from exc
            if (
                url.scheme not in {"https", "http"}
                or not url.hostname
                or url.username
                or url.password
                or url.query
                or url.fragment
            ):
                raise ValidationError(
                    f"{self.section}.endpoint must be an HTTP(S) URL without credentials, query, or fragment"
                )
        if self.api_key_env is not None and (
            not isinstance(self.api_key_env, str)
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env)
        ):
            raise ValidationError(
                f"{self.section}.api_key_env must be an environment variable name or null"
            )
        if self.response_format not in {"json_schema", "json_object", "text"}:
            raise ValidationError(
                f"{self.section}.response_format must be json_schema, json_object, or text"
            )
        allowed = {
            "temperature",
            "top_p",
            "seed",
            "max_completion_tokens",
            "max_tokens",
            "reasoning_effort",
            "provider",
            "usage",
        }
        if not isinstance(self.request_options, dict) or self.request_options.keys() - allowed:
            raise ValidationError(f"{self.section}.request_options allows only {sorted(allowed)}")
        try:
            digest(self.request_options)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                f"{self.section}.request_options must contain finite JSON values"
            ) from exc
        for name in (
            "timeout_seconds",
            "input_usd_per_million",
            "cached_input_usd_per_million",
            "output_usd_per_million",
        ):
            value = getattr(self, name)
            if value is None and name != "timeout_seconds":
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
                or (name == "timeout_seconds" and value == 0)
            ):
                raise ValidationError(
                    f"{self.section}.{name} must be a finite nonnegative number (timeout > 0)"
                )


@dataclass(frozen=True)
class TranslationConfig(GenerationConfig):
    section: ClassVar[str] = "translation"
    api_key_env: str | None = "TRANSLATION_API_KEY"


@dataclass(frozen=True)
class HyDEConfig(GenerationConfig):
    section: ClassVar[str] = "hyde"
    api_key_env: str | None = "HYDE_API_KEY"
    output_languages: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.output_languages, (list, tuple)):
            raise ValidationError("hyde.output_languages must be a list of language tags")
        for language in self.output_languages:
            language_tag(language, "HyDE output language")
        if len(set(self.output_languages)) != len(self.output_languages):
            raise ValidationError("hyde.output_languages cannot contain duplicates")
        object.__setattr__(self, "output_languages", tuple(self.output_languages))


@dataclass(frozen=True)
class QueryGenerationConfig:
    input_mode: str = "prepared-relevance"
    corpus_languages: dict[str, tuple[str, ...]] = field(default_factory=dict)
    models: dict[str, GenerationConfig] = field(default_factory=dict)
    model_by_language: dict[str, str] = field(default_factory=dict)
    hyde_language_policy: str = "configured"
    record_refusals: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.record_refusals, bool):
            raise ValidationError("query_generation.record_refusals must be a boolean")
        if self.input_mode not in ("prepared-relevance", "verified-qas"):
            raise ValidationError(
                "query_generation.input_mode must be prepared-relevance or verified-qas"
            )
        if self.hyde_language_policy not in ("configured", QUESTION_LANGUAGE):
            raise ValidationError(
                "query_generation.hyde_language_policy must be configured or question-language"
            )
        if not isinstance(self.corpus_languages, dict):
            raise ValidationError("query_generation.corpus_languages must be a mapping")
        languages = {}
        for corpus, values in self.corpus_languages.items():
            if not isinstance(values, (list, tuple)) or not values:
                raise ValidationError(f"{corpus}: expected a nonempty list of corpus languages")
            tags = tuple(language_tag(value, f"{corpus} corpus language") for value in values)
            if len({tag.casefold() for tag in tags}) != len(tags):
                raise ValidationError(f"{corpus}: duplicate corpus languages")
            languages[corpus] = tags
        object.__setattr__(self, "corpus_languages", languages)
        if not isinstance(self.models, dict) or not isinstance(self.model_by_language, dict):
            raise ValidationError("query_generation.models and model_by_language must be mappings")
        object.__setattr__(
            self,
            "models",
            {
                name: route if isinstance(route, GenerationConfig) else GenerationConfig(**route)
                for name, route in self.models.items()
            },
        )
        for language, model in self.model_by_language.items():
            language_tag(language, "output language for generation model")
            if not isinstance(model, str) or model not in self.models:
                raise ValidationError(f"No configured generation model {model!r} for {language}")


@dataclass(frozen=True)
class ADOREConfig(GenerationConfig):
    section: ClassVar[str] = "adore"
    api_key_env: str | None = "ADORE_API_KEY"
    max_rounds: int = 3
    passages_per_round: int = 5
    feedback_k: int = 10

    def __post_init__(self) -> None:
        super().__post_init__()
        for name, maximum in (("max_rounds", 3), ("passages_per_round", None), ("feedback_k", 100)):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
                or (maximum is not None and value > maximum)
            ):
                bounds = f"between 1 and {maximum}" if maximum is not None else ">= 1"
                raise ValidationError(f"adore.{name} must be an integer {bounds}")


@dataclass(frozen=True)
class RerankerConfig:
    repo_id: str = "Qwen/Qwen3-Reranker-0.6B"
    revision: str = QWEN3_RERANKER_REVISION
    candidate_k: int = 100
    max_length: int = 8192
    batch_size: int = 8
    device: str = "auto"
    dtype: str = "float32"
    instruction: str = "Given a web search query, retrieve relevant passages that answer the query"

    def __post_init__(self) -> None:
        if self.repo_id != "Qwen/Qwen3-Reranker-0.6B":
            raise ValidationError("reranker.repo_id must be Qwen/Qwen3-Reranker-0.6B")
        pinned(self.revision, "reranker")
        for name, minimum, maximum in (
            ("candidate_k", 1, 100),
            ("max_length", 128, 32768),
            ("batch_size", 1, None),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < minimum
                or (maximum is not None and value > maximum)
            ):
                bounds = f"between {minimum} and {maximum}" if maximum else f">= {minimum}"
                raise ValidationError(f"reranker.{name} must be an integer {bounds}")
        if self.dtype not in {"float32", "bfloat16", "float16"}:
            raise ValidationError("reranker.dtype must be float32, bfloat16, or float16")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValidationError("reranker.device must be a nonempty device name")
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise ValidationError("reranker.instruction must be nonempty")


@dataclass(frozen=True)
class CandidateSelectionConfig:
    seed: int = 42
    preferred_generators: tuple[str, ...] = (
        "anthropic/claude-haiku-5.5",
        "gpt-5.6-luna",
        "qwen/qwen3.8-27b",
    )

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValidationError("candidate_selection.seed must be an integer")
        values = self.preferred_generators
        if not isinstance(values, (list, tuple)) or any(
            not isinstance(value, str) or not value.strip() for value in values
        ):
            raise ValidationError(
                "candidate_selection.preferred_generators must be a list of model IDs"
            )
        if len(set(values)) != len(values):
            raise ValidationError(
                "candidate_selection.preferred_generators cannot contain duplicates"
            )
        # Preference is an unordered tier, not a priority list.
        object.__setattr__(self, "preferred_generators", tuple(sorted(values)))


@dataclass(frozen=True)
class GenerationCacheReuseConfig:
    """Explicit prior completion limits whose finished outputs may be reused."""

    translation_max_completion_tokens: tuple[int, ...] = ()
    hyde_max_completion_tokens: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        for name in ("translation_max_completion_tokens", "hyde_max_completion_tokens"):
            values = getattr(self, name)
            if not isinstance(values, (tuple, list)) or any(
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
                for value in values
            ):
                raise ValidationError(
                    f"generation_cache_reuse.{name} must be a list of positive integers"
                )
            if len(set(values)) != len(values):
                raise ValidationError(f"generation_cache_reuse.{name} cannot contain duplicates")
            object.__setattr__(self, name, tuple(values))


@dataclass(frozen=True)
class Config:
    output_dir: Path
    datasets: dict[str, DatasetSpec]
    chunking: ChunkingConfig | SharedSentenceConfig = field(default_factory=ChunkingConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    candidate_mode: str = "best"
    candidate_selection: CandidateSelectionConfig = field(default_factory=CandidateSelectionConfig)
    retrieval_unit: str = "chunk"
    settings: tuple[str, ...] = ("pairwise", "mixed")
    query_languages: tuple[str, ...] = ()
    target_languages: tuple[str, ...] = ()
    models: tuple[str, ...] = ("bge-m3",)
    evidence_file: Path | None = None
    model_registry: Path | None = None
    env_file: Path | None = None
    baselines: tuple[str, ...] = ("dense",)
    bm25: BM25Config = field(default_factory=BM25Config)
    hybrid: HybridConfig = field(default_factory=HybridConfig)
    cache_hybrid_candidates: bool = False
    compact_chunk_rerank_cache: bool = False
    score_generation_refusals: bool = False
    prior_index_campaign: Path | None = None
    deduplication_rules: tuple[str, ...] = ()
    deduplication_additions_config: str | None = None
    read_only_artifact_roots: tuple[Path, ...] = ()
    translation: TranslationConfig = field(default_factory=TranslationConfig)
    hyde: HyDEConfig = field(default_factory=HyDEConfig)
    query_generation: QueryGenerationConfig = field(default_factory=QueryGenerationConfig)
    generation_cache_reuse: GenerationCacheReuseConfig = field(
        default_factory=GenerationCacheReuseConfig
    )
    adore: ADOREConfig = field(default_factory=ADOREConfig)
    reranker: RerankerConfig = field(default_factory=RerankerConfig)
    bm25_workers: int = 1

    def __post_init__(self) -> None:
        if type(self.bm25_workers) is not int or self.bm25_workers < 1:
            raise ValidationError("bm25_workers must be a positive integer")
        rules = self.deduplication_rules
        if not isinstance(rules, (tuple, list)) or any(r not in DEDUPLICATION_RULES for r in rules):
            raise ValidationError(
                f"deduplication_rules must be a list drawn from {DEDUPLICATION_RULES}"
            )
        if len(set(rules)) != len(rules):
            raise ValidationError("deduplication_rules cannot contain duplicates")
        if rules:
            chemistry = self.datasets.get("chemistry")
            if chemistry is None or chemistry.corpus_format != "verified-multilingual-v1":
                raise ValidationError(
                    "Deduplication requires a verified multilingual chemistry corpus"
                )
            if self.deduplication_additions_config not in (None, "corpus_added_family_ipc_c"):
                raise ValidationError("Unknown deduplication_additions_config")
        object.__setattr__(
            self, "deduplication_rules", tuple(r for r in DEDUPLICATION_RULES if r in rules)
        )

    def corpus_deduplication_rules(self, corpus: str) -> tuple[str, ...]:
        return self.deduplication_rules if corpus == "chemistry" else ()

    def corpus_deduplication_identity(self, corpus: str) -> dict:
        rules = self.corpus_deduplication_rules(corpus)
        if not rules:
            return {}
        identity = {"schema": 1, "rules": rules}
        if self.deduplication_additions_config:
            identity["additions_config"] = self.deduplication_additions_config
        return identity

    def corpus_source_identity(self, corpus: str) -> dict:
        data = self.datasets[corpus]
        rules = self.corpus_deduplication_rules(corpus)
        if rules:
            lookups = tuple(DEDUPLICATION_LOOKUPS[r] for r in rules if r in DEDUPLICATION_LOOKUPS)
            return data.corpus.identity(("corpus", *lookups))
        if (
            isinstance(self.chunking, SharedSentenceConfig)
            and data.corpus_format == "verified-multilingual-v1"
        ):
            return data.corpus.identity(
                ("corpus", "annexes") if corpus == "eurlex" else ("corpus",)
            )
        return data.corpus.identity()

    def corpus_key(self, corpus: str) -> str:
        if isinstance(self.chunking, SharedSentenceConfig):
            from .shared_chunks import shared_identity

            policy = shared_identity(self.chunking, self.model_registry)
        else:
            policy = asdict(self.chunking)
        deduplication = self.corpus_deduplication_identity(corpus)
        return digest(
            {
                "schema": 1,
                "corpus": corpus,
                "source": self.corpus_source_identity(corpus),
                **(
                    {"corpus_format": self.datasets[corpus].corpus_format}
                    if self.datasets[corpus].corpus_format != "legacy"
                    else {}
                ),
                "chunking": policy,
                **({"deduplication": deduplication} if deduplication else {}),
            }
        )

    def corpus_dir(self, corpus: str) -> Path:
        return self.output_dir / "corpus" / corpus / self.corpus_key(corpus)

    def relevance_key(self, corpus: str) -> str:
        return digest(
            {
                "schema": 2,
                "corpus_key": self.corpus_key(corpus),
                "qa": self.datasets[corpus].qa.identity(),
                **(
                    {"relevance_basis": VERIFIED_OVERLAP_POLICY}
                    if self.datasets[corpus].corpus_format == "verified-multilingual-v1"
                    and self.retrieval_unit == "chunk"
                    else {}
                ),
                "candidate_mode": self.candidate_mode,
                **(
                    {"candidate_selection": asdict(self.candidate_selection)}
                    if self.candidate_mode == "best-per-document"
                    else {}
                ),
                **(
                    {"retrieval_unit": self.retrieval_unit}
                    if self.retrieval_unit != "chunk"
                    else {}
                ),
                "settings": self.settings,
                "query_languages": self.query_languages,
                "target_languages": self.target_languages,
                "evidence": file_digest(self.evidence_file) if self.evidence_file else None,
            }
        )

    def relevance_dir(self, corpus: str) -> Path:
        return self.output_dir / "relevance" / corpus / self.relevance_key(corpus)


def validate_retrieval_baselines(config: Config, baselines: tuple[str, ...] | None = None) -> None:
    """Check the resolved selection, after any command-line baseline overrides."""
    if config.retrieval_unit not in {"chunk", "document"}:
        raise ValidationError("retrieval_unit must be chunk or document")
    if config.retrieval_unit == "document":
        unsupported = set(config.baselines if baselines is None else baselines) - set(
            DOCUMENT_BASELINES
        )
        if unsupported:
            raise ValidationError(
                "Document retrieval supports only dense, translate-dense, hyde-dense, "
                "and their rerank-* variants; "
                f"unsupported selected baselines: {', '.join(sorted(unsupported))}"
            )


def load_config(path: str | Path, *, deduplication_rules: list[str] | None = None) -> Config:
    path = Path(path).resolve()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValidationError(f"Invalid YAML configuration: {path}") from exc
    if not isinstance(raw, dict) or raw.pop("version", None) != 1:
        raise ValidationError("Configuration must be an object with version: 1")
    raw = dict(raw)

    def resolved(value: str | None) -> Path | None:
        return (path.parent / value).resolve() if value is not None else None

    datasets = {}
    raw_datasets = raw.pop("datasets", {})
    if not isinstance(raw_datasets, dict):
        raise ValidationError("datasets must be a mapping")
    for name, spec in raw_datasets.items():
        if name not in {"eurlex", "un", "chemistry"}:
            raise ValidationError(f"Unknown corpus adapter: {name}")
        sources = {}
        if (
            not isinstance(spec, dict)
            or set(spec) - {"qa", "corpus", "corpus_format"}
            or not {"qa", "corpus"} <= spec.keys()
        ):
            raise ValidationError(
                f"{name}: provide qa and corpus sources, optionally corpus_format"
            )
        for kind in ("qa", "corpus"):
            if not isinstance(spec[kind], dict):
                raise ValidationError(f"{name}.{kind}: expected a source specification")
            source = dict(spec[kind])
            pinned(source.get("revision"), f"{name}.{kind}")
            if source.get("local_dir"):
                source["local_dir"] = str(resolved(source["local_dir"]))
            try:
                sources[kind] = SourceSpec(**source)
            except TypeError as exc:
                raise ValidationError(
                    f"{name}.{kind}: invalid source specification: {exc}"
                ) from exc
        datasets[name] = DatasetSpec(**sources, corpus_format=spec.get("corpus_format", "legacy"))
    if not datasets:
        raise ValidationError("At least one dataset is required")
    for name in ("evidence_file", "model_registry", "env_file", "prior_index_campaign"):
        if name in raw:
            raw[name] = resolved(raw[name])
    raw["output_dir"] = resolved(raw.get("output_dir", "artifacts"))
    if "read_only_artifact_roots" in raw:
        roots = raw["read_only_artifact_roots"]
        if not isinstance(roots, list) or any(not isinstance(root, str) for root in roots):
            raise ValidationError("read_only_artifact_roots must be a list of paths")
        raw["read_only_artifact_roots"] = tuple(resolved(root) for root in roots)
    if deduplication_rules is not None:
        if "none" in deduplication_rules and deduplication_rules != ["none"]:
            raise ValidationError("--dedup-rule none must be selected alone")
        raw["deduplication_rules"] = [] if deduplication_rules == ["none"] else deduplication_rules
    for name in (
        "settings",
        "query_languages",
        "target_languages",
        "models",
        "baselines",
        "deduplication_rules",
    ):
        if name in raw:
            if not isinstance(raw[name], list):
                raise ValidationError(f"{name} must be a list")
            raw[name] = tuple(raw[name])
    try:
        chunk_options = raw.pop("chunking", {})
        if not isinstance(chunk_options, dict):
            raise ValidationError("chunking must be a mapping")
        chunk_type = (
            SharedSentenceConfig
            if chunk_options.get("boundary_policy") == "shared-sentences-v1"
            else ChunkingConfig
        )
        config = Config(
            datasets=datasets,
            chunking=chunk_type(**chunk_options),
            runtime=RuntimeConfig(**raw.pop("runtime", {})),
            candidate_selection=CandidateSelectionConfig(**raw.pop("candidate_selection", {})),
            bm25=BM25Config(**raw.pop("bm25", {})),
            hybrid=HybridConfig(**raw.pop("hybrid", {})),
            translation=TranslationConfig(**raw.pop("translation", {})),
            hyde=HyDEConfig(**raw.pop("hyde", {})),
            query_generation=QueryGenerationConfig(**raw.pop("query_generation", {})),
            generation_cache_reuse=GenerationCacheReuseConfig(
                **raw.pop("generation_cache_reuse", {})
            ),
            adore=ADOREConfig(**raw.pop("adore", {})),
            reranker=RerankerConfig(**raw.pop("reranker", {})),
            **raw,
        )
    except (TypeError, KeyError) as exc:
        raise ValidationError(f"Invalid configuration: {exc}") from exc
    if not isinstance(config.cache_hybrid_candidates, bool):
        raise ValidationError("cache_hybrid_candidates must be true or false")
    if not isinstance(config.compact_chunk_rerank_cache, bool):
        raise ValidationError("compact_chunk_rerank_cache must be true or false")
    if not isinstance(config.score_generation_refusals, bool):
        raise ValidationError("score_generation_refusals must be true or false")
    if config.cache_hybrid_candidates and config.retrieval_unit != "chunk":
        raise ValidationError("cache_hybrid_candidates requires chunk retrieval")
    if config.candidate_mode not in CANDIDATE_MODES:
        raise ValidationError("candidate_mode must be best, all, or best-per-document")
    if config.retrieval_unit not in {"chunk", "document"}:
        raise ValidationError("retrieval_unit must be chunk or document")
    if not config.settings or set(config.settings) - {"pairwise", "mixed"}:
        raise ValidationError("settings must contain pairwise and/or mixed")
    for value in (*config.query_languages, *config.target_languages):
        language_tag(value)
    if not config.models or any(not isinstance(name, str) or not name for name in config.models):
        raise ValidationError("models must contain at least one nonempty alias")
    if not config.baselines or any(value not in BASELINES for value in config.baselines):
        raise ValidationError(f"baselines must contain one or more of {BASELINES}")
    if len(set(config.baselines)) != len(config.baselines):
        raise ValidationError("baselines cannot contain duplicates")
    return config
