import hashlib

import pytest

from clir_benchmark.adapters import DatasetReader
from clir_benchmark.artifacts import rows
from clir_benchmark.config import DEDUPLICATION_RULES as RULES
from clir_benchmark.config import SourceSpec
from clir_benchmark.errors import ValidationError
from clir_benchmark.patent_dedup import build_patent_dedup, read_edition_aliases
from clir_benchmark.util import digest, read_json


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def patent(pub, editions):
    return {
        "_id": pub,
        "available_languages": list(editions),
        "source_unit_ids": {lang: f"{pub}-{lang}" for lang in editions},
        "text": {lang: text for lang, (text, _) in editions.items()},
        "abstract": {lang: abstract for lang, (_, abstract) in editions.items()},
    }


class Reader:
    def __init__(self, tables):
        self.tables = tables
        self.calls = []

    def read(self, name, *, columns=None):
        self.calls.append(name)
        for row in self.tables[name]:
            yield {c: row[c] for c in columns} if columns else row


@pytest.fixture
def release():
    editions = {"en": ("Longer title\n\nBödy", "Bödy"), "ja": ("同文", "同文")}
    pubs = [
        patent("G", editions),
        patent("X", {"de": ("T\n\nBödy", None)}),
        patent("F", editions),
        patent("B", {"en": ("T\n\nBödy", "Bödy"), "ja": ("別", "別")}),
        patent("A", {"en": ("T\n\nBödy", None)}),
    ]
    doc_key = digest(sorted([lang, sha(text)] for lang, (text, _) in editions.items()))
    docs = [
        {"publication_id": pub, "group_size": 2, "full_retrieval_text_fingerprint": doc_key}
        for pub in ("G", "F")
    ]
    abstracts = []
    for lang, text, ps in [("en", "Bödy", ["B", "G", "F"]), ("ja", "同文", ["F", "G"])]:
        for pub in ps:
            abstracts.append(
                {
                    "publication_id": pub,
                    "edition_id": pub + "-" + lang,
                    "group_size": len(ps),
                    "abstract_sha256": sha(text),
                    "language": lang,
                }
            )
    return {"corpus": pubs, "duplicate_documents": docs, "duplicate_abstracts": abstracts}


def test_flatten_aliases_and_audit_full_group_members(tmp_path, release):
    result = build_patent_dedup(Reader(release), rules=RULES, added_publications={"G", "X"})
    assert result.audit["raw_publications"] == 5 and result.audit["raw_editions"] == 8
    assert result.audit["retained_publications"] == 4 and result.audit["retained_editions"] == 4
    assert result.audit["removed_editions_by_rule"] == {
        "whole-document": 2,
        "language-abstract": 1,
        "language-text": 1,
    }
    assert result.audit["raw_by_language"] == {"en": 4, "ja": 3, "de": 1}
    assert result.audit["retained_by_language"] == {"en": 1, "ja": 2, "de": 1}
    assert result.canonical_id("G-en") == "A-en"
    assert result.canonical_id("G-ja") == "F-ja"
    assert result.canonical_id("B-ja") == "B-ja"
    # Exact text with different language stays in the retrieval corpus.
    assert result.canonical_id("X-de") == "X-de"
    assert result.aliases["G-en"].reasons == RULES
    assert result.aliases["G-en"].remap_span(14, 18) == (3, 7)
    assert result.aliases["G-ja"].remap_span(0, 2) == (0, 2)
    with pytest.raises(ValidationError, match="outside the shared abstract"):
        result.aliases["G-en"].remap_span(0, 1)
    lookup = result.audit["lookups"]["duplicate_abstracts"]
    assert (lookup["addition_hit_groups"], lookup["expanded_members"], lookup["older_members"]) == (
        2,
        5,
        3,
    )
    assert result.audit["added_editions"] == 3 and result.audit["retained_added_editions"] == 1
    result.write(tmp_path)
    assert result.aliases == read_edition_aliases(tmp_path)
    assert read_json(tmp_path / "duplicate-audit.json") == result.audit
    assert list(rows(tmp_path / "added-duplicate-members.parquet")) == result.added_members
    reordered = {k: list(reversed(v)) for k, v in release.items()}
    replay = build_patent_dedup(
        Reader(reordered), rules=tuple(reversed(RULES)), added_publications={"X", "G"}
    )
    assert replay == result


@pytest.mark.parametrize(
    "rule,lookup",
    [
        ("whole-document", "duplicate_documents"),
        ("language-abstract", "duplicate_abstracts"),
        ("language-text", None),
    ],
)
def test_independent_rules_skip_disabled_inputs(rule, lookup, release):
    reader = Reader(release)
    result = build_patent_dedup(reader, rules=(rule,))
    assert reader.calls == ([lookup] if lookup else []) + ["corpus"]
    assert list(result.audit["removed_editions_by_rule"]) == [rule]
    assert all(a.reasons == (rule,) for a in result.aliases.values())


def test_incomplete_or_inconsistent_lookup_is_rejected(release):
    release["duplicate_documents"].pop()
    with pytest.raises(ValidationError, match="Incomplete"):
        build_patent_dedup(Reader(release), rules=("whole-document",))
    release["duplicate_abstracts"][0]["edition_id"] = "doesnt-exist"
    with pytest.raises(ValidationError, match="does not match corpus"):
        build_patent_dedup(Reader(release), rules=("language-abstract",))
    with pytest.raises(ValidationError, match="absent"):
        build_patent_dedup(Reader(release), rules=("language-text",), added_publications={"absent"})


def test_section_c_selector_uses_exact_published_shards(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = tmp_path / "data/corpus"
    root.mkdir(parents=True)
    for name in [
        "train-section-c-added-00000",
        "train-section-c-added-00001",
        "train-jev-exact-added-00000",
        "train-00000",
    ]:
        pq.write_table(pa.table({"_id": [name]}), root / (name + ".parquet"))
    reader = DatasetReader(SourceSpec("fixture/verified", "1" * 40, str(tmp_path)))
    assert [row["_id"] for row in reader.read("corpus_added_family_ipc_c", columns=["_id"])] == [
        "train-section-c-added-00000",
        "train-section-c-added-00001",
    ]
