"""Canonical retrieval editions for the verified multilingual patent corpus."""

from __future__ import annotations

import hashlib
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow as pa

from .adapters import DatasetReader
from .artifacts import ParquetSink, rows
from .config import DEDUPLICATION_RULES
from .errors import ValidationError
from .util import digest, json_dumps, write_json

ALIAS_SCHEMA = pa.schema(
    [
        (key, pa.string())
        for key in (
            "edition_id",
            "publication_id",
            "canonical_edition_id",
            "canonical_publication_id",
            "language",
        )
    ]
    + [
        ("reasons", pa.list_(pa.string())),
        ("identical_text", pa.bool_()),
        ("source_abstract_start", pa.int64()),
        ("canonical_abstract_start", pa.int64()),
        ("abstract_length", pa.int64()),
    ]
)
MEMBER_SCHEMA = pa.schema(
    [
        ("lookup", pa.string()),
        ("group_key", pa.string()),
        ("language", pa.string()),
        ("publication_id", pa.string()),
        ("edition_id", pa.string()),
        ("is_added", pa.bool_()),
    ]
)


@dataclass(frozen=True, slots=True)
class EditionAlias:
    edition_id: str
    publication_id: str
    canonical_edition_id: str
    canonical_publication_id: str
    language: str
    reasons: tuple[str, ...]
    identical_text: bool
    source_abstract_start: int | None
    canonical_abstract_start: int | None
    abstract_length: int | None

    def remap_span(self, start: int, end: int) -> tuple[int, int]:
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValidationError(f"Invalid source span on {self.edition_id}: {start}, {end}")
        if self.identical_text:
            return start, end
        a, b = self.source_abstract_start, self.canonical_abstract_start
        if (
            a is None
            or b is None
            or self.abstract_length is None
            or start < a
            or end > a + self.abstract_length
        ):
            raise ValidationError(f"Span outside the shared abstract on {self.edition_id}")
        return start - a + b, end - a + b


@dataclass
class PatentDedup:
    aliases: dict[str, EditionAlias]
    audit: dict
    added_members: list[dict]

    def canonical_id(self, edition_id: str) -> str:
        alias = self.aliases.get(edition_id)
        return alias.canonical_edition_id if alias else edition_id

    def write(self, directory: Path) -> None:
        """Write inside the caller's private staging directory before publication."""
        with ParquetSink(directory / "edition-aliases.parquet", ALIAS_SCHEMA, 4096) as sink:
            for edition in sorted(self.aliases):
                sink.append(asdict(self.aliases[edition]))
        with ParquetSink(directory / "added-duplicate-members.parquet", MEMBER_SCHEMA) as sink:
            for row in self.added_members:
                sink.append(row)
        write_json(directory / "duplicate-audit.json", self.audit)


def read_edition_aliases(directory: Path) -> dict[str, EditionAlias]:
    result = {}
    for row in rows(directory / "edition-aliases.parquet"):
        row["reasons"] = tuple(row["reasons"])
        alias = EditionAlias(**row)
        if alias.edition_id in result:
            raise ValidationError(f"Duplicate stored edition alias: {alias.edition_id}")
        result[alias.edition_id] = alias
    return result


@dataclass(frozen=True, slots=True)
class _Edition:
    publication: str
    language: str
    text_hash: bytes
    abstract_hash: bytes | None
    abstract_start: int | None
    abstract_length: int


_EMPTY = hashlib.sha256(b"").digest()


def _lookup_groups(reader, lookup, added, audit, hits):
    groups = defaultdict(list)
    sizes = {}
    seen = set()
    for row in reader.read(lookup):
        pub = row["publication_id"]
        if lookup == "duplicate_documents":
            key = ("", row["full_retrieval_text_fingerprint"])
            ed = None
        else:
            key = (row["language"], row["abstract_sha256"])
            ed = row["edition_id"]
        member = ed if ed is not None else pub
        size = row["group_size"]
        if (
            member in seen
            or not pub
            or not member
            or type(size) is not int
            or size < 2
            or sizes.setdefault(key, size) != size
        ):
            raise ValidationError(f"Invalid or repeated {lookup} member: {member}")
        seen.add(member)
        groups[key].append((pub, ed))
    hit_groups = added_members = hit_members = 0
    for key, members in sorted(groups.items()):
        if len(members) != sizes[key]:
            raise ValidationError(f"Incomplete {lookup} group: {key}")
        if added is None or not any(pub in added for pub, _ in members):
            continue
        hit_groups += 1
        hit_members += len(members)
        for pub, ed in sorted(members):
            added_members += pub in added
            hits.append(
                dict(
                    lookup=lookup,
                    group_key=key[1],
                    language=key[0] or None,
                    publication_id=pub,
                    edition_id=ed,
                    is_added=pub in added,
                )
            )
    audit[lookup] = {"groups": len(groups), "members": len(seen)}
    if added is not None:
        audit[lookup].update(
            addition_hit_groups=hit_groups,
            addition_members=added_members,
            expanded_members=hit_members,
            older_members=hit_members - added_members,
        )
    return groups


def _scan_corpus(reader, doc_members, added, compare_abstracts):
    editions = {}
    publications = set()
    doc_editions = {}
    raw_languages = Counter()
    added_editions = 0
    columns = ["_id", "available_languages", "source_unit_ids", "text"]
    if compare_abstracts:
        columns.append("abstract")
    for row in reader.read("corpus", columns=columns):
        pub = row["_id"]
        if not pub or pub in publications:
            raise ValidationError(f"Invalid or repeated patent publication: {pub}")
        publications.add(pub)
        by_language = {}
        for lang in row["available_languages"]:
            eid, text = row["source_unit_ids"][lang], row["text"][lang]
            abstract = (row.get("abstract") or {}).get(lang)
            if not eid or eid in editions or lang in by_language or not isinstance(text, str):
                raise ValidationError(f"Invalid or repeated patent edition on {pub}: {eid}")
            by_language[lang] = eid
            text_hash = hashlib.sha256(text.encode()).digest()
            abstract_hash = None
            start = None
            if abstract:
                abstract_hash = (
                    text_hash if text == abstract else hashlib.sha256(abstract.encode()).digest()
                )
                if text.endswith(abstract):
                    start = len(text) - len(abstract)
            editions[eid] = _Edition(
                pub, sys.intern(lang), text_hash, abstract_hash, start, len(abstract or "")
            )
            raw_languages[lang] += 1
        if not by_language:
            raise ValidationError(f"No editions on publication {pub}")
        if pub in doc_members:
            doc_editions[pub] = by_language
        if added is not None and pub in added:
            added_editions += len(by_language)
    if added is not None and not added.issubset(publications):
        raise ValidationError("Addition selector contains publications absent from the full corpus")
    return editions, doc_editions, len(publications), raw_languages, added_editions


def _whole_duplicates(groups, editions, doc_editions):
    links = {}
    for (_, fingerprint), members in groups.items():
        winner = min(pub for pub, _ in members)
        if winner not in doc_editions:
            raise ValidationError(f"Whole-document winner missing from corpus: {winner}")
        canonical = doc_editions[winner]
        for pub, _ in members:
            if pub not in doc_editions:
                raise ValidationError(f"Whole-document member missing from corpus: {pub}")
            by_language = doc_editions[pub]
            parts = sorted(
                [language, editions[edition_id].text_hash.hex()]
                for language, edition_id in by_language.items()
                if editions[edition_id].text_hash != _EMPTY
            )
            if digest(parts) != fingerprint:
                raise ValidationError(f"Whole-document lookup does not match retrieval text: {pub}")
            if pub == winner:
                continue
            for lang, e in by_language.items():
                target = canonical.get(lang)
                if target is None or editions[e].text_hash != editions[target].text_hash:
                    # The published whole-document fingerprint excludes empty text editions.
                    # Preserve an unmatched empty edition rather than invent its alias.
                    if editions[e].text_hash == _EMPTY:
                        continue
                    raise ValidationError(f"Missing whole-document representative for {e}")
                links[e] = (target, "whole-document")
    return links


def _abstract_duplicates(groups, editions, links):
    count = 0
    for (language, fingerprint), members in groups.items():
        survivors = []
        for pub, eid in members:
            ed = editions.get(eid)
            if (
                ed is None
                or ed.publication != pub
                or ed.language != language
                or not ed.abstract_hash
                or ed.abstract_hash.hex() != fingerprint
            ):
                raise ValidationError(f"Abstract lookup does not match corpus edition: {eid}")
            if eid not in links:
                survivors.append((pub, eid))
        if len(survivors) > 1:
            target = min(survivors)[1]
            for _, eid in survivors:
                if eid != target:
                    links[eid] = (target, "language-abstract")
                    count += 1
    return count


def _exact_editions(editions, links):
    # Only repeated groups need a member list. Store compact hash keys for all other inputs.
    first = {}
    repeated = {}
    for eid, ed in editions.items():
        if eid in links or ed.text_hash == _EMPTY:
            continue
        key = (ed.language, ed.text_hash)
        existing = first.setdefault(key, eid)
        if existing != eid:
            repeated.setdefault(key, [existing]).append(eid)
    removed = 0
    for members in repeated.values():
        winner = min(members, key=lambda e: (editions[e].publication, e))
        for eid in members:
            if eid != winner:
                links[eid] = (winner, "language-text")
                removed += 1
    return len(repeated), removed


def _flatten(editions, links):
    aliases = {}
    for eid in links:
        src = editions[eid]
        reasons = []
        current = eid
        a = b = length = None
        while current in links:
            target, reason = links[current]
            if reason in reasons:
                raise ValidationError(f"Repeated rule in patent alias chain: {eid}")
            reasons.append(reason)
            if reason == "language-abstract":
                one, two = editions[current], editions[target]
                if one.text_hash != two.text_hash:
                    a, b, length = one.abstract_start, two.abstract_start, one.abstract_length
                    if a is None or b is None:
                        raise ValidationError(
                            f"Shared abstract is not a suffix of the retrieval text: {current}, {target}"
                        )
            current = target
        dest = editions[current]
        aliases[eid] = EditionAlias(
            eid,
            src.publication,
            current,
            dest.publication,
            src.language,
            tuple(reasons),
            src.text_hash == dest.text_hash,
            a,
            b,
            length,
        )
    return aliases


def build_patent_dedup(
    reader: DatasetReader,
    *,
    rules: tuple[str, ...],
    added_publications: set[str] | None = None,
) -> PatentDedup:
    """Resolve immutable lookup groups globally and optionally audit their full additions hit lists."""
    if not rules or len(set(rules)) != len(rules) or set(rules) - set(DEDUPLICATION_RULES):
        raise ValidationError(f"Invalid patent deduplication rules: {rules}")
    selected = tuple(r for r in DEDUPLICATION_RULES if r in rules)
    lookups = {}
    hits = []
    docs = (
        _lookup_groups(reader, "duplicate_documents", added_publications, lookups, hits)
        if "whole-document" in selected
        else {}
    )
    abstracts = (
        _lookup_groups(reader, "duplicate_abstracts", added_publications, lookups, hits)
        if "language-abstract" in selected
        else {}
    )
    doc_members = {p for group in docs.values() for p, _ in group}
    editions, doc_editions, raw_pubs, raw_languages, added_editions = _scan_corpus(
        reader, doc_members, added_publications, "language-abstract" in selected
    )
    links = _whole_duplicates(docs, editions, doc_editions)
    removed = {}
    if "whole-document" in selected:
        removed["whole-document"] = len(links)
    if "language-abstract" in selected:
        removed["language-abstract"] = _abstract_duplicates(abstracts, editions, links)
    if "language-text" in selected:
        exact_groups, removed["language-text"] = _exact_editions(editions, links)
    aliases = _flatten(editions, links)
    retained_pubs = set()
    retained_languages = Counter()
    retained_added_editions = 0
    for eid, ed in editions.items():
        if eid not in links:
            retained_pubs.add(ed.publication)
            retained_languages[ed.language] += 1
            if added_publications is not None and ed.publication in added_publications:
                retained_added_editions += 1
    fingerprint = hashlib.sha256()
    fingerprint.update(json_dumps([1, selected]).encode() + b"\n")
    for eid in sorted(aliases):
        fingerprint.update(json_dumps(asdict(aliases[eid])).encode() + b"\n")
    audit = {
        "schema": 1,
        "rules": list(selected),
        "representative": "lowest remaining publication_id",
        "fingerprint": fingerprint.hexdigest(),
        "raw_publications": raw_pubs,
        "retained_publications": len(retained_pubs),
        "raw_editions": len(editions),
        "retained_editions": len(editions) - len(links),
        "raw_by_language": dict(sorted(raw_languages.items())),
        "retained_by_language": dict(sorted(retained_languages.items())),
        "removed_editions_by_rule": removed,
        "lookups": lookups,
    }
    if "language-text" in selected:
        audit["language_text_groups"] = exact_groups
    if added_publications is not None:
        audit.update(
            added_publications=len(added_publications),
            added_editions=added_editions,
            retained_added_publications=len(retained_pubs & added_publications),
            retained_added_editions=retained_added_editions,
        )
    return PatentDedup(aliases, audit, hits)
