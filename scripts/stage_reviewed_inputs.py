"""Stage pinned Narval inputs locally. Reuse files only after SHA-256 verification."""

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlopen

import pyarrow as pa
import pyarrow.parquet as pq

from clir_benchmark.config import load_config
from clir_benchmark.util import file_digest

COUNTS = {
    "chemistry": (3938, 2391, 12757),
    "eurlex": (3991, 2165, 19852),
    "un": (3992, 2294, 15859),
}


def fetch(url):
    with urlopen(url, timeout=120) as response:
        return response.read()


def package_generations(source, root):
    """Transfer only verified outputs, provenance and ledgers, excluding credentials and locks."""
    source = source.resolve()
    manifests = list(source.glob("jobs/*/verified.json"))
    if len(manifests) != 1:
        raise ValueError("Expected a single verified December generation plan")
    verified = manifests[0]
    files = [
        source / "cohort.json",
        source / "generation-summary.json",
        verified,
        verified.with_name("plan.json"),
        *source.glob("additions/*/data/qas/*.parquet"),
    ]
    tables = {}
    for row in json.loads(verified.read_text()):
        # The original verification record may contain paths from another checkout.
        path = Path(row["path"])
        if path.parts[-4] not in {"translations", "hyde"}:
            raise ValueError(f"Unexpected table location {path}")
        folder = source.joinpath(*path.parts[-4:])
        manifest = folder / "manifest.json"
        if file_digest(manifest) != row["manifest_sha256"]:
            raise ValueError(f"Manifest changed: {manifest}")
        tables[folder] = manifest
    if len(tables) != 20:
        raise ValueError("Expected 17 translations and 3 HyDE tables")
    files.extend(tables.values())
    summary = json.loads((source / "generation-summary.json").read_text())
    for corpus in summary["corpora"].values():
        for family in ("translation", "hyde"):
            for entry in corpus[family]["tables"].values():
                table = source / entry["file"]
                if table.parent not in tables or file_digest(table) != entry["sha256"]:
                    raise ValueError(f"Unexpected generation: {table}")
                tables.pop(table.parent)
                files.append(table)
    if tables:
        raise ValueError("Incomplete December generation inventory")
    for family in ("translation", "hyde"):
        for suffix in ("requests", "invocations"):
            files.extend(sorted((source / f"{family}_{suffix}").glob("*.json")))
    receipts = root / "receipts"
    receipts.mkdir(exist_ok=True, parents=True)
    inventory = receipts / "december.sha256"
    archive = root / "december.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=3) as tar, inventory.open("w") as out:
        for path in files:
            if path.resolve() != path or not path.is_file():
                raise ValueError(f"Unexpected generation file: {path}")
            rel = path.relative_to(source)
            print(file_digest(path), "", rel, file=out)
            tar.add(path, arcname=str(rel), recursive=False)
    with (receipts / "upload.sha256").open("w") as out:
        for path in (archive, inventory):
            print(file_digest(path), "", path.relative_to(root), file=out)


def stage(source, dest, mirrors, corpus):
    url = f"https://huggingface.co/datasets/{source.repo_id}/resolve/{source.revision}/"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "report.json"):
        (dest / name).write_bytes(fetch(url + name))
    manifest = json.loads((dest / "manifest.json").read_text())
    groups = {"qas", "evidence", "source_qrels"}
    if corpus == "chemistry":
        groups.update(
            ["corpus", "duplicate_abstracts", "duplicate_documents", "qa_pair_provenance"]
        )
    if corpus == "eurlex":
        groups.update(["corpus", "annexes"])
    for name, desc in manifest["files"].items():
        path = Path(name)
        if not name.startswith("data/") or path.parts[1] not in groups:
            continue
        if ".." in path.parts or path.suffix != ".parquet":
            raise ValueError(f"Unexpected shard path {name}")
        target = dest / path
        target.parent.mkdir(exist_ok=True, parents=True)
        for root in [dest, *mirrors]:
            local = root / path
            if local.is_file() and file_digest(local) == desc["sha256"]:
                if root != dest:
                    shutil.copyfile(local, target)
                break
        else:
            data = fetch(url + name)
            if hashlib.sha256(data).hexdigest() != desc["sha256"]:
                raise ValueError(f"{name} failed release verification")
            target.write_bytes(data)
    return manifest


def select(rows, original, added, corpus):
    questions = {x["_id"]: (x["question"], x["question_language"]) for x in rows}
    if len(questions) != len(rows) or any(original.get(i) != v for i, v in questions.items()):
        raise ValueError(f"Duplicate or changed {corpus} questions")
    if not original.keys() - added <= questions.keys():
        raise ValueError("A retained question was removed")
    selected = set(questions) & added if corpus == "un" else set(questions)
    pairs = sum(
        1 + sum(bool(v) for v in x["evidence_all_languages"].values())
        for x in rows
        if x["_id"] in selected
    )
    if (len(rows), len(set(questions) & added), pairs) != COUNTS[corpus]:
        raise ValueError(f"Unexpected {corpus} cohort or evidence counts")
    return selected, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default="configs/verified-20261213-retrieval.yaml")
    parser.add_argument(
        "--generation", type=Path, default="artifacts/verified-20261213-query-generation"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--package-generations", action="store_true")
    parser.add_argument("--cache", type=Path, default="../clir-dataset-creation/data")
    args = parser.parse_args()
    if args.package_generations:
        package_generations(args.generation, args.root)
        return
    spec = load_config(args.config)
    split = json.loads((args.generation / "cohort.json").read_text())
    inputs = args.root / "inputs"
    legal = args.cache / "qac_4000_20261210"
    audit = {}
    for c, dataset in spec.datasets.items():
        mirrors = [
            args.generation / "inputs" / c,
            legal / "release-reviewed" / c,
            legal / "coverage-audit/hub" / c,
            legal / "release-4000" / c,
            args.cache / "hf_export/verified-legal-20261118" / c,
        ]
        if c == "chemistry":
            mirrors.append(args.cache / "hf_export/patents-qa-complete-evidence/release")
        dest = inputs / c
        manifest = stage(dataset.qa, dest, mirrors, c)
        fields = ["_id", "question", "question_language"]
        old = pq.read_table(mirrors[0] / "data/qas", columns=fields).to_pylist()
        original = {x["_id"]: (x["question"], x["question_language"]) for x in old}
        qa = pq.read_table(dest / "data/qas")
        current = qa.select(fields + ["evidence_all_languages"]).to_pylist()
        selected, pairs = select(current, original, set(split[c]["added"]), c)
        if c == "un":
            retained = set(split[c]["retained"])
            previous = pq.read_table(
                mirrors[0] / "data/qas", columns=["_id", "evidence_all_languages"]
            )

            def judgments(data, retained=retained):
                return {r["_id"]: r["evidence_all_languages"] for r in data if r["_id"] in retained}

            if judgments(previous.to_pylist()) != judgments(current):
                raise ValueError(
                    "Retained UN evidence changed. Recompute old judgments before merging."
                )
            # Keep the published manifest for auditing, with an explicit subset manifest below.
            for group, key in (
                ("qas", "_id"),
                ("evidence", "query_id"),
                ("source_qrels", "query_id"),
            ):
                for shard in (dest / "data" / group).glob("*.parquet"):
                    table = pq.read_table(shard)
                    keep = pa.array([i in selected for i in table[key].to_pylist()])
                    pq.write_table(table.filter(keep), shard)
        files = {str(f.relative_to(dest)): file_digest(f) for f in dest.rglob("*.parquet")}
        if any(
            k not in manifest["files"] or (c != "un" and manifest["files"][k]["sha256"] != v)
            for k, v in files.items()
        ):
            raise ValueError(f"Unexpected input files in {dest}")
        audit[c] = dict(
            revision=dataset.qa.revision,
            selected=len(selected),
            eligible=pairs,
            released=qa.num_rows,
            removed_ids=sorted(original.keys() - set(qa["_id"].to_pylist())),
            selected_ids=sorted(selected),
            files=files,
        )
        print(c, len(selected), pairs, flush=True)
    (inputs / "selection.json").write_text(json.dumps(audit, sort_keys=True, indent=2) + "\n")
    receipt = args.root / "receipts/inputs.sha256"
    receipt.parent.mkdir(exist_ok=True, parents=True)
    with receipt.open("w") as f:
        for item in sorted(inputs.rglob("*")):
            if item.is_file():
                print(file_digest(item), "", item.relative_to(args.root), file=f)


if __name__ == "__main__":
    main()
