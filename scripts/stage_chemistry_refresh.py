"""Stage the verified December 17 release and the new-question-only API input offline."""

import argparse
import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq

from clir_benchmark.config import load_config
from clir_benchmark.util import file_digest

MANIFEST = "2471334a05f4f6df014d83909adcedf18e315023cd7f9bcbb71256b3f05e37a3"
PREVIOUS_MANIFEST = "3d9c162215783456b74aadd4024932ea46e2fbfdadd94c8e668038d2404d96ae"
FIELDS = ["_id", "question", "question_language"]
GROUPS = {
    "corpus",
    "duplicate_documents",
    "duplicate_abstracts",
    "qas",
    "evidence",
    "qa_pair_provenance",
    "source_qrels",
}


def split_questions(previous, current, refresh):
    def unique(rows):
        items = {r["_id"]: (r["question"], r["question_language"]) for r in rows}
        if len(items) != len(rows):
            raise ValueError("Duplicate question ID")
        return items

    old, new = unique(previous), unique(current)
    retained = old.keys() & new.keys()
    added = new.keys() - old.keys()
    if any(old[k] != new[k] for k in retained):
        raise ValueError("Retained question text or language changed")
    if unique(refresh) != {k: new[k] for k in added}:
        raise ValueError("Refresh shard does not match the new questions")
    return dict(
        added=sorted(added), retained=sorted(retained), removed=sorted(old.keys() - new.keys())
    )


def stage_release(source, release, dest):
    receipt = json.loads((release.parent / "work/verified.json").read_text())
    manifest_file = release / "manifest.json"
    if (
        receipt["dataset"] != source.repo_id
        or receipt["revision"] != source.revision
        or file_digest(manifest_file) != MANIFEST
    ):
        raise ValueError("Unverified chemistry release")
    inventory = json.loads(manifest_file.read_text())["files"]
    files = {}
    for name in ["manifest.json", *sorted(inventory)]:
        path = Path(name)
        if name not in ("manifest.json", "report.json") and not (
            len(path.parts) == 3
            and path.parts[0] == "data"
            and path.parts[1] in GROUPS
            and path.suffix == ".parquet"
        ):
            continue
        digest = receipt["file_checksums"][name]["sha256"]
        if digest != (MANIFEST if name == "manifest.json" else inventory[name]["sha256"]):
            raise ValueError(f"Conflicting checksums for {name}")
        target = dest / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(release / name, target)
        if target.is_symlink() or file_digest(target) != digest:
            raise ValueError(f"Invalid staged input {target}")
        files[name] = digest
    if {str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file()} != files.keys():
        raise ValueError("Unexpected files in the chemistry input directory")
    return files


def stage(args):
    cfg = load_config(args.config)
    ds = cfg.datasets["chemistry"]
    if set(cfg.datasets) != {"chemistry"} or ds.qa != ds.corpus:
        raise ValueError("Expected a single chemistry release for corpus and questions")
    dest = args.root / "inputs/chemistry"
    files = stage_release(ds.qa, args.release, dest)
    prev = args.previous / "inputs"
    old = json.loads((prev / "selection.json").read_text())["chemistry"]
    if file_digest(prev / "chemistry/manifest.json") != PREVIOUS_MANIFEST:
        raise ValueError("Expected the December 13 release")
    prior_inventory = json.loads((prev / "chemistry/manifest.json").read_text())["files"]
    prior_qa = {k: v["sha256"] for k, v in prior_inventory.items() if k.startswith("data/qas/")}
    if prior_qa != {
        str(f.relative_to(prev / "chemistry")): file_digest(f)
        for f in (prev / "chemistry/data/qas").glob("*.parquet")
    }:
        raise ValueError("Previous questions failed release verification")
    previous = pq.read_table(prev / "chemistry/data/qas", columns=FIELDS).to_pylist()
    if sorted(r["_id"] for r in previous) != sorted(old["selected_ids"]):
        raise ValueError("Unexpected previous cohort")
    current = pq.read_table(
        dest / "data/qas", columns=[*FIELDS, "evidence_all_languages"]
    ).to_pylist()
    refresh = pq.read_table(dest / "data/qas/train-refresh.parquet", columns=FIELDS)
    split = split_questions(previous, current, refresh.to_pylist())
    pairs = sum(1 + sum(bool(v) for v in x["evidence_all_languages"].values()) for x in current)
    if [len(split[k]) for k in ("added", "retained", "removed")] != [
        593,
        3407,
        531,
    ] or pairs != 13172:
        raise ValueError("Unexpected cohort or evidence counts")
    additions = args.generation / "additions/chemistry/data/qas/train-00000.parquet"
    additions.parent.mkdir(exist_ok=True, parents=True)
    if not additions.exists():
        pq.write_table(refresh, additions)
    if list(additions.parent.glob("*.parquet")) != [additions] or not pq.read_table(
        additions
    ).equals(refresh):
        raise ValueError("Existing generation inputs differ")
    split.update(
        revision=ds.qa.revision,
        previous_revision=old["revision"],
        added_sha256=file_digest(additions),
    )
    cohort = args.generation / "cohort.json"
    if cohort.exists():
        if json.loads(cohort.read_text()) != {"chemistry": split}:
            raise ValueError("Existing generation cohort differs")
    else:
        cohort.write_text(json.dumps({"chemistry": split}, indent=2, sort_keys=True) + "\n")
    audit = dict(
        revision=ds.qa.revision,
        selected=len(current),
        eligible=pairs,
        released=len(current),
        removed_ids=split["removed"],
        selected_ids=sorted(x["_id"] for x in current),
        files={n: h for n, h in files.items() if n.endswith(".parquet")},
    )
    selection = args.root / "inputs/selection.json"
    selection.write_text(json.dumps({"chemistry": audit}, indent=2, sort_keys=True) + "\n")
    receipt = args.root / "receipts/inputs.sha256"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with receipt.open("w") as out:
        for name, digest in sorted(files.items()):
            print(digest, "", "inputs/chemistry/" + name, file=out)
        print(file_digest(selection), "", "inputs/selection.json", file=out)
    print(f"{len(current)} chemistry questions, {pairs} eligible, {len(split['added'])} new")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default="configs/verified-20261217-chemistry-retrieval.yaml"
    )
    parser.add_argument(
        "--release",
        type=Path,
        default="../clir-dataset-creation/data/hf_export/patents-refresh-20261217/release",
    )
    parser.add_argument(
        "--previous", type=Path, default="artifacts/narval-20261213-verified-retrieval"
    )
    parser.add_argument(
        "--generation", type=Path, default="artifacts/verified-20261217-query-generation"
    )
    parser.add_argument(
        "--root", type=Path, default="artifacts/narval-20261217-chemistry-retrieval"
    )
    stage(parser.parse_args())


if __name__ == "__main__":
    main()
