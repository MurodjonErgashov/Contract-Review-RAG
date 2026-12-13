"""Download CUAD from Kaggle and load it.

    uv run python -m contract_rag.data
"""
import hashlib
import json
import os
import re
import urllib.request
import zipfile
from functools import lru_cache

from . import config


def download():
    if config.CUAD_JSON.exists():
        return
    config.RAW.mkdir(parents=True, exist_ok=True)
    archive = config.RAW / "cuad.zip"
    if not archive.exists():
        print("Downloading CUAD from Kaggle (about 100 MB)...")
        urllib.request.urlretrieve(config.DATASET_URL, f"{archive}.part")
        os.replace(f"{archive}.part", archive)
    with zipfile.ZipFile(archive) as z:
        z.extract("CUAD_v1/CUAD_v1.json", config.RAW)


def split_of(title):
    """Stable split by contract name, so a contract never moves between dev and test."""
    bucket = int(hashlib.sha256(title.encode()).hexdigest(), 16) % 100
    if bucket < config.TEST_PERCENT:
        return "test"
    return "dev" if bucket < config.TEST_PERCENT + config.DEV_PERCENT else "other"


@lru_cache(maxsize=1)
def load():
    """Return (contracts, clause_types).

    contract    = {title, text, split, labels: {clause_type: [(start, end), ...]}}; [] means absent
    clause_type = {name: what the clause is about}
    """
    download()
    contracts, clause_types = [], {}
    for item in json.loads(config.CUAD_JSON.read_text())["data"]:
        paragraph = item["paragraphs"][0]
        labels = {}
        for qa in paragraph["qas"]:
            name = qa["id"].rsplit("__", 1)[1]
            details = re.search(r"Details:\s*(.*)", qa["question"], re.S)
            clause_types[name] = details.group(1).strip() if details else name
            labels[name] = [(a["answer_start"], a["answer_start"] + len(a["text"])) for a in qa["answers"]]
        title = item["title"]
        contracts.append({"title": title, "text": paragraph["context"], "split": split_of(title), "labels": labels})
    return contracts, clause_types


def clause_query(name, description):
    """The search query for one clause type. You own this: edit it and re-run the evals."""
    return f"{name}: {description}"


if __name__ == "__main__":
    contracts, clause_types = load()
    labels = sum(len(spans) for c in contracts for spans in c["labels"].values())
    counts = {s: sum(c["split"] == s for c in contracts) for s in ("dev", "test", "other")}
    print(f"{len(contracts)} contracts, {len(clause_types)} clause types, {labels} labelled spans, split {counts}")
