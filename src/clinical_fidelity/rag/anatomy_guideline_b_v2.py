"""Fixed foundation plus neutral and image-driven BM25 for Anatomy-Guideline B v2."""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from clinical_fidelity.rag.bm25 import BM25, tokens

VERSION = "ANATOMY_GUIDELINE_RAG_B_V2"
BASE = "resources/anatomy_guideline_b_v2"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("missing or out-of-repository B v2 resource")
    return path


def load_resources(root: Path, dataset: str) -> dict[str, Any]:
    """Read and verify source, index and real licensed image bytes before use."""
    if dataset not in {"kits23", "luna16"}:
        raise ValueError("unknown organ")
    paths = {
        kind: _file(root, f"{BASE}/{dataset}_{kind}.json") for kind in ("kb", "index", "atlas")
    }
    docs = {kind: json.loads(path.read_text(encoding="utf-8")) for kind, path in paths.items()}
    kb, index, atlas = (docs[key] for key in ("kb", "index", "atlas"))
    if any(doc.get("version") != VERSION or doc.get("dataset") != dataset for doc in docs.values()):
        raise ValueError("B v2 resource version or dataset changed")
    if index["kb_sha256"] != sha(paths["kb"].read_bytes()):
        raise ValueError("KB does not match its frozen lexical index")
    if index["algorithm"] != "BM25" or (index["k1"], index["b"]) != (1.2, 0.75):
        raise ValueError("retrieval algorithm changed")
    if index["max_entries"] != 6 or index["max_text_chars"] != 2400:
        raise ValueError("retrieval budget changed")
    entries = kb["entries"]
    sources = {row["source_id"]: row for row in kb["sources"]}
    if len(sources) != len(kb["sources"]) or len(entries) != 7:
        raise ValueError("source or entry inventory changed")
    if len({row["entry_id"] for row in entries}) != len(entries):
        raise ValueError("duplicate entry ID")
    if {row["entry_id"] for row in entries} != set(index["entry_tokens"]):
        raise ValueError("lexical index entry IDs changed")
    if sum(bool(row["fixed_foundation"]) for row in entries) != 4:
        raise ValueError("fixed foundation changed")
    for row in entries:
        if (
            row["source_id"] not in sources
            or row["source_type"] != sources[row["source_id"]]["source_type"]
            or row["content_kind"] != "original_english_source_paraphrase"
            or row["sha256"] != sha(row["text"].encode())
            or index["entry_tokens"][row["entry_id"]] != tokens(row["text"])
            or any(key in row for key in ("patient_id", "case_id", "reference_class", "mask"))
        ):
            raise ValueError("source-attributed medical entry changed")
    figure = atlas["figure"]
    image_path = _file(root, figure["path"])
    image = image_path.read_bytes()
    if sha(image) != figure["sha256"]:
        raise ValueError("anatomy figure SHA changed")
    if not figure["license"] or not figure["caption"] or not figure["model_caption"]:
        raise ValueError("anatomy figure provenance missing")
    with Image.open(BytesIO(image)) as decoded:
        if decoded.size != tuple(figure["dimensions"]):
            raise ValueError("anatomy figure dimensions changed")
        expected_format = "JPEG" if figure["mime_type"] == "image/jpeg" else "PNG"
        if decoded.format != expected_format:
            raise ValueError("anatomy figure format changed")
        decoded.verify()
    return {**docs, "paths": {key: str(path.relative_to(root)) for key, path in paths.items()}}


def retrieve(resources: dict[str, Any], args: dict[str, str]) -> dict[str, Any]:
    """Do not filter by the model's visual focus or by a predefined topic."""
    if set(args) != {"query", "visual_focus"} or any(
        not isinstance(value, str) or len(value) > 240 for value in args.values()
    ):
        raise ValueError("native tool arguments changed")
    kb, index, atlas = (resources[key] for key in ("kb", "index", "atlas"))
    entries = kb["entries"]
    sources = {row["source_id"]: row for row in kb["sources"]}
    fixed = [row for row in entries if row["fixed_foundation"]]
    pool = [row for row in entries if not row["fixed_foundation"]]
    ranker = BM25(
        [{"passage_id": row["entry_id"], "text": row["text"]} for row in pool],
        k1=index["k1"],
        b=index["b"],
    )
    by_id = {row["entry_id"]: row for row in pool}
    selected = [(row, "fixed_foundation", None) for row in fixed]
    seen = {row["entry_id"] for row in fixed}
    traces = []
    queries = (
        ("neutral_task_fallback", index["neutral_query"], 1),
        ("stage1_dynamic", (args["query"] + " " + args["visual_focus"]).strip(), 2),
    )
    for role, query, slots in queries:
        hits = ranker.rank(query, top_k=len(pool)) if query else []
        traces.append({"role": role, "query": query, "hits": hits})
        added = 0
        for hit in hits:
            entry_id = hit["passage_id"]
            if entry_id in seen:
                continue
            row = by_id[entry_id]
            projected = [*selected, (row, role, round(hit["score"], 10))]
            if (
                len(projected) > index["max_entries"]
                or sum(
                    len(f"[{item['entry_id']}|{item['source_id']}] {item['text']}")
                    for item, _, _ in projected
                )
                > index["max_text_chars"]
            ):
                continue
            selected = projected
            seen.add(entry_id)
            added += 1
            if added == slots:
                break
    # The fixed foundation already includes anatomy, target morphology, a mimic,
    # and a real guideline. No empty or normal-only fallback is possible.
    evidence = [
        {
            "entry_id": row["entry_id"],
            "source_id": row["source_id"],
            "source_url": sources[row["source_id"]]["url"],
            "source_type": row["source_type"],
            "section": row["section"],
            "text": row["text"],
            "role": role,
            "score": score,
        }
        for row, role, score in selected
    ]
    figure = atlas["figure"]
    return {
        "retriever_version": VERSION,
        "kb_version": kb["version"],
        "arguments": args.copy(),
        "query_trace": traces,
        "text_evidence": evidence,
        "atlas_evidence": [
            {
                "image_id": figure["atlas_id"],
                "source_id": figure["source_id"],
                "source_url": figure["source_url"],
                "caption": figure["model_caption"],
                "path": figure["path"],
                "sha256": figure["sha256"],
                "mime_type": figure["mime_type"],
            }
        ],
        "evidence_ids": [
            *(f"{row['entry_id']}|{row['source_id']}" for row in evidence),
            f"{figure['atlas_id']}|{figure['source_id']}",
        ],
    }
