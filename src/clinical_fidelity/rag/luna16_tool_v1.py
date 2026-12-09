"""Frozen, source-attributed lung CT text and atlas retrieval."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from clinical_fidelity.rag.bm25 import BM25, sha256_text

TOPICS = ("anatomy", "nodule_morphology", "subsolid", "perifissural", "mimic", "imaging_limit")
FORBIDDEN = (
    "LN023",
    "LN033",
    "LN014",
    "LN050",
    "LN035",
    "LN019",
    "LN001",
    "LN013",
    "LN008",
    "LN032",
    "reference_label",
    "patient_id",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_lung_kb(path: Path, root: Path) -> dict[str, Any]:
    kb = json.loads(path.read_text(encoding="utf-8"))
    sources = {row["source_id"]: row for row in kb["sources"]}
    if len(sources) != len(kb["sources"]) or len(kb["passages"]) not in range(12, 19):
        raise ValueError("lung KB source or passage count changed")
    ids: set[str] = set()
    for row in kb["passages"]:
        if (
            row["passage_id"] in ids
            or row["source_id"] not in sources
            or row["topic"] not in TOPICS
            or sha256_text(row["text"]) != row["sha256"]
            or any(term in row["text"] for term in FORBIDDEN)
        ):
            raise ValueError("invalid lung passage")
        ids.add(row["passage_id"])
    for row in kb["atlas"]:
        p = (root / row["local_path"]).resolve()
        if (
            row["image_id"] in ids
            or row["source_id"] not in sources
            or row["topic"] not in TOPICS
            or not p.is_relative_to(root.resolve())
            or sha256_file(p) != row["sha256"]
            or row["mime_type"] not in ("image/png", "image/jpeg")
        ):
            raise ValueError("invalid lung atlas")
        ids.add(row["image_id"])
    if kb["retrieval"] != {
        "algorithm": "BM25",
        "k1": 1.2,
        "b": 0.75,
        "max_text": 5,
        "max_atlas": 2,
        "max_text_chars": 8000,
    }:
        raise ValueError("lung retrieval parameters changed")
    return kb


def validate_args(args: dict[str, Any]) -> None:
    if (
        not isinstance(args, dict)
        or set(args) != {"query", "topic", "visual_focus"}
        or args.get("topic") not in TOPICS
        or not isinstance(args.get("query"), str)
        or not args["query"].strip()
        or len(args["query"]) > 240
        or not isinstance(args.get("visual_focus"), str)
        or len(args["visual_focus"]) > 240
    ):
        raise ValueError("invalid lung tool arguments")


def search_lung_evidence(kb: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
    validate_args(args)
    query = f"{args['query']} {args['visual_focus']}".strip()
    sources = {r["source_id"]: r for r in kb["sources"]}
    text_rows = kb["passages"]
    atlas_rows = kb["atlas"]
    ranked_text = BM25(
        [{"passage_id": r["passage_id"], "text": r["retrieval_text"]} for r in text_rows]
    ).rank(query, len(text_rows))
    ranked_atlas = (
        BM25([{"passage_id": r["image_id"], "text": r["retrieval_text"]} for r in atlas_rows]).rank(
            query, len(atlas_rows)
        )
        if atlas_rows
        else []
    )
    text_by_id = {r["passage_id"]: r for r in text_rows}
    atlas_by_id = {r["image_id"]: r for r in atlas_rows}
    chosen_text: list[dict[str, Any]] = []
    char_count = 0
    skipped = []
    for hit in ranked_text:
        row = text_by_id[hit["passage_id"]]
        length = len(f"[{row['passage_id']}|{row['source_id']}] {row['text']}")
        if char_count + length > kb["retrieval"]["max_text_chars"]:
            skipped.append(row["passage_id"])
            continue
        chosen_text.append(
            {**row, "score": hit["score"], "source_url": sources[row["source_id"]]["url"]}
        )
        char_count += length
        if len(chosen_text) == kb["retrieval"]["max_text"]:
            break
    chosen_atlas = []
    for hit in ranked_atlas[: kb["retrieval"]["max_atlas"]]:
        row = atlas_by_id[hit["passage_id"]]
        chosen_atlas.append(
            {**row, "score": hit["score"], "source_url": sources[row["source_id"]]["url"]}
        )
    return {
        "kb_version": kb["version"],
        "arguments": args.copy(),
        "effective_query": query,
        "text_ranking": ranked_text,
        "atlas_ranking": ranked_atlas,
        "text_evidence": chosen_text,
        "atlas_evidence": chosen_atlas,
        "text_chars": char_count,
        "truncated_passage_ids": skipped,
        "evidence_ids": [
            *(f"{r['passage_id']}|{r['source_id']}" for r in chosen_text),
            *(f"{r['image_id']}|{r['source_id']}" for r in chosen_atlas),
        ],
    }
