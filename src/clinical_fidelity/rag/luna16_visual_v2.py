"""Open-query lung BM25 with fixed, patient-disjoint teaching CT references."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from clinical_fidelity.rag.bm25 import BM25, sha256_text
from clinical_fidelity.rag.luna16_tool_v1 import sha256_file

VERSION = "LUNA16_VISUAL_RAG_V2_FULL_CORPUS_FIXED_CT"
REFERENCE_IDS = ("REF_A", "REF_B", "REF_C")
CASE_ID = re.compile(r"\b(?:LN\d{3}|LIDC-IDRI-\d{4}|1\.3\.6\.1\.4\.1\.14519)\b", re.I)


def load_kb(path: Path) -> dict[str, Any]:
    kb = json.loads(path.read_text())
    passages = kb.get("passages")
    sources = {row["source_id"]: row for row in kb["sources"]}
    if (
        kb.get("version") != "LUNA16_VISUAL_RAG_V2_TEXT_20261120"
        or kb.get("retrieval")
        != {"algorithm": "BM25", "k1": 1.2, "b": 0.75, "max_text": 5, "max_text_chars": 8000}
        or len(passages) != 14
        or len(sources) != len(kb["sources"])
        or len({row["passage_id"] for row in passages}) != len(passages)
        or any(
            row["source_id"] not in sources
            or row["sha256"] != sha256_text(row["text"])
            or CASE_ID.search(row["text"])
            or row["passage_id"] in {"L10", "L15"}
            for row in passages
        )
    ):
        raise ValueError("Visual-RAG v2 lung text corpus differs")
    return kb


def load_references(path: Path, root: Path) -> dict[str, Any]:
    refs = json.loads(path.read_text())
    rows = refs.get("references", [])
    if (
        refs.get("version") != "LUNA16_VISUAL_RAG_V2_FIXED_3_CT_20261120"
        or tuple(row.get("image_id") for row in rows) != REFERENCE_IDS
        or refs.get("window") != {"level_hu": -600, "width_hu": 1500}
    ):
        raise ValueError("teaching reference version or inventory differs")
    for row in rows:
        local = (root / row["path"]).resolve()
        if (
            not local.is_relative_to(root.resolve())
            or row["mime_type"] != "image/png"
            or row["sha256"] != sha256_file(local)
            or CASE_ID.search(row["caption"])
            or not row["caption"].startswith("Reference ")
        ):
            raise ValueError("invalid lung teaching image or provenance")
    return refs


def validate_arguments(args: dict[str, Any]) -> None:
    if not isinstance(args, dict) or set(args) != {"query", "visual_focus"}:
        raise ValueError("open lung tool requires query and visual_focus")
    for key, limit in (("query", 500), ("visual_focus", 400)):
        value = args[key]
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            raise ValueError(f"invalid {key} in lung tool call")
        if CASE_ID.search(value):
            raise ValueError("case identifier in model-generated lung query")


def search_lung_evidence_v2(
    kb: dict[str, Any], references: dict[str, Any], args: dict[str, Any]
) -> dict[str, Any]:
    """Rank all text topics; attach the same three CT examples to every call."""
    validate_arguments(args)
    effective_query = f"{args['query'].strip()} {args['visual_focus'].strip()}"
    rows = {row["passage_id"]: row for row in kb["passages"]}
    sources = {row["source_id"]: row for row in kb["sources"]}
    raw_ranking = BM25(
        [{"passage_id": row["passage_id"], "text": row["retrieval_text"]} for row in rows.values()],
        k1=kb["retrieval"]["k1"],
        b=kb["retrieval"]["b"],
    ).rank(effective_query, len(rows))
    # The shared BM25 sums over a set; round tiny process-order float noise
    # without changing the lexical evidence or the meaningful score ordering.
    ranking = sorted(
        (
            {"passage_id": hit["passage_id"], "score": round(hit["score"], 10)}
            for hit in raw_ranking
        ),
        key=lambda hit: (-hit["score"], hit["passage_id"]),
    )
    texts: list[dict[str, Any]] = []
    chars = 0
    for hit in ranking:
        if hit["score"] <= 0:
            continue
        row = rows[hit["passage_id"]]
        length = len(f"[{row['passage_id']}|{row['source_id']}] {row['text']}")
        if chars + length > kb["retrieval"]["max_text_chars"]:
            continue
        texts.append({**row, "score": hit["score"], "source_url": sources[row["source_id"]]["url"]})
        chars += length
        if len(texts) == kb["retrieval"]["max_text"]:
            break
    atlas = [
        {
            "image_id": row["image_id"],
            "source_id": references["source_id"],
            "source_url": references["source_url"],
            "caption": row["caption"],
            "sha256": row["sha256"],
            "local_path": row["path"],
            "mime_type": row["mime_type"],
        }
        for row in references["references"]
    ]
    return {
        "retriever_version": VERSION,
        "kb_version": kb["version"],
        "reference_version": references["version"],
        "arguments": args.copy(),
        "effective_query": effective_query,
        "text_ranking": ranking,
        "text_evidence": texts,
        "text_chars": chars,
        "atlas_evidence": atlas,
        "evidence_ids": [
            *(f"{row['passage_id']}|{row['source_id']}" for row in texts),
            *(f"{row['image_id']}|{row['source_id']}" for row in atlas),
        ],
    }
