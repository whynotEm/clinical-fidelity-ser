"""Open-query, full-corpus renal text search with three fixed teaching CTs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from clinical_fidelity.rag.kits23_tool_v1 import _rank, sha256_file
from clinical_fidelity.rag.kits23_tool_v2 import _balanced_hits

VERSION = "KITS23_VISUAL_RAG_V3_OPEN_QUERY_FIXED_CT"
MAX_TEXT = 5
MAX_TEXT_CHARS = 8000
REFERENCE_IDS = ("REF_A", "REF_B", "REF_C")
CASE_PATTERN = re.compile(r"\b(?:case_\d{5}|OS\d{3}|KT\d{3}|KB\d{3})\b", re.I)


def validate_arguments(args: dict[str, Any]) -> None:
    if not isinstance(args, dict) or set(args) != {"query", "visual_focus"}:
        raise ValueError("v3 function arguments must contain query and visual_focus only")
    for key, limit in (("query", 500), ("visual_focus", 400)):
        value = args[key]
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            raise ValueError(f"invalid v3 {key}")
        if CASE_PATTERN.search(value):
            raise ValueError("case identifier in model-generated tool arguments")


def load_references(path: Path, project_root: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text())
    rows = manifest.get("references")
    if not isinstance(rows, list) or tuple(row.get("image_id") for row in rows) != REFERENCE_IDS:
        raise ValueError("v3 fixed reference inventory differs from freeze")
    root = project_root.resolve()
    hashes = set()
    for row in rows:
        local = (root / row["path"]).resolve()
        if (
            not local.is_relative_to(root)
            or not local.is_file()
            or row["mime_type"] != "image/png"
            or row["source_id"] != manifest["source_id"]
            or row["sha256"] != sha256_file(local)
            or not row["caption"].startswith("Reference:")
            or CASE_PATTERN.search(row["caption"])
            or row["sha256"] in hashes
        ):
            raise ValueError(f"invalid fixed teaching CT: {row.get('image_id')}")
        hashes.add(row["sha256"])
    if manifest["license"] != "CC BY-NC-SA 4.0":
        raise ValueError("KiTS23 source license changed")
    return manifest


def search_renal_evidence_v3(
    kb: dict[str, Any], references: dict[str, Any], args: dict[str, Any]
) -> dict[str, Any]:
    """Search all frozen text topics; always attach the same three CT examples."""
    validate_arguments(args)
    effective_query = f"{args['query'].strip()} {args['visual_focus'].strip()}"
    rows = {row["passage_id"]: row for row in kb["passages"]}
    ranking = _rank(kb["passages"], effective_query, "passage_id")
    selected = _balanced_hits(ranking, rows, limit=MAX_TEXT, char_limit=MAX_TEXT_CHARS)
    source_urls = {row["source_id"]: row["url"] for row in kb["sources"]}
    texts = [
        {
            **rows[hit["passage_id"]],
            "source_url": source_urls[rows[hit["passage_id"]]["source_id"]],
            "score": hit["score"],
        }
        for hit in selected
    ]
    atlas = [
        {
            "image_id": row["image_id"],
            "source_id": row["source_id"],
            "source_url": references["source_url"],
            "original_caption": row["caption"],
            "modality": row["modality"],
            "plane": "axial",
            "local_path": row["path"],
            "sha256": row["sha256"],
            "mime_type": row["mime_type"],
            "score": "FIXED_REFERENCE",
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
        "atlas_evidence": atlas,
        "evidence_ids": [
            *(f"{row['passage_id']}|{row['source_id']}" for row in texts),
            *(f"{row['image_id']}|{row['source_id']}" for row in atlas),
        ],
    }
