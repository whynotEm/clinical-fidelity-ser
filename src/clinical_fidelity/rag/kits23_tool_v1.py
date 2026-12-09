"""Versioned local text/atlas retrieval for the KiTS23 tool-driven observer."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from clinical_fidelity.rag.bm25 import sha256_text, tokens

TOPICS = (
    "anatomy",
    "mass_morphology",
    "normal_variant",
    "mimic",
    "cystic_differential",
    "imaging_limit",
)
FORBIDDEN_KEYS = {"sample_id", "case_id", "reference_class", "patient_id", "prediction"}
CASE_LEAK_RE = re.compile(r"\b(?:case_\d{5}|KT\d{3}|OS\d{3}|TumorVisible|NoVisibleTumor)\b", re.I)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_tool_kb(path: Path, project_root: Path) -> dict[str, Any]:
    """Verify provenance and every local atlas byte before constructing a request."""
    kb = json.loads(path.read_text(encoding="utf-8"))
    if any(key in kb for key in FORBIDDEN_KEYS):
        raise ValueError("case-derived metadata in tool knowledge base")
    sources = {row["source_id"]: row for row in kb["sources"]}
    if len(sources) != len(kb["sources"]) or not sources:
        raise ValueError("duplicate or absent KB source")
    for row in kb["sources"]:
        if any(key in row for key in FORBIDDEN_KEYS) or not all(
            row.get(key) for key in ("title", "url", "license", "license_url", "version")
        ):
            raise ValueError("incomplete KB source provenance")
    ids: set[str] = set()
    for row in kb["passages"]:
        evidence_id = row["passage_id"]
        if (
            evidence_id in ids
            or row["source_id"] not in sources
            or row["topic"] not in TOPICS
            or row["sha256"] != sha256_text(row["text"])
            or CASE_LEAK_RE.search(row["text"])
            or any(key in row for key in FORBIDDEN_KEYS)
        ):
            raise ValueError(f"invalid KB passage: {evidence_id}")
        ids.add(evidence_id)
    root = project_root.resolve()
    for row in kb["atlas"]:
        evidence_id = row["image_id"]
        local = (root / row["local_path"]).resolve()
        if (
            evidence_id in ids
            or row["source_id"] not in sources
            or row["topic"] not in TOPICS
            or not local.is_relative_to(root)
            or not local.is_file()
            or row["sha256"] != sha256_file(local)
            or row["mime_type"] not in ("image/jpeg", "image/png")
            or CASE_LEAK_RE.search(row["original_caption"])
            or any(key in row for key in FORBIDDEN_KEYS)
        ):
            raise ValueError(f"invalid or missing atlas image: {evidence_id}")
        ids.add(evidence_id)
    if kb["retrieval"] != {
        "algorithm": "BM25",
        "k1": 1.2,
        "b": 0.75,
        "max_text": 3,
        "max_atlas": 1,
        "max_text_chars": 2200,
    }:
        raise ValueError("tool retrieval settings changed")
    return kb


def _rank(rows: list[dict[str, Any]], query: str, id_key: str) -> list[dict[str, Any]]:
    if not rows or not query.strip():
        return []
    counts = [Counter(tokens(row["retrieval_text"])) for row in rows]
    lengths = [sum(counter.values()) for counter in counts]
    average_length = sum(lengths) / len(lengths)
    df = Counter(term for counter in counts for term in counter)
    ranked = []
    for row, counter, length in zip(rows, counts, lengths, strict=True):
        score = 0.0
        for term in sorted(set(tokens(query))):
            frequency = counter.get(term, 0)
            if frequency:
                idf = math.log1p((len(rows) - df[term] + 0.5) / (df[term] + 0.5))
                score += (
                    idf
                    * frequency
                    * 2.2
                    / (frequency + 1.2 * (0.25 + 0.75 * length / average_length))
                )
        if score > 0:
            ranked.append({"passage_id": row[id_key], "score": score})
    return sorted(ranked, key=lambda item: (-item["score"], item["passage_id"]))


def validate_tool_args(args: dict[str, str]) -> None:
    """Repeat strict schema validation locally; never trust a remote argument object."""
    if set(args) != {"query", "topic", "visual_focus"}:
        raise ValueError("tool arguments do not match strict schema")
    if args["topic"] not in TOPICS or any(
        not isinstance(args[key], str) or len(args[key]) > limit
        for key, limit in (("query", 240), ("visual_focus", 240))
    ):
        raise ValueError("tool arguments invalid")


def search_renal_evidence(kb: dict[str, Any], args: dict[str, str]) -> dict[str, Any]:
    """Execute one validated image-grounded query; return ranked, source-bound evidence."""
    validate_tool_args(args)
    query = args["query"].strip()
    effective_query = f"{query} {args['visual_focus'].strip()}".strip()
    text_rows = [row for row in kb["passages"] if row["topic"] == args["topic"]]
    image_rows = [row for row in kb["atlas"] if row["topic"] == args["topic"]]
    text_ranks = _rank(text_rows, effective_query, "passage_id")
    atlas_ranks = _rank(image_rows, effective_query, "image_id")
    by_text = {row["passage_id"]: row for row in text_rows}
    by_atlas = {row["image_id"]: row for row in image_rows}
    source_urls = {row["source_id"]: row["url"] for row in kb["sources"]}
    selected_text = []
    used_chars = 0
    for hit in text_ranks:
        row = by_text[hit["passage_id"]]
        rendered = f"[{row['passage_id']}|{row['source_id']}] {row['text']}"
        if used_chars + len(rendered) > kb["retrieval"]["max_text_chars"]:
            continue
        selected_text.append(
            {**row, "source_url": source_urls[row["source_id"]], "score": hit["score"]}
        )
        used_chars += len(rendered)
        if len(selected_text) == kb["retrieval"]["max_text"]:
            break
    selected_atlas = (
        [
            {
                **by_atlas[atlas_ranks[0]["passage_id"]],
                "source_url": source_urls[by_atlas[atlas_ranks[0]["passage_id"]]["source_id"]],
                "score": atlas_ranks[0]["score"],
            }
        ]
        if atlas_ranks
        else []
    )
    return {
        "kb_version": kb["version"],
        "arguments": args.copy(),
        "effective_query": effective_query,
        "text_ranking": text_ranks,
        "atlas_ranking": atlas_ranks,
        "text_evidence": selected_text,
        "atlas_evidence": selected_atlas,
        "evidence_ids": [
            *(f"{row['passage_id']}|{row['source_id']}" for row in selected_text),
            *(f"{row['image_id']}|{row['source_id']}" for row in selected_atlas),
        ],
    }


def empty_evidence_packet(kb: dict[str, Any], args: dict[str, str]) -> dict[str, Any]:
    """Matched tool-call control: preserve the call, supply no medical evidence."""
    validate_tool_args(args)
    return {
        "kb_version": kb["version"],
        "arguments": args.copy(),
        "effective_query": "",
        "text_ranking": [],
        "atlas_ranking": [],
        "text_evidence": [],
        "atlas_evidence": [],
        "evidence_ids": [],
    }
