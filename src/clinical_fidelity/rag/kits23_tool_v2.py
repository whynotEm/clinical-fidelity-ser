"""Full-corpus, topic-neutral KiTS23 evidence selection for Tool-RAG v2."""

from __future__ import annotations

from typing import Any

from clinical_fidelity.rag.kits23_tool_v1 import _rank, validate_tool_args

VERSION = "KITS23_TOOL_RAG_V2_FULL_CORPUS"
RETRIEVAL = {"max_text": 5, "max_atlas": 2, "max_text_chars": 8000}
NORMAL_TOPICS = {"anatomy", "normal_variant"}
MASS_TOPICS = {"mass_morphology"}


def _balanced_hits(
    ranked: list[dict[str, Any]],
    rows: dict[str, dict[str, Any]],
    *,
    limit: int,
    char_limit: int | None = None,
) -> list[dict[str, Any]]:
    """Offer positive-score normal and mass evidence, then globally ranked hits."""
    choices = []
    for topic_set in (NORMAL_TOPICS, MASS_TOPICS):
        first = next((hit for hit in ranked if rows[hit["passage_id"]]["topic"] in topic_set), None)
        if first is not None:
            choices.append(first)
    choices.extend(ranked)
    selected: dict[str, dict[str, Any]] = {}
    used_chars = 0
    for hit in choices:
        evidence_id = hit["passage_id"]
        if evidence_id in selected:
            continue
        row = rows[evidence_id]
        rendered = f"[{evidence_id}|{row['source_id']}] {row.get('text', '')}"
        if char_limit is not None and used_chars + len(rendered) > char_limit:
            continue
        selected[evidence_id] = hit
        used_chars += len(rendered)
        if len(selected) >= limit:
            break
    return sorted(selected.values(), key=lambda item: (-item["score"], item["passage_id"]))


def search_renal_evidence_v2(
    kb: dict[str, Any], args: dict[str, str], settings: dict[str, int] = RETRIEVAL
) -> dict[str, Any]:
    """Use the model's topic only as logged intent, never as a corpus filter."""
    validate_tool_args(args)
    if settings != RETRIEVAL:
        raise ValueError("v2 retrieval ceiling differs from frozen protocol")
    effective_query = f"{args['query'].strip()} {args['visual_focus'].strip()}".strip()
    text_rows = {row["passage_id"]: row for row in kb["passages"]}
    atlas_rows = {row["image_id"]: row for row in kb["atlas"]}
    text_ranking = _rank(kb["passages"], effective_query, "passage_id")
    atlas_ranking = _rank(kb["atlas"], effective_query, "image_id")
    text_hits = _balanced_hits(
        text_ranking,
        text_rows,
        limit=settings["max_text"],
        char_limit=settings["max_text_chars"],
    )
    atlas_hits = _balanced_hits(atlas_ranking, atlas_rows, limit=settings["max_atlas"])
    source_urls = {row["source_id"]: row["url"] for row in kb["sources"]}
    texts = [
        {
            **text_rows[hit["passage_id"]],
            "source_url": source_urls[text_rows[hit["passage_id"]]["source_id"]],
            "score": hit["score"],
        }
        for hit in text_hits
    ]
    atlas = [
        {
            **atlas_rows[hit["passage_id"]],
            "source_url": source_urls[atlas_rows[hit["passage_id"]]["source_id"]],
            "score": hit["score"],
        }
        for hit in atlas_hits
    ]
    return {
        "kb_version": kb["version"],
        "retriever_version": VERSION,
        "arguments": args.copy(),
        "effective_query": effective_query,
        "text_ranking": text_ranking,
        "atlas_ranking": atlas_ranking,
        "text_evidence": texts,
        "atlas_evidence": atlas,
        "evidence_ids": [
            *(f"{row['passage_id']}|{row['source_id']}" for row in texts),
            *(f"{row['image_id']}|{row['source_id']}" for row in atlas),
        ],
    }
