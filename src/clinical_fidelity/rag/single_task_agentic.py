"""Frozen B v3 medical text and teaching atlas for an optional native tool call."""

from __future__ import annotations

from typing import Any

from clinical_fidelity.rag.anatomy_guideline_b_v2 import retrieve as retrieve_text

VERSION = "SINGLE_TASK_AGENTIC_GUIDELINE_ATLAS_V1"


def validate_arguments(resources: dict[str, Any], args: Any) -> dict[str, Any]:
    if not isinstance(args, dict) or set(args) != {"query", "atlas_ids", "relevant_topics"}:
        raise ValueError("native medical tool argument keys changed")
    query = args["query"]
    topics = args["relevant_topics"]
    if not isinstance(query, str) or not 0 < len(query.strip()) <= 240:
        raise ValueError("medical query must be a brief nonempty English question")
    if (
        not isinstance(topics, list)
        or len(topics) > 3
        or any(not isinstance(topic, str) or not 0 < len(topic.strip()) <= 64 for topic in topics)
    ):
        raise ValueError("relevant_topics must contain at most three brief topics")
    ids = args["atlas_ids"]
    allowed = {row["atlas_id"] for row in resources["atlas"]["figures"]}
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= 2
        or any(not isinstance(value, str) for value in ids)
        or len(set(ids)) != len(ids)
        or not set(ids) <= allowed
    ):
        raise ValueError("select one or two distinct frozen teaching atlas IDs")
    return args


def retrieve(resources: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
    """Use topics as ranking words, never as a corpus filter or a class hint."""
    validate_arguments(resources, args)
    text = retrieve_text(
        resources["medical"],
        {"query": args["query"], "visual_focus": " ".join(args["relevant_topics"])},
    )
    selected = [
        next(row for row in resources["atlas"]["figures"] if row["atlas_id"] == atlas_id)
        for atlas_id in args["atlas_ids"]
    ]
    atlas = [
        {
            "image_id": row["atlas_id"],
            "source_id": row["source_id"],
            "source_url": row["source_url"],
            "caption": row["model_caption"],
            "path": row["path"],
            "sha256": row["sha256"],
            "mime_type": row["mime_type"],
            "image_type": row["image_type"],
        }
        for row in selected
    ]
    return {
        **text,
        "retriever_version": VERSION,
        "atlas_version": resources["atlas"]["version"],
        "arguments": args.copy(),
        "atlas_evidence": atlas,
        "evidence_ids": [
            *(f"{row['entry_id']}|{row['source_id']}" for row in text["text_evidence"]),
            *(f"{row['image_id']}|{row['source_id']}" for row in atlas),
        ],
    }
