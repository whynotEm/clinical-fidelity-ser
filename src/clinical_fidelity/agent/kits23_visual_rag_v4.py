"""Native function-call observer with dynamic other-patient CT references."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from clinical_fidelity.agent.kits23_tool_rag_v1 import FINAL_PROMPT, FINAL_SCHEMA
from clinical_fidelity.agent.kits23_visual_rag_v3 import (
    STAGE1_PROMPT,
    TOOL_PARAMETERS,
    _data_url,
)
from clinical_fidelity.agent.kits23_visual_rag_v3 import (
    parse_function_call as _parse_v3_function_call,
)
from clinical_fidelity.rag.kits23_tool_v1 import sha256_file

VERSION = "TOOL_DRIVEN_VISUAL_RAG_V4_DYNAMIC_REFERENCE_CASES"
TOOL_SPEC = {
    "type": "function",
    "name": "search_renal_evidence",
    "description": (
        "Search general renal CT teaching text and select similar other-patient "
        "unannotated KiTS23 reference CTs by image similarity."
    ),
    "parameters": copy.deepcopy(TOOL_PARAMETERS),
    "strict": True,
}
FINAL_PROMPT_V4 = (
    FINAL_PROMPT
    + "\n\nThe three retrieved KiTS23 teaching CTs in the tool result are from "
    "other patients, each with a separate reference label. They do not reveal "
    "the target CT's category or lesion location. Consider retrieved references "
    "only if they apply; you may retain or revise any initial visual impression."
)


def parse_function_call(response: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """The v3 native-call validation and open-query schema remain unchanged."""
    return _parse_v3_function_call(response)


def _base_request(config: dict[str, Any]) -> dict[str, Any]:
    if config["observer"] != VERSION or config["detail"] != "original":
        raise ValueError("v4 observer configuration mismatch")
    return {
        "model": config["model"],
        "reasoning": {"effort": config["reasoning_effort"]},
        "temperature": config["temperature"],
        "max_output_tokens": config["max_output_tokens"],
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "tools": [copy.deepcopy(TOOL_SPEC)],
        "parallel_tool_calls": False,
    }


def first_request(config: dict[str, Any], target_png: bytes) -> dict[str, Any]:
    if not target_png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("target image must be a PNG")
    body = _base_request(config)
    body.update(
        {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": STAGE1_PROMPT},
                        {
                            "type": "input_image",
                            "image_url": _data_url(target_png, "image/png"),
                            "detail": config["detail"],
                        },
                    ],
                }
            ],
            "tool_choice": "required",
        }
    )
    return body


def second_request(
    config: dict[str, Any],
    first_body: dict[str, Any],
    first_response: dict[str, Any],
    call: dict[str, Any],
    retrieval: dict[str, Any],
    target_png: bytes,
    project_root: Path,
) -> dict[str, Any]:
    if (
        first_body["store"] is not False
        or first_response.get("status") != "completed"
        or call not in first_response["output"]
        or first_body["model"] != config["model"]
        or first_body["input"][0]["content"][1]["image_url"] != _data_url(target_png, "image/png")
    ):
        raise ValueError("v4 Stage 1 context, model or target CT mismatched")
    atlas = retrieval["atlas_evidence"]
    if len(atlas) != 3 or len({row["image_id"] for row in atlas}) != 3:
        raise ValueError("v4 image retrieval must return three distinct references")
    tool_payload = {
        "kind": "TEXT_REFERENCE_AND_DYNAMIC_OTHER_PATIENT_CT",
        "kb_version": retrieval["kb_version"],
        "reference_version": retrieval["reference_version"],
        "encoder_id": retrieval["encoder_id"],
        "text_references": [
            {
                "evidence_id": f"{row['passage_id']}|{row['source_id']}",
                "text": row["text"],
                "source_url": row["source_url"],
                "score": row["score"],
            }
            for row in retrieval["text_evidence"]
        ],
        "atlas_references": [
            {
                "evidence_id": f"{row['image_id']}|{row['source_id']}",
                "caption": row["original_caption"],
                "source_url": row["source_url"],
                "sha256": row["sha256"],
                "cosine_similarity": row["score"],
            }
            for row in atlas
        ],
    }
    contents: list[dict[str, Any]] = [
        {"type": "input_text", "text": json.dumps(tool_payload, ensure_ascii=True)}
    ]
    root = project_root.resolve()
    for row in atlas:
        path = (root / row["local_path"]).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != row["sha256"]:
            raise ValueError("v4 retrieved CT image bytes changed")
        contents.append(
            {
                "type": "input_image",
                "image_url": _data_url(path.read_bytes(), row["mime_type"]),
                "detail": "original",
            }
        )
    body = _base_request(config)
    body.update(
        {
            "input": [
                *copy.deepcopy(first_body["input"]),
                *copy.deepcopy(first_response["output"]),
                {"type": "function_call_output", "call_id": call["call_id"], "output": contents},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "TARGET_CT: current patient image. ATLAS_REFERENCE: three "
                                "separate other-patient teaching CTs in the tool result.\n\n"
                                + FINAL_PROMPT_V4
                            ),
                        },
                        {
                            "type": "input_image",
                            "image_url": _data_url(target_png, "image/png"),
                            "detail": config["detail"],
                        },
                    ],
                },
            ],
            "tool_choice": "none",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "kits23_visual_rag_v3_final",
                    "strict": True,
                    "schema": copy.deepcopy(FINAL_SCHEMA),
                }
            },
        }
    )
    return body
