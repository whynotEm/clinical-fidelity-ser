"""KiTS23 visual RAG v3: one native open-query tool call and fixed CT teaching images."""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path
from typing import Any

from clinical_fidelity.agent.kits23_tool_rag_v1 import FINAL_PROMPT, FINAL_SCHEMA
from clinical_fidelity.rag.kits23_tool_v1 import sha256_file
from clinical_fidelity.rag.kits23_visual_v3 import REFERENCE_IDS, validate_arguments

VERSION = "TOOL_DRIVEN_VISUAL_RAG_V3"
TOOL_NAME = "search_renal_evidence"
STAGE1_PROMPT = (
    "TARGET_CT is the current unannotated full axial renal CT image. Observe the visible "
    "renal and surrounding structures without assuming that any particular finding is present. "
    "Call search_renal_evidence exactly once with an open English medical question chosen "
    "from your observation. The question may concern a focal mass, a cyst, normal anatomy, "
    "a normal variant, the collecting system, or another plausible visible explanation. "
    "Describe your visual focus briefly. Do not classify at this step, and do not infer "
    "unseen slices, measured HU values, pathology, or unprovided history."
)
FINAL_PROMPT_V3 = (
    FINAL_PROMPT + "\n\nThe three KiTS23 teaching CTs in the tool result are from other patients; "
    "REF_B and REF_C show the same teaching slice, with its lesion outlined only in REF_C. "
    "They do not reveal the target CT's category or lesion location. Consider retrieved "
    "references only if they apply; you may retain or revise any initial visual impression."
)
TOOL_PARAMETERS = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": (
                "An open English medical search question grounded in this image's "
                "visible structures."
            ),
        },
        "visual_focus": {
            "type": "string",
            "description": (
                "A brief observation about the current image; " "no abnormality is required."
            ),
        },
    },
    "required": ["query", "visual_focus"],
    "additionalProperties": False,
}
TOOL_SPEC = {
    "type": "function",
    "name": TOOL_NAME,
    "description": (
        "Search general renal CT teaching text; return three fixed external "
        "KiTS23 reference CTs."
    ),
    "parameters": TOOL_PARAMETERS,
    "strict": True,
}


def _data_url(data: bytes, mime_type: str) -> str:
    return f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"


def _base_request(config: dict[str, Any]) -> dict[str, Any]:
    if config["observer"] != VERSION or config["detail"] != "original":
        raise ValueError("v3 observer configuration mismatch")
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


def parse_function_call(response: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    if response.get("status") != "completed" or not isinstance(response.get("output"), list):
        raise ValueError("v3 Stage 1 response incomplete")
    calls = [row for row in response["output"] if row.get("type") == "function_call"]
    if len(calls) != 1 or calls[0].get("name") != TOOL_NAME or not calls[0].get("call_id"):
        raise ValueError("expected exactly one native v3 search call")
    call = calls[0]
    try:
        args = json.loads(call["arguments"])
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("v3 function call arguments are invalid JSON") from exc
    validate_arguments(args)
    return call, args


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
        raise ValueError("v3 Stage 1 context, model or target CT mismatched")
    atlas = retrieval["atlas_evidence"]
    if tuple(row["image_id"] for row in atlas) != REFERENCE_IDS:
        raise ValueError("v3 three-reference teaching set changed")
    tool_payload = {
        "kind": "TEXT_REFERENCE_AND_EXTERNAL_TEACHING_CT",
        "kb_version": retrieval["kb_version"],
        "reference_version": retrieval["reference_version"],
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
            raise ValueError("v3 teaching CT bytes changed")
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
                                "TARGET_CT: current patient image. ATLAS_REFERENCE: "
                                "three other-patient teaching CTs in the tool result.\n\n"
                                + FINAL_PROMPT_V3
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
