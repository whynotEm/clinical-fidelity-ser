"""Native two-stage lung observer shared by local v4 and web v5 evidence paths."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from clinical_fidelity.agent.luna16_tool_rag_v1 import (
    FINAL_INSTRUCTION,
    FINAL_SCHEMA,
    RAG_FINAL_INSTRUCTION,
    TASK_CORE,
    parse_final,
)
from clinical_fidelity.agent.luna16_visual_rag_v2 import (
    STAGE1_PROMPT,
    image,
    parse_call,
)
from clinical_fidelity.rag.luna16_tool_v1 import sha256_file

VERSION = "LUNA16_VISUAL_RAG_V4_DYNAMIC_REFERENCE_CASES"
FINAL_PROMPT = (
    "TARGET_CT: current patient image.\n"
    "REFERENCE_ATLAS images in the tool output are external teaching images.\n\n"
    f"{TASK_CORE}\n\n{FINAL_INSTRUCTION}\n{RAG_FINAL_INSTRUCTION}"
)
TOOL_SPEC = {
    "type": "function",
    "name": "search_lung_evidence",
    "description": (
        "Retrieve general lung CT medical evidence and other-patient teaching CTs; "
        "no target-case answers."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Brief open English medical question grounded in the visible CT.",
            },
            "visual_focus": {
                "type": "string",
                "description": "Brief visible-image observation; no abnormality is required.",
            },
        },
        "required": ["query", "visual_focus"],
        "additionalProperties": False,
    },
    "strict": True,
}


def base(config: dict[str, Any]) -> dict[str, Any]:
    if config["model"] != "gpt-6.1-terra" or config["detail"] != "original":
        raise ValueError("lung observer model or image setting changed")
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


def first_request(config: dict[str, Any], png: bytes) -> dict[str, Any]:
    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("target CT must be PNG")
    return {
        **base(config),
        "input": [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": STAGE1_PROMPT}, image(png)],
            }
        ],
        "tool_choice": "required",
    }


def second_request(
    config: dict[str, Any],
    first: dict[str, Any],
    response: dict[str, Any],
    retrieval: dict[str, Any],
    png: bytes,
    root: Path,
) -> dict[str, Any]:
    call, _ = parse_call(response)
    if first["input"][0]["content"][1] != image(png) or call not in response["output"]:
        raise ValueError("lung Stage 1 context or target CT changed")
    atlas = retrieval["atlas_evidence"]
    if len(atlas) != 3 or len({x["image_id"] for x in atlas}) != 3:
        raise ValueError("lung reference image count or identity changed")
    packet = {
        "kind": "TEXT_REFERENCE_AND_EXTERNAL_TEACHING_CT",
        "kb_version": retrieval["kb_version"],
        "reference_version": retrieval["reference_version"],
        "web_status": retrieval.get("web_status"),
        "text_references": [
            {
                "evidence_id": f"{x['passage_id']}|{x['source_id']}",
                "text": x["text"],
                "source_url": x["source_url"],
            }
            for x in retrieval["text_evidence"]
        ],
        "atlas_references": [
            {
                "evidence_id": f"{x['image_id']}|{x['source_id']}",
                "caption": x["caption"],
                "source_url": x["source_url"],
                "sha256": x["sha256"],
                "cosine_similarity": x.get("score"),
            }
            for x in atlas
        ],
    }
    content = [{"type": "input_text", "text": json.dumps(packet, ensure_ascii=True)}]
    for x in atlas:
        path = (root / x["local_path"]).resolve()
        if not path.is_relative_to(root.resolve()) or sha256_file(path) != x["sha256"]:
            raise ValueError("lung reference image hash changed")
        content.append(image(path.read_bytes()))
    body = base(config)
    body.update(
        {
            "input": [
                *copy.deepcopy(first["input"]),
                *copy.deepcopy(response["output"]),
                {"type": "function_call_output", "call_id": call["call_id"], "output": content},
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": FINAL_PROMPT},
                        image(png),
                    ],
                },
            ],
            "tool_choice": "none",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "luna16_nodule_final_v1",
                    "strict": True,
                    "schema": copy.deepcopy(FINAL_SCHEMA),
                }
            },
        }
    )
    return body


__all__ = [
    "STAGE1_PROMPT",
    "FINAL_PROMPT",
    "FINAL_SCHEMA",
    "TOOL_SPEC",
    "first_request",
    "second_request",
    "parse_call",
    "parse_final",
]
