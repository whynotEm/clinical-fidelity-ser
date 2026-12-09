"""Shared Stage 1, two matched lung Stage 2 requests with or without references."""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path
from typing import Any

from clinical_fidelity.agent.luna16_tool_rag_v1 import FINAL_SCHEMA, LABELS, parse_final
from clinical_fidelity.rag.luna16_tool_v1 import sha256_file
from clinical_fidelity.rag.luna16_visual_v2 import REFERENCE_IDS, validate_arguments

VERSION = "LUNA16_VISUAL_RAG_V2"
TOOL_NAME = "search_lung_evidence"
EMPTY_TOOL_RESULT = "No external reference material is provided in this control condition."
STAGE1_PROMPT = (
    "TARGET_CT is the current unannotated full axial chest CT image displayed in a lung window. "
    "Observe the visible lung structures without assuming that a nodule or any other finding "
    "is present. Call search_lung_evidence exactly once with a brief, open English medical "
    "question grounded in this image; it may concern a focal opacity, normal vessels, pleura, "
    "anatomy, or another plausible explanation. State your visual focus briefly. Do not classify "
    "at this step. Do not infer findings from unseen slices, pathology, or unprovided history."
)
FINAL_PROMPT = "\n\n".join(
    (
        "Assess only the TARGET CT image. Determine whether a pulmonary nodule is visibly "
        "present on this axial slice. This is a finding-presence task, not a diagnosis of lung "
        "cancer or an assessment of malignancy.",
        "Choose one label:\n"
        "- NoduleVisible: a pulmonary nodule is visibly present.\n"
        "- NoVisibleNodule: the evaluable lung regions show no visible pulmonary nodule "
        "on this slice.\n"
        "- Uncertain: the image does not allow you to resolve whether a pulmonary nodule "
        "is present or absent, including an ambiguous focal structure that cannot be "
        "distinguished from a nodule mimic.",
        "Uncertain concerns nodule presence, not histology, malignancy, prognosis, or follow-up "
        "recommendations. Missing clinical history, pathology, or other CT slices alone does "
        "not require Uncertain. Do not assume that nodules are the only possible abnormality.",
        "Any supplied text or teaching images are general references from other patients, not "
        "the answer for the target image. Base the classification on the TARGET CT image. "
        "Cite only supplied evidence actually used, and use an empty citation list when none "
        "is used.",
        "Return predicted_class, brief_visual_evidence, and cited_evidence_ids as JSON. "
        "If Uncertain, state the specific visual ambiguity briefly in brief_visual_evidence.",
    )
)
TOOL_SPEC = {
    "type": "function",
    "name": TOOL_NAME,
    "description": (
        "Search source-attributed general lung CT text and teaching images; "
        "no target-case answers."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Brief open English medical question grounded in this visible CT image."
                ),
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


def image(data: bytes) -> dict[str, str]:
    return {
        "type": "input_image",
        "image_url": "data:image/png;base64," + base64.b64encode(data).decode("ascii"),
        "detail": "original",
    }


def base(config: dict[str, Any]) -> dict[str, Any]:
    if (
        config["observer"] != VERSION
        or config["model"] != "gpt-6.1-terra"
        or config["detail"] != "original"
    ):
        raise ValueError("LUNA16 Visual-RAG v2 model or observer changed")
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
        raise ValueError("target must be PNG")
    return {
        **base(config),
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": STAGE1_PROMPT},
                    image(target_png),
                ],
            }
        ],
        "tool_choice": "required",
    }


def parse_call(response: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    if response.get("status") != "completed" or not isinstance(response.get("output"), list):
        raise ValueError("Stage 1 response incomplete")
    calls = [item for item in response["output"] if item.get("type") == "function_call"]
    if len(calls) != 1 or calls[0].get("name") != TOOL_NAME or not calls[0].get("call_id"):
        raise ValueError("expected exactly one native lung function call")
    try:
        args = json.loads(calls[0]["arguments"])
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("lung function arguments are invalid JSON") from exc
    validate_arguments(args)
    return calls[0], args


def second_request(
    config: dict[str, Any],
    first: dict[str, Any],
    first_response: dict[str, Any],
    retrieval: dict[str, Any],
    target_png: bytes,
    root: Path,
    *,
    evidence: bool,
) -> dict[str, Any]:
    call, _ = parse_call(first_response)
    if (
        first.get("store") is not False
        or first.get("model") != config["model"]
        or first["input"][0]["content"][1] != image(target_png)
        or call not in first_response["output"]
    ):
        raise ValueError("tool replay or TARGET_CT bytes changed")
    if evidence:
        atlas = retrieval["atlas_evidence"]
        if tuple(item["image_id"] for item in atlas) != REFERENCE_IDS:
            raise ValueError("fixed teaching CTs changed")
        packet = {
            "kind": "TEXT_REFERENCE_AND_EXTERNAL_TEACHING_CT",
            "kb_version": retrieval["kb_version"],
            "reference_version": retrieval["reference_version"],
            "text_references": [
                {
                    "evidence_id": f"{item['passage_id']}|{item['source_id']}",
                    "text": item["text"],
                    "source_url": item["source_url"],
                    "score": item["score"],
                }
                for item in retrieval["text_evidence"]
            ],
            "atlas_references": [
                {
                    "evidence_id": f"{item['image_id']}|{item['source_id']}",
                    "caption": item["caption"],
                    "source_url": item["source_url"],
                    "sha256": item["sha256"],
                }
                for item in atlas
            ],
        }
        content: list[dict[str, str]] = [
            {"type": "input_text", "text": json.dumps(packet, ensure_ascii=True)}
        ]
        for item in atlas:
            path = (root / item["local_path"]).resolve()
            if not path.is_relative_to(root.resolve()) or sha256_file(path) != item["sha256"]:
                raise ValueError("teaching CT bytes changed")
            content.append(image(path.read_bytes()))
        tool_result: str | list[dict[str, str]] = content
    else:
        tool_result = EMPTY_TOOL_RESULT
    body = base(config)
    body.update(
        {
            "input": [
                *copy.deepcopy(first["input"]),
                *copy.deepcopy(first_response["output"]),
                {
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": tool_result,
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "TARGET_CT: current image.\n\n" + FINAL_PROMPT,
                        },
                        image(target_png),
                    ],
                },
            ],
            "tool_choice": "none",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "luna16_visual_rag_v2_final",
                    "strict": True,
                    "schema": copy.deepcopy(FINAL_SCHEMA),
                }
            },
        }
    )
    return body


__all__ = [
    "VERSION",
    "STAGE1_PROMPT",
    "FINAL_PROMPT",
    "TOOL_SPEC",
    "FINAL_SCHEMA",
    "LABELS",
    "EMPTY_TOOL_RESULT",
    "first_request",
    "parse_call",
    "second_request",
    "parse_final",
]
