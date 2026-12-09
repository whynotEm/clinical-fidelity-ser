"""LUNA16 one-shot and native function-call image observers, without network I/O."""

# ruff: noqa: E501  # Model-visible prompt strings are intentionally single expressions.

from __future__ import annotations

import base64
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from clinical_fidelity.rag.luna16_tool_v1 import TOPICS, sha256_file

LABELS = ("NoduleVisible", "NoVisibleNodule", "Uncertain")
TASK_CORE = (
    "Assess TARGET_CT, a single axial chest CT image displayed in a lung window.\n"
    "Decide whether a pulmonary nodule is visible in the displayed image.\n\n"
    "Choose:\n"
    "- NoduleVisible: a visible focal pulmonary nodular opacity, including a small "
    "solid or subsolid nodule.\n"
    "- NoVisibleNodule: no pulmonary nodule is seen in the displayed lungs.\n"
    "- Uncertain: the visible image does not support a reliable choice between "
    "these two categories.\n\n"
    "This is an image-level finding task, not a diagnosis of lung cancer.\n"
    "Base your answer on visible findings. Do not infer findings in unseen slices.\n"
    "A benign appearance or a recommendation for no follow-up does not mean "
    "that a nodule is absent. Missing clinical history alone is not a reason "
    "to choose Uncertain."
)
FINAL_INSTRUCTION = "Return the best-supported category and brief visual evidence."
STAGE1_INSTRUCTION = (
    "Inspect TARGET_CT and call search_lung_evidence once with a question grounded "
    "in the visible appearances or anatomical distinctions relevant to this task. "
    "This first step selects reference material; provide the classification after the tool result."
)
RAG_FINAL_INSTRUCTION = (
    "Use the retrieved material as reference knowledge. REFERENCE_ATLAS images "
    "belong to other cases. Base the classification on TARGET_CT. "
    "Cite only evidence IDs actually used."
)
NO_RAG_INSTRUCTION = "No external reference material is supplied. Set cited_evidence_ids to []."
FINAL_SCHEMA = {
    "type": "object",
    "properties": {
        "predicted_class": {"type": "string", "enum": list(LABELS)},
        "brief_visual_evidence": {"type": "string"},
        "cited_evidence_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["predicted_class", "brief_visual_evidence", "cited_evidence_ids"],
    "additionalProperties": False,
}
TOOL_NAME = "search_lung_evidence"
TOOL_SPEC = {
    "type": "function",
    "name": TOOL_NAME,
    "description": "Search source-attributed chest CT references and atlas images; no patient or study answers.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Specific English question about the visible chest CT.",
            },
            "topic": {"type": "string", "enum": list(TOPICS)},
            "visual_focus": {
                "type": "string",
                "description": "One brief visible-image observation.",
            },
        },
        "required": ["query", "topic", "visual_focus"],
        "additionalProperties": False,
    },
    "strict": True,
}


def _image(data: bytes, mime: str = "image/png") -> dict[str, str]:
    return {
        "type": "input_image",
        "image_url": f"data:{mime};base64,{base64.b64encode(data).decode()}",
        "detail": "original",
    }


def _base(config: dict[str, Any]) -> dict[str, Any]:
    if config["detail"] != "original":
        raise ValueError("image detail changed")
    return {
        "model": config["model"],
        "reasoning": {"effort": config["reasoning_effort"]},
        "temperature": config["temperature"],
        "max_output_tokens": config["max_output_tokens"],
        "store": False,
    }


def one_shot_request(config: dict[str, Any], png: bytes) -> dict[str, Any]:
    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("target must be PNG")
    return {
        **_base(config),
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"TARGET_CT: current image.\n\n{TASK_CORE}\n\n{FINAL_INSTRUCTION}\n{NO_RAG_INSTRUCTION}",
                    },
                    _image(png),
                ],
            }
        ],
        "tools": [],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "luna16_nodule_final_v1",
                "strict": True,
                "schema": copy.deepcopy(FINAL_SCHEMA),
            }
        },
    }


def first_request(config: dict[str, Any], png: bytes) -> dict[str, Any]:
    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("target must be PNG")
    return {
        **_base(config),
        "include": ["reasoning.encrypted_content"],
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"TARGET_CT: current image.\n\n{TASK_CORE}\n\n{STAGE1_INSTRUCTION}",
                    },
                    _image(png),
                ],
            }
        ],
        "tools": [copy.deepcopy(TOOL_SPEC)],
        "tool_choice": "required",
        "parallel_tool_calls": False,
    }


def parse_call(response: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    if response.get("status") != "completed":
        raise ValueError("first response not completed")
    calls = [x for x in response.get("output", []) if x.get("type") == "function_call"]
    if len(calls) != 1 or calls[0].get("name") != TOOL_NAME or not calls[0].get("call_id"):
        raise ValueError("expected one native lung tool call")
    try:
        args = json.loads(calls[0]["arguments"])
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid function arguments JSON") from exc
    from clinical_fidelity.rag.luna16_tool_v1 import validate_args

    if not isinstance(args, dict) or set(args) != {"query", "topic", "visual_focus"}:
        raise ValueError("invalid function argument keys")
    normalized = {
        "query": args["query"][:240] if isinstance(args["query"], str) else args["query"],
        "topic": args["topic"],
        "visual_focus": args["visual_focus"][:240]
        if isinstance(args["visual_focus"], str)
        else args["visual_focus"],
    }
    validate_args(normalized)
    return calls[0], normalized


def second_request(
    config: dict[str, Any],
    first: dict[str, Any],
    response: dict[str, Any],
    call: dict[str, Any],
    retrieval: dict[str, Any],
    png: bytes,
    root: Path,
) -> dict[str, Any]:
    if (
        first["store"] is not False
        or first["model"] != config["model"]
        or first["input"][0]["content"][1] != _image(png)
        or call not in response.get("output", [])
    ):
        raise ValueError("tool replay or target mismatch")
    references = {
        "kind": "TEXT_REFERENCE_AND_ATLAS_REFERENCE",
        "kb_version": retrieval["kb_version"],
        "text_references": [
            {
                "evidence_id": f"{r['passage_id']}|{r['source_id']}",
                "text": r["text"],
                "source_url": r["source_url"],
                "score": r["score"],
            }
            for r in retrieval["text_evidence"]
        ],
        "atlas_references": [
            {
                "evidence_id": f"{r['image_id']}|{r['source_id']}",
                "original_caption": r["original_caption"],
                "modality": r["modality"],
                "plane": r["plane"],
                "sha256": r["sha256"],
                "source_url": r["source_url"],
            }
            for r in retrieval["atlas_evidence"]
        ],
    }
    output = [{"type": "input_text", "text": json.dumps(references, ensure_ascii=True)}]
    for r in retrieval["atlas_evidence"]:
        atlas_path = (root / r["local_path"]).resolve()
        if sha256_file(atlas_path) != r["sha256"]:
            raise ValueError("atlas hash changed")
        output.append(_image(atlas_path.read_bytes(), r["mime_type"]))
    final = [
        {
            "type": "input_text",
            "text": f"TARGET_CT: current patient image.\nREFERENCE_ATLAS images in the tool output are external teaching images.\n\n{TASK_CORE}\n\n{FINAL_INSTRUCTION}\n{RAG_FINAL_INSTRUCTION}",
        },
        _image(png),
    ]
    return {
        **_base(config),
        "include": ["reasoning.encrypted_content"],
        "input": [
            *copy.deepcopy(first["input"]),
            *copy.deepcopy(response["output"]),
            {"type": "function_call_output", "call_id": call["call_id"], "output": output},
            {"role": "user", "content": final},
        ],
        "tools": [copy.deepcopy(TOOL_SPEC)],
        "tool_choice": "none",
        "parallel_tool_calls": False,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "luna16_nodule_final_v1",
                "strict": True,
                "schema": copy.deepcopy(FINAL_SCHEMA),
            }
        },
    }


def parse_final(response: dict[str, Any], allowed_ids: list[str]) -> dict[str, Any]:
    result = {
        "prediction": None,
        "semantic_status": "INVALID",
        "format_status": "INVALID",
        "citation_status": "UNKNOWN",
        "answer": None,
    }
    if response.get("status") != "completed":
        return result
    chunks = [
        b.get("text")
        for item in response.get("output", [])
        if item.get("type") == "message"
        for b in item.get("content", [])
        if b.get("type") == "output_text"
    ]
    if len(chunks) != 1 or not isinstance(chunks[0], str):
        return result
    try:
        answer = json.loads(chunks[0])
    except json.JSONDecodeError:
        return result
    if not isinstance(answer, dict) or answer.get("predicted_class") not in LABELS:
        return result
    result.update(prediction=answer["predicted_class"], semantic_status="PARSEABLE", answer=answer)
    citations = answer.get("cited_evidence_ids")
    if (
        set(answer) == set(FINAL_SCHEMA["required"])
        and isinstance(answer.get("brief_visual_evidence"), str)
        and answer["brief_visual_evidence"].strip()
        and isinstance(citations, list)
    ):
        result["format_status"] = "VALID"
    result["citation_status"] = (
        "VALID"
        if isinstance(citations, list)
        and all(isinstance(x, str) for x in citations)
        and len(citations) == len(set(citations))
        and set(citations) <= set(allowed_ids)
        else "INVALID"
    )
    return result


def request_fingerprint(body: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
