"""Stateless Responses function-call observer; no network calls in this module."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable

from clinical_fidelity.rag.kits23_tool_v1 import (
    TOPICS,
    empty_evidence_packet,
    search_renal_evidence,
    sha256_file,
)

VERSION = "TOOL_DRIVEN_MULTIMODAL_RAG_V1"
TOOL_NAME = "search_renal_evidence"
LABELS = ("TumorVisible", "NoVisibleTumor", "Uncertain")
STAGE1_PROMPT = (
    "TARGET_CT is the current unannotated full axial renal CT image. Observe only this image. "
    "Call search_renal_evidence exactly once for medical information relevant to a visible "
    "renal structure or a normal explanation. Choose the query, topic, and brief visual_focus "
    "from what is actually visible. A normal-looking image may motivate an anatomy or normal "
    "variant query. At this tool-selection step, do not classify the image; final classification "
    "will follow the tool result. Do not infer pathology, unshown slices, or measured HU."
)
FINAL_PROMPT = "\n\n".join(
    (
        "Assess the current unannotated axial renal CT image for a visible renal "
        "tumor-like focal mass.",
        "Return TumorVisible, NoVisibleTumor, or Uncertain.",
        "TumorVisible means a target renal mass-like finding is visible on this slice; "
        "it does not require histological or malignant confirmation.",
        "NoVisibleTumor means the renal region is evaluable but no target mass-like "
        "finding is identified on this slice.",
        "Uncertain means the visible image evidence does not support either "
        "classification or the relevant renal region cannot be evaluated.",
        "Use retrieved medical references only when they apply to the visible image. "
        "Atlas images are general references, not images of this patient. Do not infer "
        "unseen slices, measured HU values, pathology, or unprovided clinical history.",
        "Base the final classification on the current CT image. Give brief visible "
        "evidence and cite only retrieved references actually used.",
    )
)
TOOL_PARAMETERS = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "Specific English medical search query about the current visible image.",
        },
        "topic": {"type": "string", "enum": list(TOPICS)},
        "visual_focus": {
            "type": "string",
            "description": (
                "One short visible-image observation, including no focal finding "
                "when appropriate."
            ),
        },
    },
    "required": ["query", "topic", "visual_focus"],
    "additionalProperties": False,
}
TOOL_SPEC = {
    "type": "function",
    "name": TOOL_NAME,
    "description": (
        "Search source-attributed renal anatomy and CT reference text and atlas "
        "images; no case answers."
    ),
    "parameters": TOOL_PARAMETERS,
    "strict": True,
}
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


def _data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _base_request(config: dict[str, Any]) -> dict[str, Any]:
    if config["observer"] != VERSION or config["detail"] != "original":
        raise ValueError("observer configuration changed")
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
    """Construct the first real function-calling request, with only the target CT."""
    if not target_png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("target image must be a PNG")
    request = _base_request(config)
    request.update(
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
    return request


def parse_function_call(response: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Accept exactly one native function_call item, never a text/JSON imitation."""
    if response.get("status") != "completed" or not isinstance(response.get("output"), list):
        raise ValueError("first response incomplete")
    calls = [item for item in response["output"] if item.get("type") == "function_call"]
    if len(calls) != 1 or calls[0].get("name") != TOOL_NAME:
        raise ValueError("expected exactly one native search_renal_evidence call")
    call = calls[0]
    if not isinstance(call.get("call_id"), str) or not call["call_id"]:
        raise ValueError("function call_id missing")
    try:
        args = json.loads(call["arguments"])
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("function arguments are not valid JSON") from exc
    if not isinstance(args, dict):
        raise ValueError("function arguments must be an object")
    # The local retriever validates exact keys, types, enums, and character caps.
    return call, args


def _tool_content(
    retrieval: dict[str, Any], project_root: Path, atlas_transport: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    text_rows = [
        {
            "evidence_id": f"{row['passage_id']}|{row['source_id']}",
            "text": row["text"],
            "source_url": row["source_url"],
            "score": row["score"],
        }
        for row in retrieval["text_evidence"]
    ]
    atlas_rows = [
        {
            "evidence_id": f"{row['image_id']}|{row['source_id']}",
            "original_caption": row["original_caption"],
            "modality": row["modality"],
            "plane": row["plane"],
            "source_url": row["source_url"],
            "sha256": row["sha256"],
            "score": row["score"],
        }
        for row in retrieval["atlas_evidence"]
    ]
    payload = {
        "kind": "TEXT_REFERENCE_AND_ATLAS_REFERENCE",
        "kb_version": retrieval["kb_version"],
        "text_references": text_rows,
        "atlas_references": atlas_rows,
    }
    content = [{"type": "input_text", "text": json.dumps(payload, ensure_ascii=True)}]
    extra: list[dict[str, Any]] = []
    if atlas_rows:
        row = retrieval["atlas_evidence"][0]
        path = (project_root / row["local_path"]).resolve()
        if sha256_file(path) != row["sha256"]:
            raise ValueError("atlas bytes changed after KB validation")
        image_item = {
            "type": "input_image",
            "image_url": _data_url(path.read_bytes(), row["mime_type"]),
            "detail": "original",
        }
        if atlas_transport == "function_output":
            content.append(image_item)
        elif atlas_transport == "separate_input_image":
            extra.append(image_item)
        else:
            raise ValueError("unsupported atlas transport")
    return content, extra


def second_request(
    config: dict[str, Any],
    first_body: dict[str, Any],
    first_response: dict[str, Any],
    call: dict[str, Any],
    retrieval: dict[str, Any],
    target_png: bytes,
    project_root: Path,
    atlas_transport: str = "function_output",
) -> dict[str, Any]:
    """Replay all first response items plus matching tool output with store=false."""
    if first_body["store"] is not False or first_response.get("status") != "completed":
        raise ValueError("stateless first response not complete")
    if first_body["model"] != config["model"] or first_body["input"][0]["content"][1][
        "image_url"
    ] != _data_url(target_png, "image/png"):
        raise ValueError("Stage 1 and Stage 2 target image or model mismatch")
    if call not in first_response["output"] or call.get("call_id") is None:
        raise ValueError("call does not belong to first response")
    content, extra = _tool_content(retrieval, project_root, atlas_transport)
    final_content = [
        {
            "type": "input_text",
            "text": "TARGET_CT: current patient image. "
            "ATLAS_REFERENCE images, if provided, are external educational examples.\n\n"
            + FINAL_PROMPT,
        },
        {
            "type": "input_image",
            "image_url": _data_url(target_png, "image/png"),
            "detail": config["detail"],
        },
    ]
    if extra:
        final_content.insert(
            1,
            {
                "type": "input_text",
                "text": "ATLAS_REFERENCE follows; " "this is not the current patient CT.",
            },
        )
        final_content[2:2] = extra
    request = _base_request(config)
    request.update(
        {
            "input": [
                *copy.deepcopy(first_body["input"]),
                *copy.deepcopy(first_response["output"]),
                {"type": "function_call_output", "call_id": call["call_id"], "output": content},
                {"role": "user", "content": final_content},
            ],
            "tool_choice": "none",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "kits23_tool_rag_v1_final",
                    "strict": True,
                    "schema": copy.deepcopy(FINAL_SCHEMA),
                }
            },
        }
    )
    return request


def matched_second_requests(
    config: dict[str, Any],
    kb: dict[str, Any],
    first_body: dict[str, Any],
    first_response: dict[str, Any],
    target_png: bytes,
    project_root: Path,
) -> dict[str, dict[str, Any]]:
    """Build RAG and No-RAG final requests from the identical first observation."""
    call, args = parse_function_call(first_response)
    packets = {
        "Dynamic-RAG": search_renal_evidence(kb, args),
        "Matched-No-RAG": empty_evidence_packet(kb, args),
    }
    return {
        mode: {
            "retrieval": packet,
            "request": second_request(
                config,
                first_body,
                first_response,
                call,
                packet,
                target_png,
                project_root,
                atlas_transport=config["atlas_transport"],
            ),
        }
        for mode, packet in packets.items()
    }


def parse_final_response(response: dict[str, Any], retrieval: dict[str, Any]) -> dict[str, Any]:
    """Keep semantic, format, citation, and request states separate."""
    result = {
        "request_status": response.get("status", "UNKNOWN"),
        "semantic_status": "INVALID",
        "format_status": "INVALID",
        "citation_status": "UNKNOWN",
        "prediction": None,
    }
    if response.get("status") != "completed":
        return result
    chunks = [
        block.get("text")
        for item in response.get("output", [])
        if item.get("type") == "message"
        for block in item.get("content", [])
        if block.get("type") == "output_text"
    ]
    if len(chunks) != 1 or not isinstance(chunks[0], str):
        return result
    try:
        answer = json.loads(chunks[0])
    except json.JSONDecodeError:
        return result
    if not isinstance(answer, dict) or answer.get("predicted_class") not in LABELS:
        return result
    result["prediction"] = answer["predicted_class"]
    result["semantic_status"] = "PARSEABLE"
    cited = answer.get("cited_evidence_ids")
    if (
        set(answer) == set(FINAL_SCHEMA["required"])
        and isinstance(answer.get("brief_visual_evidence"), str)
        and answer["brief_visual_evidence"].strip()
        and isinstance(cited, list)
    ):
        result["format_status"] = "VALID"
    if isinstance(cited, list) and all(isinstance(value, str) for value in cited):
        allowed = set(retrieval["evidence_ids"])
        result["citation_status"] = (
            "VALID" if len(set(cited)) == len(cited) and set(cited) <= allowed else "INVALID"
        )
    else:
        result["citation_status"] = "INVALID"
    result["answer"] = answer
    return result


def cost_from_usage(response: dict[str, Any], prices: dict[str, float]) -> float | None:
    """Actual usage-priced estimate; a missing usage remains unknown, never zero."""
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return None
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    details = usage.get("input_tokens_details") or {}
    if not isinstance(details, dict):
        return None
    cached = details.get("cached_tokens", 0)
    if not all(isinstance(x, int) and x >= 0 for x in (input_tokens, output_tokens, cached)):
        return None
    if cached > input_tokens:
        return None
    return (
        (input_tokens - cached) * prices["input_per_million"]
        + cached * prices["cached_input_per_million"]
        + output_tokens * prices["output_per_million"]
    ) / 1_000_000


def request_fingerprint(request: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
            "utf-8"
        )
    ).hexdigest()


class JsonlAudit:
    """Append and fsync each request transition without saving image base64 or keys."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(descriptor)

    def __call__(self, event: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as destination:
            destination.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
            destination.flush()
            os.fsync(destination.fileno())


def run_tool_observer(
    config: dict[str, Any],
    kb: dict[str, Any],
    target_png: bytes,
    project_root: Path,
    send: Callable[[dict[str, Any]], dict[str, Any]],
    mode: str = "Dynamic-RAG",
    audit: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run two requests and one native local function call; injectable send enables mocks."""
    if mode not in ("Dynamic-RAG", "Matched-No-RAG"):
        raise ValueError("unsupported observer mode")
    events: list[dict[str, Any]] = []

    def record(event: dict[str, Any]) -> None:
        events.append(event)
        if audit is not None:
            audit(event)

    first = first_request(config, target_png)
    record(
        {
            "event": "REQUEST_STARTED",
            "stage": 1,
            "sha256": request_fingerprint(first),
            "target_sha256": hashlib.sha256(target_png).hexdigest(),
        }
    )
    try:
        first_response = send(first)
    except Exception as exc:
        record({"event": "OUTCOME_UNKNOWN", "stage": 1, "error_type": type(exc).__name__})
        return {"events": events, "request_count": 1, "status": "OUTCOME_UNKNOWN"}
    record(
        {
            "event": "RESPONSE_RECEIVED",
            "stage": 1,
            "response": first_response,
            "actual_model": first_response.get("model"),
            "usage_cost_estimate_usd": cost_from_usage(first_response, config["prices_usd"]),
        }
    )
    try:
        call, args = parse_function_call(first_response)
        retrieval = (
            search_renal_evidence(kb, args)
            if mode == "Dynamic-RAG"
            else empty_evidence_packet(kb, args)
        )
    except ValueError as exc:
        record({"event": "TECHNICAL_INVALID", "stage": 1, "reason": str(exc)})
        return {"events": events, "request_count": 1, "status": "TECHNICAL_INVALID"}
    record({"event": "RETRIEVAL_COMPLETED", "tool_call": call, "retrieval": retrieval})
    try:
        second = second_request(
            config,
            first,
            first_response,
            call,
            retrieval,
            target_png,
            project_root,
            atlas_transport=config["atlas_transport"],
        )
    except ValueError as exc:
        record({"event": "TECHNICAL_INVALID", "stage": 2, "reason": str(exc)})
        return {"events": events, "request_count": 1, "status": "TECHNICAL_INVALID"}
    record(
        {
            "event": "REQUEST_STARTED",
            "stage": 2,
            "sha256": request_fingerprint(second),
            "target_sha256": hashlib.sha256(target_png).hexdigest(),
            "atlas_sha256": [row["sha256"] for row in retrieval["atlas_evidence"]],
        }
    )
    try:
        second_response = send(second)
    except Exception as exc:
        record({"event": "OUTCOME_UNKNOWN", "stage": 2, "error_type": type(exc).__name__})
        return {"events": events, "request_count": 2, "status": "OUTCOME_UNKNOWN"}
    record(
        {
            "event": "RESPONSE_RECEIVED",
            "stage": 2,
            "response": second_response,
            "actual_model": second_response.get("model"),
            "usage_cost_estimate_usd": cost_from_usage(second_response, config["prices_usd"]),
        }
    )
    parsed = parse_final_response(second_response, retrieval)
    prices = config["prices_usd"]
    costs = [cost_from_usage(item, prices) for item in (first_response, second_response)]
    return {
        "events": events,
        "request_count": 2,
        "retrieval_count": 1 if mode == "Dynamic-RAG" else 0,
        "status": "COMPLETED" if parsed["semantic_status"] == "PARSEABLE" else "TECHNICAL_INVALID",
        "result": parsed,
        "cost_estimate_usd": sum(costs) if all(cost is not None for cost in costs) else None,
    }
