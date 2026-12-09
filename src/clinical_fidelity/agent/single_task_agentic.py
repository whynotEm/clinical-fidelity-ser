"""One CT classification task with an optional native medical evidence function."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from clinical_fidelity.agent import anatomy_guideline_b_v3 as prior
from clinical_fidelity.agent.kits23_one_shot import PROMPT as RENAL_ONE_SHOT
from clinical_fidelity.agent.kits23_tool_rag_v1 import parse_final_response as parse_renal
from clinical_fidelity.agent.luna16_tool_rag_v1 import (
    FINAL_INSTRUCTION as LUNG_FINAL,
)
from clinical_fidelity.agent.luna16_tool_rag_v1 import (
    TASK_CORE as LUNG_TASK,
)
from clinical_fidelity.agent.luna16_tool_rag_v1 import parse_final as parse_lung
from clinical_fidelity.rag.single_task_agentic import (
    VERSION,
    retrieve,
    validate_arguments,
)

TOOL_NAME = "retrieve_medical_evidence"
RENAL_TASK = RENAL_ONE_SHOT.replace(
    "Base your answer on the supplied image only.",
    "Base the classification on TARGET_CT. External references are general knowledge, "
    "not the answer or a lesion annotation for this patient.",
).replace(
    "- brief_visible_evidence",
    "- brief_visual_evidence\n- cited_evidence_ids",
)
LUNG_TASK_PROMPT = f"{LUNG_TASK}\n\n{LUNG_FINAL}"
REFERENCE_INSTRUCTION = (
    "You may call retrieve_medical_evidence once before answering if medical knowledge "
    "or teaching anatomy images would help interpret visible anatomy, target morphology, "
    "or a possible mimic. A direct final classification without a tool call is valid. "
    "Do not call the tool after giving a final answer. Teaching images belong to other "
    "sources; their labels or marks never identify a lesion in TARGET_CT. Any guideline "
    "on further evaluation or follow-up is not a threshold for a visible finding. "
    "Use only returned evidence IDs that actually informed your answer; if no evidence "
    "is used, return an empty cited_evidence_ids list. Give one final JSON classification."
)
PROMPTS = {
    "kits23": (
        f"TARGET_CT: current unannotated axial image.\n\n{RENAL_TASK}\n\n"
        f"{REFERENCE_INSTRUCTION}"
    ),
    "luna16": (
        "TARGET_CT: current unannotated axial image.\n\n"
        f"{LUNG_TASK_PROMPT}\n\n{REFERENCE_INSTRUCTION}"
    ),
}
SCHEMAS = prior.SCHEMAS
SCHEMA_NAMES = prior.SCHEMA_NAMES


def tool_spec(dataset: str, resources: dict[str, Any]) -> dict[str, Any]:
    if dataset not in PROMPTS:
        raise ValueError("unknown CT task")
    ids = [row["atlas_id"] for row in resources["atlas"]["figures"]]
    return {
        "type": "function",
        "name": TOOL_NAME,
        "description": (
            "Retrieve source-attributed general CT anatomy, target-finding morphology, "
            "mimics and imaging guideline context, plus one or two selected external "
            "teaching atlas images. This tool has no patient answer or target label."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "A brief open English medical knowledge question for this image task."
                    ),
                },
                "atlas_ids": {
                    "type": "array",
                    "description": (
                        "One or two distinct suitable frozen teaching atlas IDs. "
                        "Do not select by presumed target class."
                    ),
                    "items": {"type": "string", "enum": ids},
                },
                "relevant_topics": {
                    "type": "array",
                    "description": (
                        "Zero to three free English topic phrases for BM25 ranking, "
                        "not a hard topic filter."
                    ),
                    "items": {"type": "string"},
                },
            },
            "required": ["query", "atlas_ids", "relevant_topics"],
            "additionalProperties": False,
        },
        "strict": True,
    }


def atlas_catalog(resources: dict[str, Any]) -> str:
    lines = ["External teaching atlas choices (choose one or two only if calling the tool):"]
    for row in resources["atlas"]["figures"]:
        lines.append(
            f"- {row['atlas_id']} | type={row['image_type']} | "
            f"level={row['anatomic_level']} | purpose={row['teaching_purpose']}"
        )
    return "\n".join(lines)


def initial_prompt(dataset: str, resources: dict[str, Any]) -> str:
    return PROMPTS[dataset] + "\n\n" + atlas_catalog(resources)


def first_request(
    dataset: str, config: dict[str, Any], png: bytes, resources: dict[str, Any]
) -> dict[str, Any]:
    body = prior.first_request(dataset, config, png, resources)
    body["input"][0]["content"][0]["text"] = initial_prompt(dataset, resources)
    body["tools"] = [tool_spec(dataset, resources)]
    body["tool_choice"] = "auto"
    body["text"] = {
        "format": {
            "type": "json_schema",
            "name": SCHEMA_NAMES[dataset],
            "strict": True,
            "schema": copy.deepcopy(SCHEMAS[dataset]),
        }
    }
    return body


def parse_first(
    dataset: str, response: dict[str, Any], resources: dict[str, Any]
) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
    if response.get("status") != "completed" or not isinstance(response.get("output"), list):
        raise ValueError("initial response incomplete")
    calls = [row for row in response["output"] if row.get("type") == "function_call"]
    messages = [row for row in response["output"] if row.get("type") == "message"]
    if calls:
        if len(calls) != 1 or messages:
            raise ValueError("tool call must be unique and precede any final answer")
        call = calls[0]
        if (
            call.get("name") != TOOL_NAME
            or not isinstance(call.get("call_id"), str)
            or not call["call_id"]
        ):
            raise ValueError("unexpected native function call")
        try:
            args = json.loads(call["arguments"])
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid native function arguments JSON") from exc
        validate_arguments(resources, args)
        return "TOOL_CALL", call, args
    if len(messages) != 1:
        raise ValueError("direct answer must contain one final message")
    return "NO_TOOL_CALL", None, None


def parse_final(dataset: str, response: dict[str, Any], evidence_ids: list[str]) -> dict[str, Any]:
    parsed = (
        parse_renal(response, {"evidence_ids": evidence_ids})
        if dataset == "kits23"
        else parse_lung(response, evidence_ids)
    )
    if (
        parsed["format_status"] != "VALID"
        or parsed["citation_status"] != "VALID"
        or any(row.get("type") == "function_call" for row in response.get("output", []))
    ):
        parsed["prediction"] = None
    return parsed


def continuation_request(
    dataset: str,
    config: dict[str, Any],
    first: dict[str, Any],
    response: dict[str, Any],
    retrieval: dict[str, Any],
    png: bytes,
    root: Path,
    resources: dict[str, Any],
) -> dict[str, Any]:
    kind, call, args = parse_first(dataset, response, resources)
    if kind != "TOOL_CALL" or call is None or args is None:
        raise ValueError("continuation requires one real native tool call")
    if (
        first["store"] is not False
        or first["tool_choice"] != "auto"
        or first["parallel_tool_calls"] is not False
        or first["input"][0]["content"][1] != prior.image(png, "image/png", config["detail"])
        or retrieval != retrieve(resources, args)
    ):
        raise ValueError("initial task, target image or retrieved evidence changed")
    packet = {
        "kind": VERSION,
        "kb_version": retrieval["kb_version"],
        "text_references": [
            {
                "evidence_id": f"{row['entry_id']}|{row['source_id']}",
                "role": row["role"],
                "source_type": row["source_type"],
                "source_url": row["source_url"],
                "section": row["section"],
                "text": row["text"],
                "text_sha256": hashlib.sha256(row["text"].encode()).hexdigest(),
            }
            for row in retrieval["text_evidence"]
        ],
        "atlas_references": [
            {
                "evidence_id": f"{row['image_id']}|{row['source_id']}",
                "image_type": row["image_type"],
                "caption": row["caption"],
                "source_url": row["source_url"],
                "sha256": row["sha256"],
            }
            for row in retrieval["atlas_evidence"]
        ],
        "case_references": [],
    }
    output: list[dict[str, Any]] = [
        {"type": "input_text", "text": json.dumps(packet, ensure_ascii=True)}
    ]
    for index, item in enumerate(retrieval["atlas_evidence"], start=1):
        path = (root / item["path"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("atlas path escapes repository")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError("teaching atlas image bytes changed")
        output.extend(
            [
                {
                    "type": "input_text",
                    "text": f"ATLAS_REFERENCE {index}: {item['image_id']} | {item['caption']}",
                },
                prior.image(data, item["mime_type"], config["detail"]),
            ]
        )
    body = copy.deepcopy(first)
    body["input"] = [
        *copy.deepcopy(first["input"]),
        *copy.deepcopy(response["output"]),
        {"type": "function_call_output", "call_id": call["call_id"], "output": output},
    ]
    body["tool_choice"] = "none"
    return body


def check_continuation(
    dataset: str,
    config: dict[str, Any],
    body: dict[str, Any],
    first: dict[str, Any],
    response: dict[str, Any],
    retrieval: dict[str, Any],
    png: bytes,
    root: Path,
    resources: dict[str, Any],
) -> None:
    if body != continuation_request(
        dataset, config, first, response, retrieval, png, root, resources
    ):
        raise ValueError("continuation request differs from verified tool output")
    if len(body["input"]) != len(first["input"]) + len(response["output"]) + 1:
        raise ValueError("extra classification turn or missing native tool output")
    if prior.image_bytes(body["input"][0]["content"][1]) != png:
        raise ValueError("target CT changed in same-task continuation")
    for item, expected in zip(
        body["input"][-1]["output"][2::2], retrieval["atlas_evidence"], strict=True
    ):
        if hashlib.sha256(prior.image_bytes(item)).hexdigest() != expected["sha256"]:
            raise ValueError("teaching atlas image not actually in continuation")
