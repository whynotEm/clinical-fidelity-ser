"""Native tool-call B v3 observer with model-selected licensed anatomy atlas."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from clinical_fidelity.agent import anatomy_guideline_b_v2 as previous
from clinical_fidelity.rag.anatomy_guideline_b_v3 import (
    VERSION,
    validate_atlas_ids,
)

TOOL_DESCRIPTIONS = {
    "kits23": (
        "Search general renal CT anatomy, morphology, mimic and guideline knowledge. "
        "Return the selected external teaching atlas images. Selection does not classify TARGET_CT."
    ),
    "luna16": (
        "Search general lung CT anatomy, nodule, mimic and guideline knowledge. "
        "Return the selected external teaching atlas images. Selection does not classify TARGET_CT."
    ),
}
PREFACE = (
    "TARGET_CT is the current unannotated axial CT to classify. ATLAS_REFERENCE images "
    "are external teaching CTs or diagrams, never this patient's image or its answer. "
    "Labels, arrows, and color overlays in those references apply only to their source "
    "images; do not transfer their locations to TARGET_CT. Fixed foundation and retrieved "
    "text are general medical references. Re-examine the visible target organ or lung fields "
    "in TARGET_CT; Stage 1 visual focus is an unverified observation, not a class. "
    "Judge only from visible target-image evidence. Missing pathology, adjacent slices or "
    "other phases alone does not require Uncertain; genuine ambiguity on this slice may.\n\n"
)
FINAL_PROMPTS = {
    "kits23": PREFACE + previous.RENAL_TASK,
    "luna16": PREFACE + previous.LUNG_TASK,
}
SCHEMAS = previous.SCHEMAS
SCHEMA_NAMES = previous.SCHEMA_NAMES
image = previous.image
image_bytes = previous.image_bytes


def atlas_catalog(resources: dict[str, Any]) -> str:
    lines = [
        "Available external teaching atlas images (choose one or two IDs; "
        "at least one must be a real axial CT):"
    ]
    for row in resources["atlas"]["figures"]:
        lines.append(
            f"- {row['atlas_id']} | organ={row['organ']} | level={row['anatomic_level']} "
            f"| type={row['image_type']} | structures={', '.join(row['visible_structures'])} "
            f"| purpose={row['teaching_purpose']}"
        )
    return "\n".join(lines)


def stage1_prompt(dataset: str, resources: dict[str, Any]) -> str:
    old = previous.renal_v4 if dataset == "kits23" else previous.lung_v4
    return (
        old.STAGE1_PROMPT
        + "\n\nObserve the current organ and axial level before choosing reference images. "
        "Call the search tool once with a brief open English query, a brief visual_focus, "
        "and one or two atlas_ids from the catalog below. Prefer at least one true axial CT "
        "suited to the anatomy you can see; a second image may illustrate another level, "
        "a normal variant or a schematic. You may choose normal anatomy even when no focal "
        "abnormality is apparent. Do not assume a lesion exists or classify at this step.\n"
        + atlas_catalog(resources)
    )


def tool_spec(dataset: str, resources: dict[str, Any]) -> dict[str, Any]:
    old = previous.renal_v4 if dataset == "kits23" else previous.lung_v4
    spec = copy.deepcopy(old.TOOL_SPEC)
    spec["description"] = TOOL_DESCRIPTIONS[dataset]
    parameters = spec["parameters"]
    parameters["properties"]["atlas_ids"] = {
        "type": "array",
        "description": (
            "One or two distinct IDs from the displayed external teaching atlas; include "
            "at least one true axial CT. Select by relevant anatomy, not by presumed class."
        ),
        "items": {
            "type": "string",
            "enum": [row["atlas_id"] for row in resources["atlas"]["figures"]],
        },
    }
    parameters["required"] = ["query", "visual_focus", "atlas_ids"]
    parameters["additionalProperties"] = False
    return spec


def first_request(
    dataset: str, config: dict[str, Any], png: bytes, resources: dict[str, Any]
) -> dict[str, Any]:
    body = previous.first_request(dataset, config, png)
    body["input"][0]["content"][0]["text"] = stage1_prompt(dataset, resources)
    body["tools"] = [tool_spec(dataset, resources)]
    return body


def parse_call(
    dataset: str, response: dict[str, Any], resources: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    if response.get("status") != "completed" or not isinstance(response.get("output"), list):
        raise ValueError("Stage 1 response incomplete")
    calls = [row for row in response["output"] if row.get("type") == "function_call"]
    expected = tool_spec(dataset, resources)["name"]
    if len(calls) != 1 or calls[0].get("name") != expected or not calls[0].get("call_id"):
        raise ValueError("expected exactly one native anatomy search function_call")
    arguments = json.loads(calls[0]["arguments"])
    if (
        not isinstance(arguments, dict)
        or set(arguments) != {"query", "visual_focus", "atlas_ids"}
        or any(
            not isinstance(arguments[key], str) or len(arguments[key]) > 240
            for key in ("query", "visual_focus")
        )
    ):
        raise ValueError("native tool arguments invalid")
    validate_atlas_ids(resources, arguments["atlas_ids"])
    return calls[0], arguments


def second_request(
    dataset: str,
    config: dict[str, Any],
    first: dict[str, Any],
    response: dict[str, Any],
    retrieval: dict[str, Any],
    png: bytes,
    root: Path,
    resources: dict[str, Any],
) -> dict[str, Any]:
    call, arguments = parse_call(dataset, response, resources)
    if (
        first["store"] is not False
        or first["tool_choice"] != "required"
        or first["parallel_tool_calls"] is not False
        or first["input"][0]["content"][1] != image(png, "image/png", config["detail"])
        or retrieval["retriever_version"] != VERSION
        or retrieval["arguments"] != arguments
        or [row["image_id"] for row in retrieval["atlas_evidence"]] != arguments["atlas_ids"]
    ):
        raise ValueError("Stage 1, target image or selected atlas changed")
    expected = {row["atlas_id"]: row for row in resources["atlas"]["figures"]}
    selected = []
    for item in retrieval["atlas_evidence"]:
        row = expected.get(item["image_id"])
        if row is None or item != {
            "image_id": row["atlas_id"],
            "source_id": row["source_id"],
            "source_url": row["source_url"],
            "caption": row["model_caption"],
            "path": row["path"],
            "sha256": row["sha256"],
            "mime_type": row["mime_type"],
            "image_type": row["image_type"],
        }:
            raise ValueError("selected atlas does not match licensed manifest")
        selected.append(row)
    kb = resources["medical"]["kb"]
    by_id = {row["entry_id"]: row for row in kb["entries"]}
    source_urls = {row["source_id"]: row["url"] for row in kb["sources"]}
    for item in retrieval["text_evidence"]:
        source = by_id.get(item["entry_id"])
        if (
            source is None
            or item["text"] != source["text"]
            or item["source_id"] != source["source_id"]
            or item["source_url"] != source_urls[source["source_id"]]
        ):
            raise ValueError("medical text differs from frozen B v2 source")
    packet = {
        "kind": "ANATOMY_GUIDELINE_B_V3_TEXT_AND_SELECTED_ATLAS",
        "kb_version": retrieval["kb_version"],
        "atlas_version": VERSION,
        "text_references": [
            {
                "evidence_id": f"{row['entry_id']}|{row['source_id']}",
                "role": row["role"],
                "source_type": row["source_type"],
                "source_url": row["source_url"],
                "section": row["section"],
                "text": row["text"],
            }
            for row in retrieval["text_evidence"]
        ],
        "atlas_references": [
            {
                "evidence_id": f"{row['atlas_id']}|{row['source_id']}",
                "image_type": row["image_type"],
                "caption": row["model_caption"],
                "source_url": row["source_url"],
                "sha256": row["sha256"],
            }
            for row in selected
        ],
        "case_references": [],
    }
    output: list[dict[str, Any]] = [
        {"type": "input_text", "text": json.dumps(packet, ensure_ascii=True)}
    ]
    for index, row in enumerate(selected, start=1):
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("atlas path escapes repository")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("selected atlas bytes changed")
        output.extend(
            [
                {
                    "type": "input_text",
                    "text": f"ATLAS_REFERENCE {index}: {row['atlas_id']} | {row['model_caption']}",
                },
                image(data, row["mime_type"], config["detail"]),
            ]
        )
    body = copy.deepcopy(first)
    body.update(
        {
            "input": [
                *copy.deepcopy(first["input"]),
                *copy.deepcopy(response["output"]),
                {"type": "function_call_output", "call_id": call["call_id"], "output": output},
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": FINAL_PROMPTS[dataset]},
                        image(png, "image/png", config["detail"]),
                    ],
                },
            ],
            "tool_choice": "none",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": SCHEMA_NAMES[dataset],
                    "strict": True,
                    "schema": copy.deepcopy(SCHEMAS[dataset]),
                }
            },
        }
    )
    return body


def check_second(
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
    if body != second_request(dataset, config, first, response, retrieval, png, root, resources):
        raise ValueError("assembled B v3 Stage 2 request differs from verified evidence")
    output = body["input"][-2]["output"]
    if len(output) != 1 + 2 * len(retrieval["atlas_evidence"]):
        raise ValueError("selected atlas image count changed")
    for index, row in enumerate(retrieval["atlas_evidence"]):
        if hashlib.sha256(image_bytes(output[2 + 2 * index])).hexdigest() != row["sha256"]:
            raise ValueError("actual B v3 atlas image bytes differ")
    if image_bytes(body["input"][-1]["content"][1]) != png:
        raise ValueError("Stage 2 target CT differs from Stage 1")
