"""Native tool-call B observer with one external anatomy drawing and no case CTs."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from clinical_fidelity.agent import kits23_visual_rag_v4 as renal_v4
from clinical_fidelity.agent import luna16_visual_rag_v4 as lung_v4
from clinical_fidelity.agent.kits23_tool_rag_v1 import FINAL_PROMPT as RENAL_TASK
from clinical_fidelity.agent.luna16_visual_rag_v2 import FINAL_PROMPT as LUNG_TASK
from clinical_fidelity.rag.anatomy_guideline_b_v2 import VERSION, load_resources

TOOL_DESCRIPTIONS = {
    "kits23": (
        "Search source-attributed renal CT interpretation knowledge and guideline "
        "context. One external renal anatomy drawing is supplied; no patient-case "
        "reference CT or target answer is returned."
    ),
    "luna16": (
        "Search source-attributed lung CT interpretation knowledge and guideline "
        "context. One external pulmonary anatomy drawing is supplied; no patient-case "
        "reference CT or target answer is returned."
    ),
}

PREFACE = (
    "TARGET_CT is the current unannotated axial CT. ANATOMY_ATLAS is an external "
    "anatomical drawing, not a CT of this patient. The fixed foundation and retrieved "
    "medical text are general references, not the target answer. Re-examine the visible "
    "target organ or lung fields on TARGET_CT. The Stage 1 visual focus is an observation "
    "to check, not a verified finding or a preliminary class. Judge only from visible "
    "target-image evidence. Missing pathology, other phases, or adjacent slices alone "
    "does not require Uncertain; genuine ambiguity in this slice may warrant Uncertain.\n\n"
)
LUNG_TASK = LUNG_TASK.replace(
    "Any supplied text or teaching images are general references from other patients,",
    "Any supplied text or teaching images are general external references,",
)
FINAL_PROMPTS = {"kits23": PREFACE + RENAL_TASK, "luna16": PREFACE + LUNG_TASK}
SCHEMAS = {"kits23": renal_v4.FINAL_SCHEMA, "luna16": lung_v4.FINAL_SCHEMA}
SCHEMA_NAMES = {
    "kits23": "kits23_visual_rag_v3_final",
    "luna16": "luna16_nodule_final_v1",
}


def image(data: bytes, mime: str, detail: str) -> dict[str, str]:
    return {
        "type": "input_image",
        "image_url": f"data:{mime};base64," + base64.b64encode(data).decode("ascii"),
        "detail": detail,
    }


def image_bytes(item: dict[str, Any]) -> bytes:
    if item.get("type") != "input_image" or ";base64," not in item.get("image_url", ""):
        raise ValueError("expected a real input_image")
    return base64.b64decode(item["image_url"].split(",", 1)[1], validate=True)


def first_request(dataset: str, config: dict[str, Any], png: bytes) -> dict[str, Any]:
    if dataset == "kits23":
        body = renal_v4.first_request({**config, "observer": renal_v4.VERSION}, png)
    elif dataset == "luna16":
        body = lung_v4.first_request({**config, "observer": lung_v4.VERSION}, png)
    else:
        raise ValueError("unknown organ")
    body["tools"][0]["description"] = TOOL_DESCRIPTIONS[dataset]
    return body


def parse_call(dataset: str, response: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    return (
        renal_v4.parse_function_call(response)
        if dataset == "kits23"
        else lung_v4.parse_call(response)
    )


def second_request(
    dataset: str,
    config: dict[str, Any],
    first: dict[str, Any],
    response: dict[str, Any],
    retrieval: dict[str, Any],
    png: bytes,
    root: Path,
) -> dict[str, Any]:
    """Replay the real function call and deliver text plus image in its output."""
    call, _ = parse_call(dataset, response)
    if (
        response.get("status") != "completed"
        or call not in response.get("output", [])
        or first["store"] is not False
        or first["tool_choice"] != "required"
        or hashlib.sha256(image_bytes(first["input"][0]["content"][1])).digest()
        != hashlib.sha256(png).digest()
        or retrieval["retriever_version"] != VERSION
    ):
        raise ValueError("Stage 1 target or native tool context changed")
    resources = load_resources(root, dataset)
    figure = resources["atlas"]["figure"]
    if retrieval["atlas_evidence"] != [
        {
            "image_id": figure["atlas_id"],
            "source_id": figure["source_id"],
            "source_url": figure["source_url"],
            "caption": figure["model_caption"],
            "path": figure["path"],
            "sha256": figure["sha256"],
            "mime_type": figure["mime_type"],
        }
    ]:
        raise ValueError("atlas does not match frozen figure")
    by_id = {row["entry_id"]: row for row in resources["kb"]["entries"]}
    source_urls = {row["source_id"]: row["url"] for row in resources["kb"]["sources"]}
    for row in retrieval["text_evidence"]:
        expected = by_id.get(row["entry_id"])
        if (
            expected is None
            or row["text"] != expected["text"]
            or row["source_id"] != expected["source_id"]
            or row["source_url"] != source_urls[expected["source_id"]]
        ):
            raise ValueError("text evidence differs from frozen source")
    packet = {
        "kind": "ANATOMY_GUIDELINE_B_V2_TEXT_AND_DRAWING",
        "kb_version": VERSION,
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
        "anatomy_atlas": {
            "evidence_id": f"{figure['atlas_id']}|{figure['source_id']}",
            "caption": figure["model_caption"],
            "source_url": figure["source_url"],
            "license": figure["license"],
            "sha256": figure["sha256"],
        },
        "case_references": [],
    }
    figure_path = (root / figure["path"]).resolve()
    if not figure_path.is_relative_to(root.resolve()):
        raise ValueError("figure escapes project")
    body = copy.deepcopy(first)
    body.update(
        {
            "input": [
                *copy.deepcopy(first["input"]),
                *copy.deepcopy(response["output"]),
                {
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": [
                        {"type": "input_text", "text": json.dumps(packet, ensure_ascii=True)},
                        image(figure_path.read_bytes(), figure["mime_type"], config["detail"]),
                    ],
                },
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
) -> None:
    """Inspect the assembled request at the guarded Stage 2 send boundary."""
    if body != second_request(dataset, config, first, response, retrieval, png, root):
        raise ValueError("assembled B v2 Stage 2 request differs from verified evidence")
    output = body["input"][1 + len(response["output"])]["output"]
    if (
        len(output) != 2
        or hashlib.sha256(image_bytes(output[1])).hexdigest()
        != retrieval["atlas_evidence"][0]["sha256"]
        or body["input"][-1]["content"][0]["text"] != FINAL_PROMPTS[dataset]
        or body["text"]["format"]["schema"] != SCHEMAS[dataset]
    ):
        raise ValueError("actual B v2 atlas image or final schema was omitted")
