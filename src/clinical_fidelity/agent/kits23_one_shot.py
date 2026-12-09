"""Frozen, single-request KiTS23 original-image visibility baseline."""

from __future__ import annotations

import base64
import hashlib
import json
import math
from typing import Any

VERSION = "kits23_one_shot_no_rag_baseline_v1_20261118"
LABELS = ("TumorVisible", "NoVisibleTumor", "Uncertain")
PROMPT = (
    "Examine this unannotated axial CT image. Determine whether the CURRENT visible "
    "slice contains a focal renal tumor-like mass.\n\n"
    "Choose exactly one category:\n\n"
    "- TumorVisible: A convincing focal renal mass-like abnormality is visible.\n"
    "- NoVisibleTumor: The kidneys are evaluable and no convincing focal renal mass "
    "is visible on this slice.\n"
    "- Uncertain: The visible image is genuinely too ambiguous or insufficient "
    "to decide.\n\n"
    "This is an image-visibility task, not a diagnosis of malignancy or histopathology. "
    "Do not abstain merely because patient history, pathology, other CT slices, "
    "or additional imaging phases are unavailable.\n\n"
    "Base your answer on the supplied image only.\n\n"
    "Return a JSON object containing:\n\n"
    "- predicted_class\n"
    "- brief_visible_evidence"
)
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode()).hexdigest()
SCHEMA = {
    "type": "object",
    "properties": {
        "predicted_class": {"type": "string", "enum": list(LABELS)},
        "brief_visible_evidence": {"type": "string"},
    },
    "required": ["predicted_class", "brief_visible_evidence"],
    "additionalProperties": False,
}


def build_body(config: dict[str, Any], image: bytes) -> dict[str, Any]:
    """One text item and one unannotated image; no labels or case ID."""
    return {
        "model": config["model"],
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": PROMPT},
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64," + base64.b64encode(image).decode(),
                        "detail": config["image_detail"],
                    },
                ],
            }
        ],
        "reasoning": {"effort": config["reasoning_effort"]},
        "temperature": config["temperature"],
        "max_output_tokens": config["max_output_tokens"],
        "store": False,
        "tools": [],
        "text": {
            "format": {
                "type": "json_schema",
                "strict": True,
                "name": "kits23_one_shot_no_rag_v1",
                "schema": SCHEMA,
            }
        },
    }


def reserve_usd(config: dict[str, Any], body: dict[str, Any], width: int, height: int) -> float:
    """Conservative reserve for one assembled request, including image and output."""
    image_tokens = math.ceil(math.ceil(width / 32) * math.ceil(height / 32) * 1.2)
    prompt_bytes = len(body["input"][0]["content"][0]["text"].encode())
    schema_bytes = len(json.dumps(body["text"]["format"]).encode())
    text_tokens = max(
        config["input_text_token_reserve_floor"],
        prompt_bytes + schema_bytes + config["protocol_overhead_reserve_tokens"],
    )
    return (
        (image_tokens + text_tokens) * config["price_input_per_million_usd"]
        + config["max_output_tokens"] * config["price_output_per_million_usd"]
    ) / 1_000_000


def inspect_final(answer: Any) -> dict[str, Any]:
    """Accept only a complete JSON object's exact enum; audit format separately."""
    if not isinstance(answer, dict) or answer.get("predicted_class") not in LABELS:
        return {
            "prediction": None,
            "brief_visible_evidence": None,
            "semantic_status": "INVALID",
            "format_status": "INVALID",
        }
    evidence = answer.get("brief_visible_evidence")
    valid_format = (
        set(answer) == set(SCHEMA["required"])
        and isinstance(evidence, str)
        and bool(evidence.strip())
    )
    return {
        "prediction": answer["predicted_class"],
        "brief_visible_evidence": evidence if isinstance(evidence, str) else None,
        "semantic_status": "PARSEABLE",
        "format_status": "VALID" if valid_format else "INVALID",
    }
