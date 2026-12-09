"""Single-task medical retrieval with one forced native function call."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from clinical_fidelity.agent import single_task_agentic as optional

VERSION = "SINGLE_TASK_AGENTIC_RAG_FORCED_V1"
TOOL_CHOICE = {"type": "function", "name": optional.TOOL_NAME}
TOOL_NAME = optional.TOOL_NAME
SCHEMAS = optional.SCHEMAS


def first_request(
    dataset: str, config: dict[str, Any], png: bytes, resources: dict[str, Any]
) -> dict[str, Any]:
    """Keep the old model-visible task byte-identical; force its existing tool."""
    body = optional.first_request(dataset, config, png, resources)
    body["tool_choice"] = copy.deepcopy(TOOL_CHOICE)
    return body


def parse_first(
    dataset: str, response: dict[str, Any], resources: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    kind, call, args = optional.parse_first(dataset, response, resources)
    if kind != "TOOL_CALL" or call is None or args is None:
        raise ValueError("forced first response did not contain a native function_call")
    return call, args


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
    """Reuse the prior verified replay, whose wire input is independent of tool_choice."""
    if first.get("tool_choice") != TOOL_CHOICE:
        raise ValueError("initial request did not force the frozen native function")
    parse_first(dataset, response, resources)
    prior_input = copy.deepcopy(first)
    prior_input["tool_choice"] = "auto"
    body = optional.continuation_request(
        dataset, config, prior_input, response, retrieval, png, root, resources
    )
    if (
        body["input"][0] != first["input"][0]
        or body["tool_choice"] != "none"
        or body["tools"] != first["tools"]
        or body["text"] != first["text"]
    ):
        raise ValueError("forced continuation changed the original classification task")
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
    expected = continuation_request(
        dataset, config, first, response, retrieval, png, root, resources
    )
    if body != expected:
        raise ValueError("forced continuation differs from verified native tool replay")
    prior_input = copy.deepcopy(first)
    prior_input["tool_choice"] = "auto"
    optional.check_continuation(
        dataset, config, body, prior_input, response, retrieval, png, root, resources
    )


parse_final = optional.parse_final
