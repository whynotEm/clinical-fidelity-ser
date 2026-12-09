"""Run one independent frozen No-RAG or forced-RAG observation.

Default mode performs an offline request preflight. --send uses at most one
POST for No-RAG or two for RAG, with a durable no-retry journal. No reference
label, lesion coordinate, case identity, or reconstruction method enters a
model-visible request. Each observation should use its own task identity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import ssl
import urllib.request
from pathlib import Path
from typing import Any

from clinical_fidelity.agent import single_task_agentic_forced as forced
from clinical_fidelity.agent.kits23_one_shot import build_body, inspect_final
from clinical_fidelity.agent.luna16_tool_rag_v1 import one_shot_request, parse_final
from clinical_fidelity.rag.anatomy_guideline_b_v3 import load_resources
from clinical_fidelity.rag.single_task_agentic import retrieve

API_URL = "https://api.openai.com/v1/responses"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, _request: Any, _fp: Any, _code: int, _msg: str,
                         _headers: Any, _url: str) -> None:
        return None


def post_once(body: dict[str, Any], key: str) -> dict[str, Any]:
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise PermissionError("OPENAI_API_KEY must be set outside the repository")
    request = urllib.request.Request(
        API_URL, data=json.dumps(body, separators=(",", ":")).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                 "X-Client-Request-Id": key}, method="POST",
    )
    opener = urllib.request.build_opener(
        NoRedirect(), urllib.request.HTTPSHandler(context=ssl.create_default_context())
    )
    with opener.open(request, timeout=180) as response:
        result = json.load(response)
    if not isinstance(result, dict):
        raise ValueError("Responses API returned a non-object")
    return result


def send_stage(folder: Path, stage: str, body: dict[str, Any], key: str) -> dict[str, Any]:
    response_file = folder / f"{stage}_response.json"
    state_file = folder / f"{stage}_state.json"
    body_file = folder / f"{stage}_request.json"
    if response_file.exists():
        return load(response_file)
    if state_file.exists():
        raise RuntimeError(f"{stage} was already claimed; inspect its charge status before reuse")
    save(body_file, body)
    save(state_file, {"state": "STARTED_CHARGE_UNKNOWN_IF_INTERRUPTED",
                      "request_sha256": sha256(body_file.read_bytes()), "client_request_id": key})
    response = post_once(body, key)  # No SDK, transport, or outer automatic retry.
    save(response_file, response)
    save(state_file, {"state": "RESPONSE_SAVED", "request_sha256": sha256(body_file.read_bytes()),
                      "response_sha256": sha256(response_file.read_bytes()),
                      "usage": response.get("usage"), "response_id": response.get("id")})
    return response


def one_shot_body(dataset: str, config: dict[str, Any], png: bytes) -> dict[str, Any]:
    if dataset == "kits23":
        return build_body({**config, "image_detail": config["detail"]}, png)
    return one_shot_request(config, png)


def score_one_shot(dataset: str, response: dict[str, Any]) -> dict[str, Any]:
    if dataset == "luna16":
        return parse_final(response, [])
    chunks = [
        block.get("text") for item in response.get("output", []) if item.get("type") == "message"
        for block in item.get("content", []) if block.get("type") == "output_text"
    ]
    if response.get("status") != "completed" or len(chunks) != 1:
        return {"prediction": None, "format_status": "INVALID", "request_status": response.get("status")}
    try:
        return inspect_final(json.loads(chunks[0]))
    except (TypeError, json.JSONDecodeError):
        return {"prediction": None, "format_status": "INVALID", "request_status": response.get("status")}


def execute(args: argparse.Namespace) -> dict[str, Any]:
    config = load(args.config)
    if config["dataset"] != args.dataset or config["model"] != "gpt-6.1-terra":
        raise ValueError("dataset or frozen model changed")
    png = args.image.read_bytes()
    if sha256(png) != args.sha256 or not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("target PNG differs from the frozen input")
    task = f"{args.dataset}:{args.case_id}:{args.observer}:{args.condition}:r{args.repeat}"
    task_hash = sha256((task + args.sha256 + sha256(args.config.read_bytes())).encode())[:20]
    folder = args.output_root / task_hash
    resources = load_resources(args.root, args.dataset) if args.observer == "rag" else None
    first = (one_shot_body(args.dataset, config, png) if args.observer == "norag"
             else forced.first_request(args.dataset, config, png, resources))
    if not args.send:
        return {"status": "OFFLINE_PREFLIGHT", "task": task,
                "model": first["model"], "request_sha256": sha256(json.dumps(first, sort_keys=True).encode()),
                "planned_posts": 1 if args.observer == "norag" else 2}
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "task.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        identity = {"task": task, "target_sha256": args.sha256,
                    "config_sha256": sha256(args.config.read_bytes()), "model": config["model"]}
        identity_file = folder / "identity.json"
        if identity_file.exists() and load(identity_file) != identity:
            raise ValueError("task identity changed on resume")
        if not identity_file.exists():
            save(identity_file, identity)
        first_response = send_stage(folder, "first", first, task_hash + "_first")
        if args.observer == "norag":
            result = score_one_shot(args.dataset, first_response)
        else:
            call, query = forced.parse_first(args.dataset, first_response, resources)
            retrieval = retrieve(resources, query)
            retrieval_file = folder / "retrieval.json"
            if retrieval_file.exists() and load(retrieval_file) != retrieval:
                raise ValueError("retrieval changed between Stage 1 and resume")
            if not retrieval_file.exists():
                save(retrieval_file, retrieval)
            second = forced.continuation_request(args.dataset, config, first, first_response,
                                                 retrieval, png, args.root, resources)
            forced.check_continuation(args.dataset, config, second, first, first_response,
                                      retrieval, png, args.root, resources)
            if second["input"][-1]["call_id"] != call["call_id"]:
                raise ValueError("tool call_id mismatch")
            second_response = send_stage(folder, "second", second, task_hash + "_second")
            result = forced.parse_final(args.dataset, second_response, retrieval["evidence_ids"])
        save(folder / "classification.json", result)
        return {"status": "COMPLETED" if result.get("prediction") else "TECHNICAL_INVALID",
                "task": task, "prediction": result.get("prediction"), "record_dir": str(folder)}
    finally:
        lock.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("kits23", "luna16"), required=True)
    parser.add_argument("--observer", choices=("norag", "rag"), required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--repeat", type=int, choices=(1, 2), required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--send", action="store_true", help="Explicitly authorize this paid observation")
    args = parser.parse_args()
    print(json.dumps(execute(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
