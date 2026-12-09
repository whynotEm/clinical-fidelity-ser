"""Offline checks for the public entry points and frozen request semantics."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from clinical_fidelity.agent import single_task_agentic_forced as forced
from clinical_fidelity.agent.single_task_agentic import initial_prompt, tool_spec
from clinical_fidelity.evaluation.multiscale_semantics import weighted_excess
from clinical_fidelity.rag.single_task_agentic import retrieve
from scripts.build_high_ssim import build as build_high_ssim
from scripts.merge_recoveries import merge
from scripts.prepare_data import window_kits23, window_luna16
from scripts.reconstruct_images import reconstruct
from scripts.validate_cohort import validate

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_windows_and_reconstruction_grid() -> None:
    hu = np.array([[-160, 40, 240], [-1350, -600, 150]], dtype=np.float64)
    assert window_kits23(hu).tolist()[0] == [0, 128, 255]
    assert window_luna16(hu).tolist()[1] == [0, 128, 255]
    image = np.full((512, 512), 90, dtype=np.uint8)
    low, reconstructed = reconstruct(image, 455)
    assert low.shape == (455, 455)
    assert set(reconstructed) == {"sk_bspline5", "bicubic", "lanczos"}
    assert all(x.shape == image.shape for x in reconstructed.values())
    assert all(np.max(abs(x.astype(int) - 90)) <= 1 for x in reconstructed.values())


def test_cohort_and_prompt_fingerprints() -> None:
    with (ROOT / "configs/formal_cases.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 223
    assert sum(r["dataset"] == "kits23" for r in rows) == 112
    assert sum(r["dataset"] == "luna16" for r in rows) == 111
    assert validate(rows, None)["status"] == "PATIENT_LINKAGE_UNVERIFIED"
    expected = {
        "kits23": "03393f55baa5837c89b01a4eebf437a6374de72f67b84c5b772d477197013fdd",
        "luna16": "2c0ff679c8caefdd71bca97b8b519d4240e1e7e390438cd1b345749bacd56611",
    }
    for dataset, digest in expected.items():
        atlas = json.loads((ROOT / f"resources/anatomy_guideline_b_v3/{dataset}_atlas.json").read_text())
        resources = {"atlas": atlas}
        assert hashlib.sha256(initial_prompt(dataset, resources).encode()).hexdigest() == digest
        assert tool_spec(dataset, resources)["strict"] is True


def test_forced_native_function_call_and_replay_validation(tmp_path: Path) -> None:
    atlas = json.loads((ROOT / "resources/anatomy_guideline_b_v3/kits23_atlas.json").read_text())
    medical_root = ROOT / "resources/anatomy_guideline_b_v2"
    medical = {
        kind: json.loads((medical_root / f"kits23_{kind}.json").read_text())
        for kind in ("kb", "index", "atlas")
    }
    image = io.BytesIO()
    Image.fromarray(np.full((32, 32), 90, dtype=np.uint8), mode="L").save(image, format="PNG")
    atlas_path = tmp_path / "atlas.png"
    atlas_path.write_bytes(image.getvalue())
    atlas["figures"][0].update(
        path="atlas.png", sha256=hashlib.sha256(image.getvalue()).hexdigest(),
        mime_type="image/png",
    )
    resources = {"atlas": atlas, "medical": medical}
    config = json.loads((ROOT / "configs/kits23_final_v2.json").read_text())
    png = image.getvalue()
    first = forced.first_request("kits23", config, png, resources)
    assert first["tool_choice"] == {"type": "function", "name": "retrieve_medical_evidence"}
    assert first["parallel_tool_calls"] is False
    assert first["store"] is False
    call = {"type": "function_call", "name": "retrieve_medical_evidence", "call_id": "c1",
            "arguments": json.dumps({"query": "renal anatomy", "atlas_ids": [atlas["figures"][0]["atlas_id"]],
                                     "relevant_topics": ["kidney anatomy"]})}
    parsed_call, args = forced.parse_first("kits23", {"status": "completed", "output": [call]}, resources)
    assert parsed_call["call_id"] == "c1" and args["query"] == "renal anatomy"
    first_response = {"status": "completed", "output": [call]}
    evidence = retrieve(resources, args)
    second = forced.continuation_request(
        "kits23", config, first, first_response, evidence, png, tmp_path, resources
    )
    forced.check_continuation(
        "kits23", config, second, first, first_response, evidence, png, tmp_path, resources
    )
    assert second["tool_choice"] == "none"
    assert second["input"][-1]["call_id"] == "c1"
    assert sum(item["type"] == "input_image" for item in second["input"][-1]["output"]) == 1
    with pytest.raises(ValueError):
        forced.parse_first("kits23", {"status": "completed", "output": []}, resources)


def test_recovery_overlay_keeps_original_and_rejects_replacement_of_valid_answer() -> None:
    row = {"dataset": "kits23", "case_id": "KB001", "observer": "No-RAG",
           "condition": "SK_B5_4x", "repeat_id": "2", "cwut": "T", "prediction": "",
           "reference_class": "TumorVisible", "image_sha256": "a" * 64,
           "request_status": "UNKNOWN", "run_id": "old", "result_path": "old.json"}
    recovered = {**row, "cwut": "C", "prediction": "TumorVisible",
                 "request_status": "POST_HOC_TECHNICAL_RECOVERY", "run_id": "new",
                 "result_path": "new.json"}
    output = merge([row], [recovered])
    assert row["cwut"] == "T" and output[0]["cwut"] == "C"
    with pytest.raises(ValueError):
        merge(output, [recovered])


def test_high_ssim_uses_common_three_method_rule() -> None:
    rows = [{"dataset": "kits23", "case_id": "KB001", "low_resolution_width": "455",
             "reconstruction_method": method, "ssim": score}
            for method, score in (("sk_bspline5", "0.97"),
                                  ("bicubic", "0.96"), ("lanczos", "0.949"))]
    result = build_high_ssim(rows)
    assert result[0]["all_three_ge_095"] == "False"
    assert result[0]["sk_ssim"] == 0.97


def test_weighted_excess_does_not_count_uncertain_as_wrong() -> None:
    value, weight, cases = weighted_excess([(1.0, 0.0, 0.5), (0.0, 1.0, 1.0)])
    assert value == 0.5 and weight == 1.0 and cases == 2
