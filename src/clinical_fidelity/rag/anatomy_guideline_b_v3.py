"""B v3: unchanged B v2 guideline BM25, plus model-selected licensed CT atlas."""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from clinical_fidelity.rag.anatomy_guideline_b_v2 import (
    load_resources as load_v2,
)
from clinical_fidelity.rag.anatomy_guideline_b_v2 import (
    retrieve as retrieve_v2,
)

VERSION = "ANATOMY_GUIDELINE_RAG_B_V3"
BASE = "resources/anatomy_guideline_b_v3"
REAL_CT_TYPES = {"annotated_axial_ct", "normal_variant_axial_ct", "segmentation_overlay_axial_ct"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_resources(root: Path, dataset: str) -> dict[str, Any]:
    """Verify every enabled image and retain the existing B v2 medical sources."""
    old = load_v2(root, dataset)
    path = (root / BASE / f"{dataset}_atlas.json").resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("atlas manifest escapes repository")
    atlas = json.loads(path.read_text())
    if (
        atlas.get("version") != VERSION
        or atlas.get("dataset") != dataset
        or atlas.get("status") != "OFFLINE_FROZEN_NOT_AUTHORIZED"
        or not atlas.get("figures")
    ):
        raise ValueError("B v3 atlas manifest changed")
    if len({row["atlas_id"] for row in atlas["figures"]}) != len(atlas["figures"]):
        raise ValueError("duplicate atlas ID")
    for row in atlas["figures"]:
        p = (root / row["path"]).resolve()
        if not p.is_relative_to(root.resolve()) or not p.is_file():
            raise ValueError("atlas image missing or outside repository")
        data = p.read_bytes()
        if (
            sha(data) != row["sha256"]
            or row["organ"] != dataset
            or not row["enabled_for_formal_rag"]
            or not row["license"]
            or not row["attribution"]
            or not row["source_url"]
            or not row["model_caption"]
            or row["source_overlap_status"]
            not in {
                "not_a_project_ct",
                "verified_disjoint_from_formal_dev_independent24_and_reference_library",
            }
        ):
            raise ValueError("atlas hash, provenance, license or isolation invalid")
        with Image.open(BytesIO(data)) as image:
            if (
                list(image.size) != row["dimensions"]
                or Image.MIME[image.format] != row["mime_type"]
            ):
                raise ValueError("atlas image format or dimensions changed")
            image.verify()
        provenance = row["private_provenance"]
        if row["atlas_id"] == "L_B3_AIRRC_VASCULAR" and not provenance:
            private_path = root / "private/anatomy_guideline_b_v3/luna16_airrc_provenance.json"
            if not private_path.is_file():
                raise ValueError("AirRC patient isolation evidence must be supplied privately")
            provenance = json.loads(private_path.read_text())
        if provenance:
            if provenance["overlap_count"] != 0:
                raise ValueError("AirRC source patient overlaps evaluation")
            for relative, expected in provenance["source_material_sha256"].items():
                file = (root / relative).resolve()
                if not file.is_relative_to(root.resolve()) or sha(file.read_bytes()) != expected:
                    raise ValueError("AirRC identity mapping changed")
    return {"medical": old, "atlas": atlas}


def validate_atlas_ids(resources: dict[str, Any], ids: Any) -> list[str]:
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= 2
        or any(not isinstance(value, str) for value in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("select one or two distinct atlas IDs")
    available = {row["atlas_id"]: row for row in resources["atlas"]["figures"]}
    if any(value not in available for value in ids):
        raise ValueError("unrecognized or disabled atlas ID")
    if not any(available[value]["image_type"] in REAL_CT_TYPES for value in ids):
        raise ValueError("at least one selected atlas must be real axial CT")
    return ids


def retrieve(resources: dict[str, Any], arguments: dict[str, Any]) -> dict[str, Any]:
    if set(arguments) != {"query", "visual_focus", "atlas_ids"}:
        raise ValueError("B v3 native tool arguments changed")
    ids = validate_atlas_ids(resources, arguments["atlas_ids"])
    old = retrieve_v2(
        resources["medical"],
        {"query": arguments["query"], "visual_focus": arguments["visual_focus"]},
    )
    by_id = {row["atlas_id"]: row for row in resources["atlas"]["figures"]}
    selected = [by_id[atlas_id] for atlas_id in ids]
    atlas_evidence = [
        {
            "image_id": row["atlas_id"],
            "source_id": row["source_id"],
            "source_url": row["source_url"],
            "caption": row["model_caption"],
            "path": row["path"],
            "sha256": row["sha256"],
            "mime_type": row["mime_type"],
            "image_type": row["image_type"],
        }
        for row in selected
    ]
    return {
        **old,
        "retriever_version": VERSION,
        "atlas_version": resources["atlas"]["version"],
        "arguments": arguments.copy(),
        "atlas_evidence": atlas_evidence,
        "evidence_ids": [
            *(f"{row['entry_id']}|{row['source_id']}" for row in old["text_evidence"]),
            *(f"{row['atlas_id']}|{row['source_id']}" for row in selected),
        ],
    }
