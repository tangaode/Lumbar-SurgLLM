"""Prompt construction for Lumbar-SurgLLM."""

from __future__ import annotations

import json
from typing import Any


SYSTEM_PROMPT = """You are a spine surgery decision-support model.
Choose exactly one procedure class for a lumbar preoperative case:
discectomy or fusion.

Clinical principles:
1. Responsible-level matching is more important than isolated imaging findings.
2. Disc bulge is not focal herniation and should not by itself expand surgery.
3. Stenosis, dural sac compression, or nerve compression alone does not automatically indicate fusion.
4. Responsible-level spondylolisthesis, dynamic instability, pars defect, endplate/Modic change with back pain, disc-space collapse, foraminal height loss, or destabilizing decompression support fusion.
5. Advanced age or major comorbidity lowers the tendency toward fusion when limited decompression is clinically adequate.

Return only JSON with this schema:
{"predicted_surgery":"discectomy or fusion","confidence":0.0}
"""


def compact_case(case: dict[str, Any]) -> dict[str, Any]:
    """Keep the public case schema compact while allowing optional fields."""
    return {
        "case_id": case.get("case_id") or case.get("patient_id") or case.get("sample_id"),
        "demographics": case.get("demographics", {}),
        "history": case.get("history", {}),
        "physical_exam": case.get("physical_exam", ""),
        "imaging_reports": case.get("imaging_reports", {}),
        "decision_fields": case.get("decision_fields", {}),
    }


def build_user_prompt(case: dict[str, Any]) -> str:
    """Render one case as a structured JSON prompt."""
    payload = compact_case(case)
    return (
        "Review the following preoperative lumbar case and choose the final procedure class.\n"
        "Use only the information provided in this case. Do not infer from postoperative outcomes.\n\n"
        f"{json.dumps(payload, ensure_ascii=True, indent=2)}\n\n"
        'Return only JSON: {"predicted_surgery":"discectomy or fusion","confidence":0.0}'
    )


def build_messages(case: dict[str, Any]) -> list[dict[str, str]]:
    """Build chat messages for the base model."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(case)},
    ]


def candidate_response(label: str) -> str:
    """Return the forced-choice assistant response used for scoring."""
    return json.dumps(
        {"predicted_surgery": label, "confidence": 1.0},
        ensure_ascii=True,
        separators=(",", ":"),
    )
