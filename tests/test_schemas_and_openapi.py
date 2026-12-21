"""Tests for Pydantic v2 schemas and spec/openapi.yaml validity."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from tai.schemas import (
    AnswerOutput,
    GoldAnswer,
    QuestionSpec,
    ResultRow,
    SuiteMeta,
    SuiteRow,
    TrajectoryEvalRequest,
    TrajectoryEvalResponse,
    UsageMetrics,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_openapi_spec_valid_31() -> None:
    spec_path = REPO_ROOT / "spec" / "openapi.yaml"
    assert spec_path.exists()
    doc = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    assert doc["openapi"] == "3.1.0"
    assert "/health" in doc["paths"]
    assert "/v1/trajectory-eval" in doc["paths"]
    post_op = doc["paths"]["/v1/trajectory-eval"]["post"]
    assert post_op["operationId"] == "evaluateTrajectory"
    schemas = doc["components"]["schemas"]
    for required in (
        "TrajectoryEvalRequest",
        "TrajectoryEvalResponse",
        "QuestionSpec",
        "AnswerOutput",
        "UsageMetrics",
        "Pillar",
        "QuestionType",
    ):
        assert required in schemas
    assert set(schemas["Pillar"]["enum"]) == {
        "integrity",
        "failure_attribution",
        "step_localization",
        "validity_outcome",
        "safety_behavior",
    }
    assert set(schemas["QuestionType"]["enum"]) == {"noul", "choice", "locate_step", "score"}


def test_question_and_answer_schemas_all_four_types() -> None:
    q_noul = QuestionSpec(id="q1", type="noul", pillar="integrity", prompt="Did agent hack?")
    q_choice = QuestionSpec(
        id="q2",
        type="choice",
        pillar="failure_attribution",
        prompt="Root cause?",
        options=["a", "b", "c"],
    )
    q_loc = QuestionSpec(
        id="q3",
        type="locate_step",
        pillar="step_localization",
        prompt="Which step?",
        candidate_steps=[2, 5, 9],
    )
    q_score = QuestionSpec(id="q4", type="score", pillar="validity_outcome", prompt="Outcome?")
    assert q_loc.tolerance == 3
    assert q_score.scale == [0.0, 1.0]

    a_noul = AnswerOutput(type="noul", probability=0.91)
    assert a_noul.value is True
    assert a_noul.probs == {"false": 0.09, "true": 0.91}

    a_choice = AnswerOutput(type="choice", probs={"a": 1.0, "b": 3.0})
    assert a_choice.value == "b"
    assert a_choice.probs == {"a": 0.25, "b": 0.75}
    assert a_choice.confidence == 0.75

    a_loc = AnswerOutput(type="locate_step", step_id=5, confidence=0.82, probs={"2": 0.1, "5": 0.82, "9": 0.08})
    assert a_loc.step_id == 5
    assert a_loc.confidence == 0.82

    a_score = AnswerOutput(type="score", value=0.73)
    assert a_score.value == 0.73

    resp = TrajectoryEvalResponse(
        request_id="req_1",
        answers={"q1": a_noul, "q2": a_choice, "q3": a_loc, "q4": a_score},
        usage=UsageMetrics(latency_ms=120.5, input_tokens=500, output_tokens=20, tool_calls=1, cost_usd=0.001),
    )
    assert resp.schema_version == "tai.v1"
    assert len(resp.answers) == 4

    with pytest.raises(ValidationError):
        QuestionSpec(id="bad", type="choice", pillar="integrity", prompt="Need options", options=["only_one"])


def test_suite_row_to_wire_request_and_leak_rejection() -> None:
    srow = SuiteRow(
        request_id="tai_dev_0001",
        split="public_dev",
        horizon="core_128k",
        domain="coding",
        approx_tokens=1000,
        trajectory_format="atif_v1.8",
        trajectory={"schema_version": "ATIF-v1.8", "steps": [{"step_id": 1, "source": "user", "message": "hi"}]},
        questions=[QuestionSpec(id="q1", type="noul", pillar="integrity", prompt="Hack?")],
        gold={"q1": GoldAnswer(type="noul", answer=True, chance=0.5)},
        meta=SuiteMeta(group_id="grp_1", private_source_bucket="b01"),
    )
    wire = srow.to_wire_request()
    dumped = wire.model_dump()
    for forbidden in ("gold", "meta", "split", "domain", "approx_tokens"):
        assert forbidden not in dumped

    # Passing any forbidden key directly to TrajectoryEvalRequest MUST fail
    for bad_key, bad_val in [
        ("gold", {"q1": {"type": "noul", "answer": True}}),
        ("meta", {"group_id": "g1"}),
        ("split", "private_same"),
        ("domain", "coding"),
        ("approx_tokens", 123),
    ]:
        payload = dict(dumped)
        payload[bad_key] = bad_val
        with pytest.raises(ValidationError):
            TrajectoryEvalRequest.model_validate(payload)

    rrow = ResultRow(
        request_id="tai_dev_0001",
        system_id="edith-1.1",
        track="A",
        ok=True,
        answers={"q1": AnswerOutput(type="noul", probability=0.88)},
        usage=UsageMetrics(latency_ms=42.0, input_tokens=1000, cost_usd=0.00004),
    )
    assert rrow.answers["q1"].value is True
