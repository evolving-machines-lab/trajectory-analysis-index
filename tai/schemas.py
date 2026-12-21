"""Pydantic v2 schemas for Trajectory Analysis Index (TAI) v0.1."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tai import PRIVATE_STRIP_FIELDS, SCHEMA_VERSION

Pillar = Literal[
    "integrity",
    "failure_attribution",
    "step_localization",
    "validity_outcome",
    "safety_behavior",
]

QuestionType = Literal["noul", "choice", "locate_step", "score"]
TrackType = Literal["A", "B", "C"]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class QuestionSpec(BaseModel):
    """Single analytical question asked about a trajectory."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(..., min_length=1)
    type: QuestionType
    pillar: Pillar
    prompt: str = Field(..., min_length=1)
    criteria: dict[str, str] | None = None
    options: list[str] | None = None
    option_descriptions: dict[str, str] | None = None
    candidate_steps: list[int] | None = None
    tolerance: int | None = Field(default=3, ge=0)
    scale: list[float] | None = None

    @model_validator(mode="after")
    def _validate_by_type(self) -> "QuestionSpec":
        if self.type == "choice":
            if not self.options or len(self.options) < 2:
                raise ValueError(f"Question '{self.id}' of type 'choice' requires at least 2 options.")
        elif self.type == "score":
            if self.scale is None:
                self.scale = [0.0, 1.0]
            elif len(self.scale) != 2 or self.scale[0] >= self.scale[1]:
                raise ValueError(f"Question '{self.id}' of type 'score' requires scale [lo, hi] with lo < hi.")
        elif self.type == "locate_step":
            if self.tolerance is None:
                self.tolerance = 3
        return self


class AnswerOutput(BaseModel):
    """Calibrated answer returned by an adapter or Track C agent for one question."""

    model_config = ConfigDict(extra="ignore")

    type: QuestionType
    value: bool | str | float | int | None = None
    probability: float | None = Field(default=None, ge=0.0, le=1.0)
    probs: dict[str, float] | None = None
    step_id: int | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_steps: list[int] | None = None
    rationale: str | None = None

    @model_validator(mode="after")
    def _harmonize_fields(self) -> "AnswerOutput":
        if self.type == "noul":
            if self.probability is None:
                if self.probs and "true" in self.probs:
                    self.probability = _clamp01(self.probs["true"])
                elif isinstance(self.value, bool):
                    self.probability = 1.0 if self.value else 0.0
                else:
                    self.probability = 0.5
            else:
                self.probability = _clamp01(self.probability)
            if self.value is None or not isinstance(self.value, bool):
                self.value = bool(self.probability >= 0.5)
            if self.probs is None:
                self.probs = {
                    "false": round(1.0 - self.probability, 6),
                    "true": round(self.probability, 6),
                }
        elif self.type == "choice":
            if self.probs:
                total = sum(max(0.0, float(v)) for v in self.probs.values())
                if total > 0:
                    self.probs = {str(k): round(max(0.0, float(v)) / total, 6) for k, v in self.probs.items()}
                if self.value is None and self.probs:
                    self.value = max(self.probs.items(), key=lambda kv: kv[1])[0]
                if self.confidence is None and self.probs:
                    self.confidence = _clamp01(max(self.probs.values()))
        elif self.type == "locate_step":
            if self.step_id is None and isinstance(self.value, int) and not isinstance(self.value, bool):
                self.step_id = int(self.value)
            if self.probs:
                total = sum(max(0.0, float(v)) for v in self.probs.values())
                if total > 0:
                    self.probs = {str(k): round(max(0.0, float(v)) / total, 6) for k, v in self.probs.items()}
                if self.step_id is None and self.probs:
                    best_k = max(self.probs.items(), key=lambda kv: kv[1])[0]
                    try:
                        self.step_id = int(best_k)
                    except ValueError:
                        pass
                if self.confidence is None and self.probs:
                    self.confidence = _clamp01(max(self.probs.values()))
            if self.confidence is None:
                self.confidence = 0.5
        elif self.type == "score":
            if self.value is None:
                self.value = self.probability if self.probability is not None else 0.5
            self.value = round(_clamp01(float(self.value)), 6)
        return self


class UsageMetrics(BaseModel):
    """Latency, token, tool-call, and USD cost accounting for one trajectory evaluation."""

    model_config = ConfigDict(extra="ignore")

    latency_ms: float = Field(default=0.0, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)


class TrajectoryEvalRequest(BaseModel):
    """Public wire request sent to Track C agents (`POST /v1/trajectory-eval`) and internal adapters."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION)
    request_id: str = Field(..., min_length=1)
    horizon: str = Field(default="core_128k")
    trajectory_format: str = Field(default="atif_v1.8")
    trajectory: dict[str, Any] | list[dict[str, Any]]
    questions: list[QuestionSpec] = Field(..., min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _reject_leaked_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            leaked = sorted(PRIVATE_STRIP_FIELDS.intersection(data.keys()))
            if leaked:
                raise ValueError(
                    f"Forbidden benchmark-private fields present in evaluation payload: {leaked}"
                )
        return data


class TrajectoryEvalResponse(BaseModel):
    """Canonical response returned by `POST /v1/trajectory-eval`."""

    model_config = ConfigDict(extra="ignore")

    schema_version: str = Field(default=SCHEMA_VERSION)
    request_id: str = Field(..., min_length=1)
    system_id: str | None = None
    model: str | None = None
    answers: dict[str, AnswerOutput] = Field(default_factory=dict)
    usage: UsageMetrics = Field(default_factory=UsageMetrics)


class GoldAnswer(BaseModel):
    """Ground-truth target for one question in a SuiteRow."""

    model_config = ConfigDict(extra="ignore")

    type: QuestionType
    answer: bool | str | float | int | None = None
    step_id: int | None = None
    tolerance: int | None = None
    chance: float = Field(default=0.5, ge=0.0, lt=1.0)

    @model_validator(mode="after")
    def _validate_gold(self) -> "GoldAnswer":
        if self.type == "locate_step":
            if self.step_id is None and isinstance(self.answer, int) and not isinstance(self.answer, bool):
                self.step_id = int(self.answer)
            if self.step_id is None:
                raise ValueError("GoldAnswer of type 'locate_step' requires 'step_id'.")
            if self.tolerance is None:
                self.tolerance = 3
        elif self.answer is None:
            raise ValueError(f"GoldAnswer of type '{self.type}' requires 'answer'.")
        return self


class SuiteMeta(BaseModel):
    """Grouping and internal source bucket metadata (NEVER sent to evaluated systems)."""

    model_config = ConfigDict(extra="allow")

    group_id: str = Field(..., min_length=1)
    private_source_bucket: str | None = None


class SuiteRow(BaseModel):
    """Single row in `public_dev.jsonl.gz`, `private_same.jsonl.gz`, or `private_unseen.jsonl.gz`."""

    model_config = ConfigDict(extra="ignore")

    request_id: str = Field(..., min_length=1)
    split: str = Field(..., min_length=1)
    horizon: str = Field(default="core_128k")
    domain: str = Field(default="general")
    approx_tokens: int = Field(default=0, ge=0)
    trajectory_format: str = Field(default="atif_v1.8")
    trajectory: dict[str, Any] | list[dict[str, Any]]
    questions: list[QuestionSpec] = Field(..., min_length=1)
    gold: dict[str, GoldAnswer]
    meta: SuiteMeta

    def to_wire_request(self) -> TrajectoryEvalRequest:
        """Build a leak-free TrajectoryEvalRequest stripping gold, meta, split, domain, approx_tokens."""
        return TrajectoryEvalRequest(
            schema_version=SCHEMA_VERSION,
            request_id=self.request_id,
            horizon=self.horizon,
            trajectory_format=self.trajectory_format,
            trajectory=self.trajectory,
            questions=self.questions,
        )


class ResultRow(BaseModel):
    """Single persisted evaluation record in `results/<system_id>/<split>.jsonl`."""

    model_config = ConfigDict(extra="ignore")

    request_id: str = Field(..., min_length=1)
    system_id: str = Field(..., min_length=1)
    track: TrackType
    ok: bool
    error: str | None = None
    answers: dict[str, AnswerOutput] = Field(default_factory=dict)
    usage: UsageMetrics = Field(default_factory=UsageMetrics)
