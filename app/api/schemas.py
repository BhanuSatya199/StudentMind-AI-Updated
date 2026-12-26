"""Pydantic v2 request and response schemas for StudentMind AI API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class TopicRecordInput(BaseModel):
    topic_name: str = Field(..., min_length=1, max_length=100, description="Name of the topic/unit.")
    questions_attempted: int = Field(..., ge=1, le=500, description="Questions attempted on this topic.")
    correct_answers: int = Field(..., ge=0, le=500, description="Correct responses.")
    incorrect_answers: int = Field(..., ge=0, le=500, description="Incorrect responses.")

    @field_validator("topic_name")
    @classmethod
    def strip_topic(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Topic name cannot be empty.")
        return cleaned

    @model_validator(mode="after")
    def validate_counts(self) -> "TopicRecordInput":
        total = self.correct_answers + self.incorrect_answers
        if total > self.questions_attempted:
            raise ValueError(
                f"For topic '{self.topic_name}', correct ({self.correct_answers}) + incorrect "
                f"({self.incorrect_answers}) cannot exceed questions attempted ({self.questions_attempted})."
            )
        if total == 0:
            raise ValueError(
                f"For topic '{self.topic_name}', provide at least one correct or incorrect answer."
            )
        return self


class StudentAssessmentRequest(BaseModel):
    # Student information
    student_id: str = Field(..., min_length=1, max_length=50, description="Identifier for the student.")
    course: str = Field(..., min_length=1, max_length=40, description="Course or OULAD module code (e.g., AAA–GGG).")
    subject: str = Field(..., min_length=1, max_length=80, description="Subject area (e.g., Database Management Systems).")

    # Academic performance
    assignment_scores: List[float] = Field(
        default_factory=list,
        max_length=50,
        description="List of assignment scores (0–100).",
    )
    quiz_scores: List[float] = Field(
        default_factory=list,
        max_length=50,
        description="List of quiz scores (0–100).",
    )
    avg_assessment_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Overall average assessment score (0–100). Computed automatically if omitted.",
    )
    number_of_attempts: int = Field(default=1, ge=1, le=50, description="Number of assessment attempts.")
    correct_answers: int = Field(default=0, ge=0, le=5000, description="Total correct answers across quizzes/practice.")
    incorrect_answers: int = Field(default=0, ge=0, le=5000, description="Total incorrect answers across quizzes/practice.")
    practice_frequency: float = Field(
        ...,
        ge=0.0,
        le=21.0,
        description="Weekly study/practice frequency (sessions per week).",
    )
    previous_assessment_performance: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Previous assessment average score (0–100).",
    )

    # Optional course-level context (maps directly to OULAD features when available)
    late_submission_rate: Optional[float] = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Fraction of late submissions (0.0 to 1.0).",
    )
    previous_course_attempts: Optional[int] = Field(
        default=0,
        ge=0,
        le=6,
        description="Number of prior attempts at this course module.",
    )
    vle_active_days: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=365.0,
        description="Optional raw VLE active days count.",
    )
    vle_total_clicks: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100000.0,
        description="Optional raw VLE total clicks count.",
    )

    # Topic-level evidence
    topic_records: List[TopicRecordInput] = Field(
        default_factory=list,
        max_length=25,
        description="Topic-level question attempt breakdowns.",
    )

    @field_validator("student_id", "course", "subject")
    @classmethod
    def strip_text(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned

    @field_validator("assignment_scores", "quiz_scores")
    @classmethod
    def validate_score_ranges(cls, scores: List[float]) -> List[float]:
        for s in scores:
            if s < 0.0 or s > 100.0:
                raise ValueError(f"All scores must be between 0 and 100 (received {s}).")
        return [round(float(s), 2) for s in scores]

    @model_validator(mode="after")
    def ensure_some_performance_evidence(self) -> "StudentAssessmentRequest":
        all_scores = self.assignment_scores + self.quiz_scores
        if not all_scores and self.avg_assessment_score is None:
            raise ValueError(
                "Provide at least one assignment score, one quiz score, or an average assessment score."
            )
        if self.avg_assessment_score is None and all_scores:
            self.avg_assessment_score = round(sum(all_scores) / len(all_scores), 2)
        if self.correct_answers == 0 and self.incorrect_answers == 0 and self.topic_records:
            self.correct_answers = sum(t.correct_answers for t in self.topic_records)
            self.incorrect_answers = sum(t.incorrect_answers for t in self.topic_records)
        return self


class HealthResponse(BaseModel):
    status: str
    service: str
    model_loaded: bool
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    detail: Optional[str] = None


class PredictionDiagnosisResponse(BaseModel):
    student_id: str
    course: str
    subject: str
    ml_prediction: Dict[str, Any]
    diagnosis: Dict[str, Any]
    pipeline_trace: List[Dict[str, Any]] = Field(default_factory=list)
    total_api_latency_ms: float


# ── Human Evaluation & Learning Gain Schemas ─────────────────────────────────


class HumanEvalPreTestRequest(BaseModel):
    participant_id: str = Field(..., min_length=1, max_length=40, description="Anonymized participant ID (no emails).")
    consent_given: bool = Field(..., description="Must be true to record assessment data.")
    subject: str = Field(..., min_length=1, max_length=80)
    topic: str = Field(..., min_length=1, max_length=100)
    topic_id: Optional[str] = Field(default=None, description="Verified question bank topic ID, if used.")
    answers: Optional[Dict[str, int]] = Field(default=None, description="Map of question_id -> chosen option index.")
    manual_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    is_synthetic: bool = Field(
        default=False,
        description="Set true ONLY for software testing entries. Never mixed with real study analytics.",
    )
    recommendations_provided: List[str] = Field(default_factory=list, max_length=20)


class HumanEvalInterventionRequest(BaseModel):
    evaluation_id: int = Field(..., ge=1)
    recommendations_provided: List[str] = Field(default_factory=list, max_length=20)
    intervention_completed: bool = Field(default=False)
    intervention_duration_minutes: int = Field(default=0, ge=0, le=10000)
    intervention_notes: str = Field(default="", max_length=1000)


class HumanEvalPostTestRequest(BaseModel):
    evaluation_id: int = Field(..., ge=1)
    answers: Optional[Dict[str, int]] = Field(default=None)
    manual_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
