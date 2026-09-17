"""Pydantic data models for the edi pipeline."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TranscriptSegment(BaseModel):
    start_time: float
    end_time: float
    text: str
    words: list[dict] | None = None  # word-level timestamps from whisper


class FrameDescription(BaseModel):
    timestamp: float
    description: str


class VideoScene(BaseModel):
    scene_id: int
    source_file: str = ""  # which source clip this scene came from
    start_time: float
    end_time: float
    visual_description: str
    dialogue: str | None = None
    mood: str | None = None


class EditInstruction(BaseModel):
    order: int
    source_file: str = ""  # which source clip to pull from
    source_start: float
    source_end: float
    script_section: str
    reason: str


class EditPlan(BaseModel):
    instructions: list[EditInstruction]
    warnings: list[str] = Field(default_factory=list)
    summary: str = ""


class ReviewIssue(BaseModel):
    issue_type: str  # missing_coverage | wrong_clip | bad_pacing | order_error
    severity: str    # critical | major | minor
    description: str
    affected_script_section: str
    suggestion: str


class ReviewResult(BaseModel):
    score: int
    passed: bool
    issues: list[ReviewIssue]
    feedback_summary: str
    iteration: int