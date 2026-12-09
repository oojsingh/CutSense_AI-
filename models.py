"""Pydantic data models for the edi pipeline."""

from __future__ import annotations

from typing import Any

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
    source_file: str = ""  # which source clip to pull from, or "__BLANK__"
    source_start: float
    source_end: float
    script_section: str
    reason: str
    is_placeholder: bool = False  # True if intentional blank/placeholder clip
    volume: float = 1.0           # per-clip audio volume multiplier
    speed: float = 1.0            # per-clip playback speed multiplier
    scale: float = 1.0            # per-clip punch-in zoom scale (e.g. 1.12 = 112%)


class EditPlan(BaseModel):
    instructions: list[EditInstruction]
    warnings: list[str] = Field(default_factory=list)
    summary: str = ""
    audio_tracks: list["AudioTrack"] = Field(default_factory=list)
    color_lut: str = "natural"


class AudioTrack(BaseModel):
    """An audio track to mix into the final rendered video."""
    path: str                         # Path to audio file (.mp3, .wav, .aac, .ogg, etc.)
    track_type: str = "background"    # "background" | "voiceover" | "sfx"
    volume: float = 1.0               # 0.0 (silent) to 1.0 (full), >1.0 amplifies
    start_offset: float = 0.0        # When in the video timeline to start playing (seconds)
    fade_in: float = 0.0             # Fade in duration in seconds
    fade_out: float = 0.0            # Fade out duration in seconds
    loop: bool = False               # Loop audio to fill the full video duration
    duck_on_dialogue: bool = False   # Auto-reduce background volume during spoken dialogue


# Forward reference update so EditPlan can reference AudioTrack
EditPlan.model_rebuild()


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


# ---------------------------------------------------------------------------
# Style Analyzer models
# ---------------------------------------------------------------------------

class TransitionEvent(BaseModel):
    """A detected cut or visual transition boundary in a video."""
    timestamp: float
    end_timestamp: float = 0.0
    duration: float = 0.0
    transition_type: str = "hard_cut"  # hard_cut | dissolve | fade_in | fade_out | flash_cut | whip_pan
    confidence: float = 1.0


class StyleDimension(BaseModel):
    """A single measured dimension of video editing / storytelling style."""
    name: str                        # e.g. "editing_rhythm"
    label: str                       # human-readable label
    value: str                       # concise value string (e.g. "fast-cut, ~2.5s avg shot")
    score: float = 0.0               # normalized 0-1 where 1 = most intense / most present
    notes: str = ""                  # extra context from the AI


class VideoStyle(BaseModel):
    """Full multi-dimensional style profile for a video."""
    source_video: str = ""
    # Core dimensions
    editing_rhythm: StyleDimension | None = None        # pacing & cut frequency
    visual_storytelling: StyleDimension | None = None   # shot types & camera movement
    camera_dynamics: StyleDimension | None = None       # camera motion (static, handheld, tracking, etc.)
    color_lighting: StyleDimension | None = None        # lighting & color atmosphere
    narrative_arc: StyleDimension | None = None         # story structure progression
    hook_strategy: StyleDimension | None = None         # how opening hooks attention
    emotional_tone: StyleDimension | None = None        # mood & emotion across video
    audio_pacing: StyleDimension | None = None          # dialogue/silence/music ratio
    # Concrete guidelines
    editing_rules: list[str] = Field(default_factory=list) # actionable rules to emulate this style
    narrative_beats: list[dict[str, Any]] = Field(default_factory=list)  # ordered story acts/beats from reference video
    reference_scenes: list[dict[str, Any]] = Field(default_factory=list)  # raw-style timestamped VideoScene records
    # Quantitative measurements
    editing_metrics: dict[str, Any] = Field(default_factory=dict)
    transitions: list[TransitionEvent] = Field(default_factory=list)
    # Aggregate summary for prompt injection
    summary: str = ""
    raw_analysis: dict[str, Any] = Field(default_factory=dict)

    def to_prompt_text(self) -> str:
        """Render a style profile into a concise prompt block for the AI planner."""
        lines = ["REFERENCE VIDEO STYLE PROFILE (apply these stylistic guidelines to the edit):"]
        dims = [
            self.editing_rhythm,
            self.visual_storytelling,
            self.camera_dynamics,
            self.color_lighting,
            self.narrative_arc,
            self.hook_strategy,
            self.emotional_tone,
            self.audio_pacing,
        ]
        for d in dims:
            if d:
                lines.append(f"  • {d.label}: {d.value}")
                if d.notes:
                    lines.append(f"    → {d.notes}")

        if self.editing_metrics:
            total_dur = self.editing_metrics.get("total_duration_sec")
            asl = self.editing_metrics.get("average_shot_length_sec")
            cpm = self.editing_metrics.get("cuts_per_minute")
            pace_cat = self.editing_metrics.get("pacing_category")
            parts = []
            if total_dur is not None:
                parts.append(f"Target Runtime: ~{float(total_dur):.1f}s")
            if asl is not None:
                parts.append(f"Target ASL: ~{asl:.1f}s/shot")
            if cpm is not None:
                parts.append(f"Cut Tempo: ~{cpm:.1f} cuts/min")
            if pace_cat:
                parts.append(f"Pacing: {pace_cat}")
            t_counts = self.editing_metrics.get("transition_counts")
            if t_counts:
                t_summary = ", ".join(f"{k}:{v}" for k, v in t_counts.items())
                parts.append(f"Transitions: {t_summary}")
            if parts:
                lines.append(f"  • Rhythm Metrics: {', '.join(parts)}")

        if self.narrative_beats:
            lines.append("\nREFERENCE NARRATIVE BEAT PROGRESSION:")
            for idx, nb in enumerate(self.narrative_beats, start=1):
                role = nb.get("role") or nb.get("act") or f"Beat {idx}"
                focus = nb.get("visual_focus") or nb.get("description") or ""
                tone = nb.get("emotional_tone") or ""
                dur = nb.get("duration_sec")
                dur_part = f" (~{float(dur):.1f}s)" if dur else ""
                tone_part = f" [{tone}]" if tone else ""
                lines.append(f"  {idx}. {role}{dur_part}{tone_part}: {focus}")

        if self.reference_scenes:
            lines.append("\nREFERENCE VIDEO SCENE-BY-SCENE BREAKDOWN:")
            for sc in self.reference_scenes[:25]:
                st = float(sc.get("start_time", 0.0))
                en = float(sc.get("end_time", 0.0))
                vis = str(sc.get("visual_description") or "").strip()
                if len(vis) > 150:
                    vis = vis[:150].rsplit(" ", 1)[0] + "..."
                dlg = str(sc.get("dialogue") or "").strip()
                dlg_part = f" | dialogue: \"{dlg[:80]}\"" if dlg else ""
                lines.append(f"  Scene [{st:.1f}s - {en:.1f}s]: {vis}{dlg_part}")

        if self.editing_rules:
            lines.append("\nRULES TO EMULATE THIS EDITING STYLE:")
            for r in self.editing_rules:
                lines.append(f"  1. {r}" if not r.startswith("-") else f"  {r}")

        if self.summary:
            lines.append(f"\nOVERALL STYLE DIRECTION: {self.summary}")
        lines.append("Adapt pacing, shot selection, transitions, and sequencing to closely mirror this reference style.")
        return "\n".join(lines)

    def to_markdown_report(self) -> str:
        """Generate a comprehensive markdown dossier of the video's editing and storytelling style."""
        import os
        name = os.path.basename(self.source_video) if self.source_video else "Video"
        lines = [
            f"# 🎬 Cinematic Style Dossier: {name}",
            "",
            f"> **Source**: `{self.source_video or 'N/A'}`  ",
            f"> **Executive Summary**: {self.summary or 'N/A'}",
            "",
            "---",
            "",
            "## 1. ⏱️ Quantitative Editing Metrics",
            "",
        ]
        if self.editing_metrics:
            lines.extend([
                "| Metric | Measurement | Description |",
                "|:---|:---|:---|",
                f"| **Total Duration** | `{self.editing_metrics.get('total_duration_sec', 0):.1f}s` | Overall runtime of analyzed video |",
                f"| **Shot Count** | `{self.editing_metrics.get('shot_count', 0)}` | Number of distinct camera cuts detected |",
                f"| **Average Shot Length (ASL)** | `{self.editing_metrics.get('average_shot_length_sec', 0):.2f}s` | Mean duration per shot |",
                f"| **Median Shot Length** | `{self.editing_metrics.get('median_shot_length_sec', 0):.2f}s` | Median duration per shot |",
                f"| **Cuts Per Minute (CPM)** | `{self.editing_metrics.get('cuts_per_minute', 0):.1f}` | Edit tempo and cut density |",
                f"| **Pacing Category** | **{self.editing_metrics.get('pacing_category', 'Unknown')}** | Categorical tempo classification |",
                f"| **Speech Coverage** | `{self.editing_metrics.get('speech_coverage_ratio', 0) * 100:.1f}%` | Percentage of timeline with dialogue/VO |",
                f"| **Dialogue Pace** | `{self.editing_metrics.get('words_per_minute', 0):.0f} WPM` | Spoken words per minute |",
                f"| **Fast Cuts (<1s / <2s)** | `{self.editing_metrics.get('fast_cuts_under_1s', 0)} / {self.editing_metrics.get('fast_cuts_under_2s', 0)}` | Rapid montage / sub-2s cuts |",
                f"| **Avg Scene Motion** | `{self.editing_metrics.get('avg_motion_score', 0):.2f}` | Normalized visual motion intensity (0-1) |",
                "",
            ])
            t_counts = self.editing_metrics.get("transition_counts")
            if t_counts:
                lines.extend([
                    "### Detected Cuts & Transitions",
                    "",
                    "| Transition Type | Count |",
                    "|:---|:---|",
                ])
                for tt, cnt in t_counts.items():
                    lines.append(f"| `{tt}` | {cnt} |")
                lines.append("")
            dist = self.editing_metrics.get("shot_scale_distribution")
            if dist:
                lines.extend([
                    "### Shot Framing Distribution",
                    "",
                    "| Shot Type | Count | Percentage |",
                    "|:---|:---|:---|",
                ])
                total_shots = max(1, sum(dist.values()))
                for shot_type, count in dist.items():
                    pct = (count / total_shots) * 100
                    lines.append(f"| {shot_type.title()} | {count} | {pct:.1f}% |")
                lines.append("")
        else:
            lines.append("*(No quantitative metrics recorded)*\n")

        lines.extend([
            "---",
            "",
            "## 2. 🎥 Visual Craft & Camera Language",
            "",
        ])
        for dim in [self.editing_rhythm, self.visual_storytelling, self.camera_dynamics, self.color_lighting]:
            if dim:
                lines.append(f"### {dim.label}")
                lines.append(f"- **Assessment**: **{dim.value}** (Score: `{dim.score:.2f}`)")
                if dim.notes:
                    lines.append(f"- **Director Notes**: {dim.notes}")
                lines.append("")

        lines.extend([
            "---",
            "",
            "## 3. 📖 Narrative Architecture & Storytelling Style",
            "",
        ])
        for dim in [self.narrative_arc, self.hook_strategy, self.emotional_tone, self.audio_pacing]:
            if dim:
                lines.append(f"### {dim.label}")
                lines.append(f"- **Assessment**: **{dim.value}** (Score: `{dim.score:.2f}`)")
                if dim.notes:
                    lines.append(f"- **Director Notes**: {dim.notes}")
                lines.append("")

        if self.editing_rules:
            lines.extend([
                "---",
                "",
                "## 4. 📐 Editing Rules for Recreating This Style",
                "",
            ])
            for idx, rule in enumerate(self.editing_rules, 1):
                clean_rule = rule.lstrip("- 0123456789.")
                lines.append(f"{idx}. {clean_rule}")
            lines.append("")

        if self.reference_scenes:
            lines.extend([
                "---",
                "",
                "## 5. 🎞️ Reference Scene-by-Scene Analysis",
                "",
            ])
            for sc in self.reference_scenes:
                st = float(sc.get("start_time", 0.0))
                en = float(sc.get("end_time", 0.0))
                mood = sc.get("mood") or "neutral"
                vis = str(sc.get("visual_description") or "").strip()
                dlg = str(sc.get("dialogue") or "").strip()
                lines.append(f"- **[{st:.1f}s – {en:.1f}s]** (*{mood}*): {vis}")
                if dlg:
                    lines.append(f"  - Dialogue: \"{dlg}\"")
            lines.append("")

        return "\n".join(lines)

    def save_json(self, path: str) -> None:
        """Export style profile as JSON."""
        import json
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.model_dump(), f, indent=2)

    @classmethod
    def load_json(cls, path: str) -> "VideoStyle":
        """Load style profile from JSON file."""
        import json
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)