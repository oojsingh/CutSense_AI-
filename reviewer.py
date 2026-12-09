"""Reviewer: watch rendered video frames vs script → score + feedback (closed loop)."""

from __future__ import annotations

import json
import re

import requests
from rich.console import Console

from config import Config
from frame_extractor import extract_frames, extract_frames_adaptive, cleanup_frames
from models import FrameDescription, ReviewIssue, ReviewResult, VideoStyle
from visual_analyzer import analyze_frames, format_timestamp

console = Console()

BOILERPLATE_WORDS = {
    "the", "a", "an", "in", "on", "at", "of", "and", "with", "shows", "video",
    "frame", "camera", "framing", "shot", "captures", "setting", "mood",
    "background", "foreground", "appears", "visible", "suggesting", "indicating",
    "reflecting", "outdoor", "bustling", "lively", "vibrant", "people", "crowd",
    "scene", "displaying", "giving", "view", "image", "cut", "close", "up",
    "medium", "wide", "establishing",
}


def _extract_content_words(text: str) -> set[str]:
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    return words - BOILERPLATE_WORDS


def _is_similar_frame(desc_a: str, desc_b: str, threshold: float = 0.50) -> bool:
    wa = _extract_content_words(desc_a)
    wb = _extract_content_words(desc_b)
    if not wa or not wb:
        return False
    overlap = len(wa & wb)
    sim = overlap / max(len(wa), len(wb))
    return sim >= threshold


def _format_rendered_timeline(
    frame_descs: list[FrameDescription],
    optical_shots: list[dict] | None = None,
) -> str:
    """Group frames from rendered video into a clean shot timeline using optical cuts when available."""
    if not frame_descs:
        return "(No frames extracted from rendered video)"

    if optical_shots:
        lines: list[str] = []
        for idx, sh in enumerate(optical_shots, 1):
            s_t = float(sh.get("start_time", 0.0))
            e_t = float(sh.get("end_time", s_t + 1.0))
            matched = [fd.description.strip() for fd in frame_descs if s_t - 0.15 <= fd.timestamp <= e_t + 0.15]
            rep_desc = matched[0] if matched else frame_descs[min(idx - 1, len(frame_descs) - 1)].description.strip()
            s_start = format_timestamp(s_t)
            s_end = format_timestamp(e_t)
            lines.append(f"  Shot {idx} [{s_start} - {s_end}] ({s_t:.1f}s - {e_t:.1f}s): {rep_desc}")
        return "\n".join(lines)

    shots: list[dict] = []
    for fd in frame_descs:
        t = fd.timestamp
        desc = fd.description.strip()
        if not shots:
            shots.append({"start": t, "end": t + 1.0, "desc": desc, "count": 1})
        else:
            prev = shots[-1]
            if _is_similar_frame(prev["desc"], desc, threshold=0.30):
                prev["end"] = t + 1.0
                prev["count"] += 1
            else:
                shots.append({"start": t, "end": t + 1.0, "desc": desc, "count": 1})

    lines = []
    for idx, s in enumerate(shots, 1):
        s_start = format_timestamp(s["start"])
        s_end = format_timestamp(s["end"])
        lines.append(f"  Shot {idx} [{s_start} - {s_end}] ({s['start']:.1f}s - {s['end']:.1f}s): {s['desc']}")
    return "\n".join(lines)


def _build_prompt(
    script: str | None,
    timeline_text: str,
    iteration: int,
    blank_beats: set[str] | None = None,
    style: VideoStyle | None = None,
    skip_beats: set[str] | None = None,
    target_duration: float | None = None,
) -> str:
    blank_note = ""
    if blank_beats:
        blank_note = f"""
NOTE ON INTENTIONAL BLANK PLACEHOLDERS:
The user explicitly chose to leave the following sections as BLANK SCREEN PLACEHOLDERS because raw footage is not available:
{', '.join(f"'{b}'" for b in blank_beats)}
Do NOT penalize these intentional placeholders as critical missing_coverage errors; treat them as intentional compliant placeholders.
"""

    skip_note = ""
    if skip_beats:
        skip_note = f"""
NOTE ON OMITTED SECTIONS:
The user chose to omit these sections from the edit: {', '.join(f"'{b}'" for b in skip_beats)}.
Do NOT penalize their absence.
"""

    pacing_target = "3 to 8 seconds"
    style_note = ""
    ref_dur = float(target_duration) if (target_duration and target_duration > 0) else None
    if style:
        asl = style.editing_metrics.get("average_shot_length_sec") if style.editing_metrics else None
        if ref_dur is None and style.editing_metrics and style.editing_metrics.get("total_duration_sec"):
            ref_dur = float(style.editing_metrics["total_duration_sec"])
        ref_shots = style.editing_metrics.get("shot_count") if style.editing_metrics else None
        if asl:
            pacing_target = f"~{float(asl):.1f}s average shot length (per reference style)"
        dur_str = f" | Target Total Duration: ~{ref_dur:.1f}s" if ref_dur else ""
        shot_str = f" | Reference Shot Count: ~{ref_shots}" if ref_shots else ""
        dur_eval = f"total duration (~{ref_dur:.0f}s), " if ref_dur else ""
        arc_str = f"\nReference Narrative Arc: {style.narrative_arc.value}" if style.narrative_arc else ""
        tone_str = f"\nReference Emotional Tone: {style.emotional_tone.value}" if style.emotional_tone else ""
        style_note = f"""
REFERENCE STYLE GUIDELINES:
Target Editing Rhythm: {style.editing_rhythm.value if style.editing_rhythm else 'Standard'}{dur_str}{shot_str}{arc_str}{tone_str}
Target Summary: {style.summary}
Evaluate pacing, {dur_eval}narrative alignment, and tonal flow with respect to these target style guidelines — prefer fewer unnecessary cuts over overly fragmented short cuts.
"""

    has_script = bool(script and script.strip())
    if has_script:
        from ai_planner import _extract_script_beats
        beats = _extract_script_beats(script or "")
        active_beats = [
            (bt, btxt) for bt, btxt in beats
            if not (skip_beats and any(s.lower() in bt.lower() for s in skip_beats))
        ]
        beat_list = "\n".join(
            f"   {idx}. {bt} — {btxt.splitlines()[0][:100]}"
            for idx, (bt, btxt) in enumerate(active_beats, start=1)
        )
        return f"""You are a professional film supervisor and editorial compliance auditor.
Your job is to objectively evaluate whether the rendered video adheres to the provided script/storyboard in chronological sequence, beat coverage, visual match, and pacing.

SCRIPT / STORYBOARD:
{script}

EXPECTED CHRONOLOGICAL BEATS ({len(active_beats)} sections):
{beat_list}
{blank_note}{skip_note}{style_note}
RENDERED VIDEO TIMELINE (shot-by-shot from the rendered output):
{timeline_text}

EVALUATION RUBRIC & DEDUCTIONS:
1. CHRONOLOGICAL ORDER (Weight: 35 points)
   - The video MUST follow the script/storyboard progression from Beat 1 through the final beat in order.
   - If sections occur out of order or jump backwards in the storyline, deduct 30-40 points and file an issue with issue_type: "order_error", severity: "critical".
2. BEAT & SCRIPT COVERAGE (Weight: 35 points)
   - Every active beat/scene listed above MUST be represented in the rendered timeline.
   - For every missing major beat or section, deduct 20-30 points and file an issue with issue_type: "missing_coverage", severity: "critical".
   - EXCEPTION: Sections flagged as intentional blank placeholders or omitted sections above are compliant and must not be marked critical.
3. VISUAL MATCH & ACCURACY (Weight: 20 points)
   - The visual content of each shot must align with what is described for that beat.
   - If footage is mismatched or irrelevant, deduct 15-20 points and file an issue with issue_type: "wrong_clip", severity: "critical" or "major".
4. PACING & STYLE ALIGNMENT (Weight: 10 points)
   - Shots should have well-paced durations ({pacing_target}). Overly abrupt flashes or lingering static holds are "bad_pacing" (severity "minor" or "major").

STRICT PASS/FAIL CRITERIA:
- Maximum score is 100.
- PASS THRESHOLD is 80 points.
- If there is ANY "critical" severity issue (such as order_error, missing_coverage, or wrong_clip), the score CANNOT exceed 65, and passed MUST be false.
- Grade objectively based solely on the actual rendered timeline vs. the script/storyboard above.

Return ONLY a valid JSON object matching this schema (do not include markdown ticks, no extra text):
{{
  "score": <calculated integer score between 0 and 100>,
  "passed": <true ONLY if score >= 80 AND zero critical issues, otherwise false>,
  "issues": [
    {{
      "issue_type": "order_error|missing_coverage|wrong_clip|bad_pacing",
      "severity": "critical|major|minor",
      "description": "<specific details of how the video failed compliance>",
      "affected_script_section": "<exact beat or scene name from the script>",
      "suggestion": "<actionable fix for the AI editor in the next iteration>"
    }}
  ],
  "feedback_summary": "<concise summary of compliance and main issues to fix>",
  "iteration": {iteration}
}}"""

    # Pure scriptless flow review fallback (when no script or auto-beats were provided)
    return f"""You are a senior film editor evaluating a scriptless / freeform assembly edit.
{style_note}
RENDERED VIDEO TIMELINE (shot-by-shot from the rendered output):
{timeline_text}

EVALUATION RUBRIC (100 points):
1. OPENING HOOK & NARRATIVE FLOW (35 points): Strong opening shot, coherent progression, satisfying ending.
2. VISUAL VARIETY & CONTINUITY (30 points): Good alternation of shot scales/angles; no redundant repetitive consecutive shots ("wrong_clip" if jarring).
3. PACING & RHYTHM (25 points): Shot durations fit {pacing_target} without awkward stalls or micro-cuts ("bad_pacing").
4. COMPLETENESS (10 points): No empty/corrupted segments ("missing_coverage" if timeline is empty).

PASS THRESHOLD: 80 points with zero critical issues.
Return ONLY valid JSON:
{{
  "score": <0-100>,
  "passed": <true|false>,
  "issues": [
    {{
      "issue_type": "order_error|missing_coverage|wrong_clip|bad_pacing",
      "severity": "critical|major|minor",
      "description": "<details>",
      "affected_script_section": "<Shot number or range>",
      "suggestion": "<actionable editorial fix>"
    }}
  ],
  "feedback_summary": "<concise summary>",
  "iteration": {iteration}
}}"""


def _parse_response(
    raw: str,
    iteration: int = 1,
    blank_beats: set[str] | None = None,
) -> ReviewResult:
    raw = raw.strip()
    # Strip reasoning tags if emitted
    raw = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.IGNORECASE).strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    data = None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", raw)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

    if not data or not isinstance(data, dict):
        # Fallback: extract score and passed with regex
        score_match = re.search(r'"score"\s*:\s*(\d+)', raw)
        passed_match = re.search(r'"passed"\s*:\s*(true|false)', raw, flags=re.IGNORECASE)
        score = int(score_match.group(1)) if score_match else 50
        passed = (passed_match.group(1).lower() == "true") if passed_match else (score >= 80)
        return ReviewResult(
            score=min(score, 60),
            passed=False,
            issues=[
                ReviewIssue(
                    issue_type="missing_coverage",
                    severity="critical",
                    description="Could not parse structured reviewer output; review failed.",
                    affected_script_section="All",
                    suggestion="Re-evaluate with structured JSON.",
                )
            ],
            feedback_summary="Review JSON parsing failed — defaulting to failing score.",
            iteration=iteration,
        )

    # Parse issues
    issues: list[ReviewIssue] = []
    for item in data.get("issues", []):
        try:
            issues.append(ReviewIssue(**item))
        except Exception:
            pass

    # Downgrade issues for sections that were intentionally left blank
    if blank_beats:
        for i in issues:
            if any(b.lower() in (i.affected_script_section or "").lower() for b in blank_beats):
                if i.severity == "critical":
                    i.severity = "minor"
                    i.description = f"[Intentional blank placeholder] {i.description}"

    score = int(data.get("score", 50))
    passed = bool(data.get("passed", False))
    summary = str(data.get("feedback_summary", ""))

    # Programmatic enforcement of script compliance
    has_critical = any(i.severity == "critical" for i in issues)
    
    # Calculate penalty-based score floor
    penalties = sum(
        35 if i.severity == "critical" else (15 if i.severity == "major" else 5)
        for i in issues
    )
    max_allowable_score = max(0, 100 - penalties)
    score = min(score, max_allowable_score)

    if has_critical:
        # Any critical issue (order error, missing scene, wrong clip) MUST fail review
        passed = False
        score = min(score, 65)

    if score < 80:
        passed = False

    return ReviewResult(
        score=score,
        passed=passed,
        issues=issues,
        feedback_summary=summary,
        iteration=data.get("iteration", iteration),
    )


def review_video(
    rendered_video: str,
    script: str | None,
    iteration: int,
    model: str | None = None,
    fps: int | None = None,
    blank_beats: set[str] | None = None,
    style: VideoStyle | None = None,
    skip_beats: set[str] | None = None,
    target_duration: float | None = None,
) -> ReviewResult:
    """Review rendered video against script/storyboard (or freeform quality rubric) using Ollama vision + LLM."""
    cfg = Config()
    model = model or cfg.vision_model

    console.print(f"🔍 Reviewing... (iteration {iteration})")

    # For longer videos (> 60s), sampling at 0.33-0.5 fps provides comprehensive coverage
    # while keeping Ollama vision review fast and responsive.
    if fps is None:
        try:
            from frame_extractor import _get_duration
            dur = _get_duration(rendered_video)
            if dur > 120:
                review_fps = 0.33
            elif dur > 60:
                review_fps = 0.5
            else:
                review_fps = 1.0
        except Exception:
            review_fps = 1.0
    else:
        review_fps = fps

    # Extract frames from rendered video (motion-adaptive by default for fast-cut coverage)
    optical_shots: list[dict] | None = None
    if fps is None and cfg.adaptive_fps:
        try:
            frames, dynamics = extract_frames_adaptive(
                rendered_video,
                min_fps=0.33,
                max_fps=2.5,
                max_frames=90,
            )
            optical_shots = dynamics.get("shots") if isinstance(dynamics, dict) else None
        except Exception:
            frames = extract_frames(rendered_video, fps=review_fps)
    else:
        frames = extract_frames(rendered_video, fps=review_fps)
    frame_descs = analyze_frames(frames, model=model)
    cleanup_frames()

    timeline_text = _format_rendered_timeline(frame_descs, optical_shots=optical_shots)
    prompt = _build_prompt(
        script,
        timeline_text,
        iteration,
        blank_beats=blank_beats,
        style=style,
        skip_beats=skip_beats,
        target_duration=target_duration,
    )

    resp = requests.post(
        f"{cfg.ollama_url}/api/generate",
        json={
            "model": cfg.llm_model,
            "prompt": prompt,
            "format": "json",
            "think": False,
            "stream": False,
            "options": {
                "num_ctx": 8192,
                "num_predict": 4096,
                "temperature": 0.1,
            },
        },
        timeout=180,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Ollama review request failed: {resp.text[:300]}")

    raw = resp.json().get("response", "")
    result = _parse_response(raw, iteration=iteration, blank_beats=blank_beats)

    console.print(f"   Score: {result.score}/100")
    if result.issues:
        for issue in result.issues:
            console.print(f"   ❌ [{issue.severity}] {issue.description}")
    if result.passed:
        console.print("   ✅ Passed review")
    else:
        console.print("   ❌ Failed review (requires refinement)")

    return result