"""Video Editing and Storytelling Style Analyzer.

Deconstructs a reference video into:
1. Quantitative Editing Metrics (Average Shot Length, Cut Frequency, Pacing Category, Speech Density)
2. Cinematic & Visual Craft (Shot Composition, Camera Dynamics, Color/Lighting Atmosphere)
3. Narrative Architecture & Storytelling (Narrative Arc, Hook Strategy, Emotional Tone, Audio Dynamic)
4. Emulation Guidelines (Concrete rules for an AI editor or human editor to replicate the style)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import requests
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from config import Config
from frame_extractor import (
    _get_duration,
    cleanup_frames,
    detect_cuts_and_transitions,
    extract_frames,
    extract_frames_adaptive,
)
from models import (
    FrameDescription,
    StyleDimension,
    TranscriptSegment,
    TransitionEvent,
    VideoScene,
    VideoStyle,
)
from scene_builder import build_scenes, format_scenes_text
from transcriber import transcribe
from visual_analyzer import analyze_frames, format_timestamp

console = Console()


# ---------------------------------------------------------------------------
# Visual & Cinematic Grammar Classifiers
# ---------------------------------------------------------------------------

SHOT_SCALE_PATTERNS = {
    "extreme_wide_shot": [
        r"\bextreme wide\b", r"\baerial\b", r"\bbird'?s?[- ]eye\b", r"\bdrone\b",
        r"\bvista\b", r"\bpanorama\b", r"\bhorizon\b", r"\blandscape\b"
    ],
    "extreme_close_up": [
        r"\bextreme close\b", r"\bmacro\b", r"\bdetail of\b", r"(?<!bird's )(?<!birds )\beyes?\b",
        r"\bfingers?\b", r"\btight macro\b", r"\bclose-up on (?:the )?(?:hands?|face|screen|badge)\b"
    ],
    "close_up": [
        r"\bclose[- ]?up\b", r"\bheadshot\b", r"\btight shot\b", r"\bportrait\b",
        r"\bface of\b", r"\bzoomed in on\b"
    ],
    "wide_shot": [
        r"\bwide shot\b", r"\bestablishing shot\b", r"\bfull shot\b", r"\bfull length\b",
        r"\bstreet\b", r"\bcrowd\b", r"\bstage\b", r"\bhall\b", r"\broom\b"
    ],
    "medium_shot": [
        r"\bmedium shot\b", r"\bmid[- ]?shot\b", r"\bwaist[- ]?up\b", r"\btorso\b",
        r"\bover[- ]the[- ]shoulder\b", r"\btwo[- ]shot\b", r"\bconversation\b"
    ],
}

CAMERA_MOTION_PATTERNS = {
    "static": [
        r"\bstatic\b", r"\bfixed\b", r"\blocked[- ]off\b", r"\btripod\b", r"\bstationary\b"
    ],
    "handheld": [
        r"\bhandheld\b", r"\bshaky\b", r"\borganic motion\b", r"\brun[- ]and[- ]gun\b",
        r"\bdocumentary style\b", r"\bstepped motion\b"
    ],
    "pan_tilt": [
        r"\bpanning\b", r"\bpans\b", r"\btilting\b", r"\btilts\b", r"\bswivel\b", r"\bsweep\b"
    ],
    "tracking_dolly": [
        r"\btracking\b", r"\bdolly\b", r"\bfollowing\b", r"\bpush(?:ing)? in\b",
        r"\bpull(?:ing)? (?:back|out)\b", r"\bgliding\b", r"\bsteadicam\b", r"\bwalkthrough\b"
    ],
    "zoom": [
        r"\bzoom(?:ing)?\b", r"\bcrash zoom\b", r"\bslow zoom\b", r"\bscale shift\b"
    ],
}

LIGHTING_MOOD_PATTERNS = {
    "high_key_bright": [
        r"\bbright\b", r"\bsunny\b", r"\bdaylight\b", r"\bwell[- ]lit\b", r"\bhigh[- ]key\b",
        r"\bopen sky\b", r"\bwhite\b", r"\bvibrant sunlight\b"
    ],
    "low_key_moody": [
        r"\bdark\b", r"\bshadow\b", r"\blow[- ]key\b", r"\bnight\b", r"\bsilhouette\b",
        r"\bmoody\b", r"\bdim\b", r"\bnoir\b", r"\bdramatic lighting\b"
    ],
    "warm_golden": [
        r"\bwarm\b", r"\bgolden\b", r"\bsunset\b", r"\bamber\b", r"\borange\b",
        r"\byellow\b", r"\bgolden hour\b", r"\bcandlelight\b"
    ],
    "cool_clinical": [
        r"\bcool\b", r"\bblue\b", r"\bcyan\b", r"\bcold\b", r"\bfluorescent\b",
        r"\bclinical\b", r"\bmetallic\b"
    ],
    "saturated_vibrant": [
        r"\bvibrant\b", r"\bcolorful\b", r"\bsaturated\b", r"\bsaffron\b", r"\blively\b",
        r"\brich colors?\b"
    ],
    "desaturated_muted": [
        r"\bmuted\b", r"\bdesaturated\b", r"\bmonochrome\b", r"\bgrayscale\b",
        r"\bearthy\b", r"\bpale\b", r"\bdull\b"
    ],
}


def classify_shot_scale(text: str) -> str:
    """Classify visual text into a primary shot scale."""
    text_lower = text.lower()
    for scale, patterns in SHOT_SCALE_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, text_lower):
                return scale
    return "medium_shot"  # default mid-ground


def classify_camera_motion(text: str) -> str:
    """Classify visual text into camera movement style."""
    text_lower = text.lower()
    for motion, patterns in CAMERA_MOTION_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, text_lower):
                return motion
    return "static"


def classify_lighting_mood(text: str) -> str:
    """Classify visual text into dominant lighting/color atmosphere."""
    text_lower = text.lower()
    for mood, patterns in LIGHTING_MOOD_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, text_lower):
                return mood
    return "natural"


# ---------------------------------------------------------------------------
# Quantitative Metrics Engine
# ---------------------------------------------------------------------------

def compute_editing_metrics(
    total_duration: float,
    shots: list[VideoScene],
    transcripts: list[TranscriptSegment] | None = None,
    transitions: list[dict[str, Any]] | None = None,
    avg_motion_score: float = 0.0,
) -> dict[str, Any]:
    """Compute deterministic editing rhythm and narrative audio pacing statistics."""
    total_duration = max(0.1, float(total_duration))
    shot_count = max(1, len(shots))

    shot_lengths: list[float] = []
    scale_dist: dict[str, int] = {
        "extreme_close_up": 0,
        "close_up": 0,
        "medium_shot": 0,
        "wide_shot": 0,
        "extreme_wide_shot": 0,
    }
    motion_dist: dict[str, int] = {
        "static": 0,
        "handheld": 0,
        "pan_tilt": 0,
        "tracking_dolly": 0,
        "zoom": 0,
    }
    mood_dist: dict[str, int] = {}

    for s in shots:
        dur = max(0.15, float(s.end_time - s.start_time))
        shot_lengths.append(dur)

        desc = (s.visual_description or "")
        sc = classify_shot_scale(desc)
        scale_dist[sc] = scale_dist.get(sc, 0) + 1

        mo = classify_camera_motion(desc)
        motion_dist[mo] = motion_dist.get(mo, 0) + 1

        lm = classify_lighting_mood(desc)
        mood_dist[lm] = mood_dist.get(lm, 0) + 1

    asl = sum(shot_lengths) / len(shot_lengths)
    med_sl = statistics.median(shot_lengths) if shot_lengths else asl
    stdev_sl = statistics.stdev(shot_lengths) if len(shot_lengths) > 1 else 0.0
    cpm = (shot_count / total_duration) * 60.0
    fast_under_1s = sum(1 for d in shot_lengths if d < 1.0)
    fast_under_2s = sum(1 for d in shot_lengths if d < 2.0)

    transition_counts: dict[str, int] = {}
    if transitions:
        for tr in transitions:
            tt = str(tr.get("transition_type", "hard_cut"))
            transition_counts[tt] = transition_counts.get(tt, 0) + 1

    # Categorize pacing based on standard cinematic editing thresholds
    if asl < 2.0:
        pacing_cat = "Hyper-Fast / Montage"
        pace_score = 0.95
    elif asl < 3.5:
        pacing_cat = "Fast / Dynamic Commercial"
        pace_score = 0.80
    elif asl < 6.5:
        pacing_cat = "Moderate / Standard Narrative"
        pace_score = 0.55
    else:
        pacing_cat = "Slow / Meditative Cinematic"
        pace_score = 0.25

    # Speech and dialogue statistics
    speech_duration = 0.0
    total_words = 0
    if transcripts:
        for t in transcripts:
            dur = max(0.0, float(t.end_time - t.start_time))
            speech_duration += dur
            total_words += len(t.text.split())

    speech_coverage = min(1.0, speech_duration / total_duration)
    wpm = (total_words / total_duration) * 60.0 if total_duration > 0 else 0.0

    if speech_coverage > 0.60:
        dialogue_tempo = "Voiceover / Dialogue Heavy"
    elif speech_coverage > 0.25:
        dialogue_tempo = "Balanced Dialogue & Atmosphere"
    else:
        dialogue_tempo = "Visual / Music-Driven (Sparse Dialogue)"

    return {
        "total_duration_sec": round(total_duration, 2),
        "shot_count": shot_count,
        "average_shot_length_sec": round(asl, 2),
        "median_shot_length_sec": round(med_sl, 2),
        "min_shot_length_sec": round(min(shot_lengths), 2),
        "max_shot_length_sec": round(max(shot_lengths), 2),
        "shot_length_stdev": round(stdev_sl, 2),
        "cuts_per_minute": round(cpm, 1),
        "fast_cuts_under_1s": fast_under_1s,
        "fast_cuts_under_2s": fast_under_2s,
        "transition_counts": transition_counts,
        "avg_motion_score": round(float(avg_motion_score), 3),
        "pacing_category": pacing_cat,
        "pacing_score": pace_score,
        "speech_coverage_ratio": round(speech_coverage, 3),
        "speech_duration_sec": round(speech_duration, 2),
        "total_words": total_words,
        "words_per_minute": round(wpm, 1),
        "dialogue_tempo": dialogue_tempo,
        "shot_scale_distribution": scale_dist,
        "camera_motion_distribution": motion_dist,
        "color_lighting_distribution": mood_dist,
    }


# ---------------------------------------------------------------------------
# LLM Storytelling & Directorial Style Synthesis
# ---------------------------------------------------------------------------

def _build_style_prompt(
    video_name: str,
    metrics: dict[str, Any],
    shots: list[VideoScene],
    transcripts: list[TranscriptSegment] | None = None,
) -> str:
    """Construct an expert directorial style deconstruction prompt for the LLM."""
    timeline_lines = []
    for idx, s in enumerate(shots, 1):
        s_dur = s.end_time - s.start_time
        line = f"Shot {idx} [{format_timestamp(s.start_time)} - {format_timestamp(s.end_time)}] ({s_dur:.1f}s): {s.visual_description}"
        if s.dialogue:
            line += f" | Dialogue: \"{s.dialogue}\""
        timeline_lines.append(line)
    timeline_str = "\n".join(timeline_lines[:60])  # Cap at 60 shots to avoid token overflow

    speech_info = (
        f"Speech Coverage: {metrics['speech_coverage_ratio']*100:.1f}% ({metrics['total_words']} words, ~{metrics['words_per_minute']:.0f} WPM) - {metrics['dialogue_tempo']}"
        if transcripts
        else "Audio: No dialogue detected or instrumental"
    )

    return f"""You are an award-winning film director, cinematic editor, and master narrative theorist.
Your mission is to perform a rigorous analysis of the editing and storytelling style of this reference video: '{video_name}'.

QUANTITATIVE EDITING & TIMING DATA:
- Total Runtime: {metrics['total_duration_sec']:.1f}s
- Total Cuts/Shots: {metrics['shot_count']}
- Average Shot Length (ASL): {metrics['average_shot_length_sec']:.2f} seconds
- Cuts Per Minute: {metrics['cuts_per_minute']:.1f} CPM
- Fast Cuts (<1s / <2s): {metrics.get('fast_cuts_under_1s', 0)} / {metrics.get('fast_cuts_under_2s', 0)}
- Avg Visual Motion Intensity (0-1): {metrics.get('avg_motion_score', 0.0):.2f}
- Detected Transitions: {json.dumps(metrics.get('transition_counts', {}))}
- Pacing Classification: {metrics['pacing_category']}
- {speech_info}
- Shot Framing Counts: {json.dumps(metrics.get('shot_scale_distribution', {}))}
- Camera Motion Counts: {json.dumps(metrics.get('camera_motion_distribution', {}))}

TIMELINE BREAKDOWN (Sampled Shots):
{timeline_str}

REQUIRED ANALYSIS DIMENSIONS:
1. EDITING RHYTHM: Pacing momentum, cut frequency, shot duration consistency vs dynamic acceleration.
2. VISUAL STORYTELLING: Shot scale progression, juxtaposition, spatial clarity, visual motifs.
3. CAMERA DYNAMICS: Energy of the camera (static/deliberate, handheld/organic, gliding/stabilized).
4. COLOR & LIGHTING ATMOSPHERE: Lighting palette (natural, moody/low-key, warm/golden), contrast, emotional texture.
5. NARRATIVE ARC: Structural blueprint (3-act, problem-solution, hook-story-payoff, montage, non-linear).
6. HOOK STRATEGY: How the first 3-5 seconds capture curiosity and establish visual or conceptual stakes.
7. EMOTIONAL TONE & TRAJECTORY: Mood trajectory from opening to climax to conclusion.
8. AUDIO PACING: Dialogue vs ambient silence vs musical rhythm, breathing room.
9. DIRECTORIAL SUMMARY: 2-3 sentence overarching aesthetic thesis.
10. EDITING RULES: 3 to 5 precise, prescriptive, numbered instructions that an editor must follow to faithfully reproduce this exact editing and storytelling style.
11. NARRATIVE BEATS: Ordered sequence of major narrative beats/acts from start to finish of the video so another edit can mirror its exact storytelling progression.

OUTPUT FORMAT:
Respond ONLY with a valid JSON object matching this schema exactly (no markdown formatting outside JSON):
{{
  "editing_rhythm": {{
    "value": "<concise summary of pacing e.g. 'Fast-cut rhythmic montage, ~2.1s ASL'>",
    "score": <float 0.0 to 1.0 indicating intensity/speed>,
    "notes": "<analytical insights on transitions, tempo variation, and timing>"
  }},
  "visual_storytelling": {{
    "value": "<concise summary of framing e.g. 'Wide establishing opening progressing to intimate close-ups'>",
    "score": <float 0.0 to 1.0 indicating framing diversity/complexity>,
    "notes": "<notes on visual grammar and composition>"
  }},
  "camera_dynamics": {{
    "value": "<e.g. 'Handheld documentary realism with reactive tracking'>",
    "score": <float 0.0 to 1.0 indicating kinetic motion energy>,
    "notes": "<notes on camera motion impact>"
  }},
  "color_lighting": {{
    "value": "<e.g. 'Naturalistic warm daylight with saturated cultural accents'>",
    "score": <float 0.0 to 1.0 indicating stylistic saturation/contrast>,
    "notes": "<notes on lighting and color grading mood>"
  }},
  "narrative_arc": {{
    "value": "<e.g. 'Linear experiential journey: Dawn anticipation → High-energy struggle → Triumphant arrival'>",
    "score": <float 0.0 to 1.0 indicating narrative complexity>,
    "notes": "<breakdown of how the story develops and resolves>"
  }},
  "hook_strategy": {{
    "value": "<e.g. 'Immediate visual spectacle with high contrast and ambient swell within first 2s'>",
    "score": <float 0.0 to 1.0 indicating hook aggressiveness>,
    "notes": "<analysis of the opening hook>"
  }},
  "emotional_tone": {{
    "value": "<e.g. 'Reverent and contemplative shifting into communal celebration'>",
    "score": <float 0.0 to 1.0 indicating emotional intensity>,
    "notes": "<notes on the emotional journey>"
  }},
  "audio_pacing": {{
    "value": "<e.g. 'Ambient soundscape punctuated by authentic voice clips and rhythmic pauses'>",
    "score": <float 0.0 to 1.0 indicating audio density>,
    "notes": "<notes on dialogue, silence, and audio-visual synchrony>"
  }},
  "summary": "<2-3 sentence executive summary of the video's directorial identity and editing aesthetic>",
  "editing_rules": [
    "<Rule 1: specific guidance on cut lengths and pacing>",
    "<Rule 2: specific guidance on shot sequencing and framing>",
    "<Rule 3: specific guidance on emotional tone and transitions>",
    "<Rule 4: specific guidance on audio/dialogue timing>"
  ],
  "narrative_beats": [
    {{
      "role": "<e.g. Opening Hook / Social Context / Turning Point / Quiet Resolution>",
      "visual_focus": "<what is shown and framing progression in this beat>",
      "emotional_tone": "<tone/energy>",
      "duration_sec": <float seconds>
    }}
  ]
}}"""


def _parse_style_response(
    raw: str,
    video_path: str,
    metrics: dict[str, Any],
    transitions: list[dict[str, Any]] | None = None,
) -> VideoStyle:
    """Parse JSON response from Ollama with robust fallbacks for markdown ticks or reasoning tags."""
    cleaned = raw.strip()
    # Strip <think> reasoning blocks if model emitted them
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    data: dict[str, Any] = {}
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback regex search for outer JSON object
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            try:
                data = json.loads(match.group(0))
            except Exception:
                pass

    def _extract_dim(key: str, default_label: str, default_val: str, default_score: float) -> StyleDimension:
        sub = data.get(key)
        if isinstance(sub, dict):
            return StyleDimension(
                name=key,
                label=default_label,
                value=str(sub.get("value") or default_val),
                score=float(sub.get("score") or default_score),
                notes=str(sub.get("notes") or ""),
            )
        return StyleDimension(
            name=key,
            label=default_label,
            value=default_val,
            score=default_score,
            notes="",
        )

    # Defaults derived from quantitative metrics
    asl = metrics.get("average_shot_length_sec", 4.0)
    pace_cat = metrics.get("pacing_category", "Moderate / Standard Narrative")
    pace_score = metrics.get("pacing_score", 0.5)

    editing_rhythm = _extract_dim(
        "editing_rhythm",
        "Editing Rhythm & Pacing",
        f"{pace_cat} (ASL: ~{asl:.1f}s/shot)",
        pace_score,
    )
    visual_storytelling = _extract_dim(
        "visual_storytelling",
        "Visual Storytelling & Framing",
        "Varied multi-scale composition from wide establishing to intimate close-ups",
        0.65,
    )
    camera_dynamics = _extract_dim(
        "camera_dynamics",
        "Camera Dynamics & Motion",
        "Fluid mix of grounded static shots and reactive tracking movement",
        0.50,
    )
    color_lighting = _extract_dim(
        "color_lighting",
        "Color & Lighting Atmosphere",
        "Naturalistic ambient lighting with authentic location texture",
        0.60,
    )
    narrative_arc = _extract_dim(
        "narrative_arc",
        "Narrative Structure & Arc",
        "Chronological story progression building toward climax and thematic resolution",
        0.70,
    )
    hook_strategy = _extract_dim(
        "hook_strategy",
        "Hook & Opening Dynamics",
        "Engaging initial shot establishing environment and thematic stakes within 3s",
        0.75,
    )
    emotional_tone = _extract_dim(
        "emotional_tone",
        "Emotional Tone & Trajectory",
        "Evocative atmosphere evolving with narrative momentum",
        0.65,
    )
    audio_pacing = _extract_dim(
        "audio_pacing",
        "Audio Dynamics & Dialogue Pacing",
        metrics.get("dialogue_tempo", "Balanced dialogue and ambient presence"),
        metrics.get("speech_coverage_ratio", 0.5),
    )

    summary = str(data.get("summary") or (
        f"A {pace_cat.lower()} visual piece characterized by an average shot duration of "
        f"{asl:.1f}s, purposeful camera movement, and structured narrative progression."
    ))

    rules: list[str] = []
    raw_rules = data.get("editing_rules", [])
    if isinstance(raw_rules, list) and raw_rules:
        rules = [str(r).strip() for r in raw_rules if str(r).strip()]
    if not rules:
        rules = [
            f"Maintain an average shot duration close to {asl:.1f} seconds to match the reference tempo.",
            "Establish geography with wide context before cutting into tighter medium and close-up perspectives.",
            "Cut on action or dialogue cadences to preserve fluid narrative rhythm.",
            "Allow moments of ambient visual breathing room between high-density narrative beats.",
        ]

    narrative_beats: list[dict[str, Any]] = []
    raw_beats = data.get("narrative_beats", [])
    if isinstance(raw_beats, list):
        for nb in raw_beats:
            if isinstance(nb, dict):
                narrative_beats.append(nb)

    transition_objs = [TransitionEvent(**t) for t in (transitions or [])]

    return VideoStyle(
        source_video=video_path,
        editing_rhythm=editing_rhythm,
        visual_storytelling=visual_storytelling,
        camera_dynamics=camera_dynamics,
        color_lighting=color_lighting,
        narrative_arc=narrative_arc,
        hook_strategy=hook_strategy,
        emotional_tone=emotional_tone,
        audio_pacing=audio_pacing,
        editing_rules=rules,
        narrative_beats=narrative_beats,
        editing_metrics=metrics,
        transitions=transition_objs,
        summary=summary,
        raw_analysis=data,
    )


# ---------------------------------------------------------------------------
# Visual Terminal Report (Rich UI)
# ---------------------------------------------------------------------------

def print_style_report(style: VideoStyle) -> None:
    """Print an executive visual terminal dashboard of the style analysis."""
    v_name = os.path.basename(style.source_video) if style.source_video else "Video"
    m = style.editing_metrics or {}

    console.print()
    console.print(
        Panel(
            f"[bold cyan]{v_name}[/bold cyan]\n"
            f"[italic white]{style.summary}[/italic white]",
            title="🎬 [bold]Video Editing & Storytelling Style Dossier[/bold]",
            border_style="cyan",
        )
    )

    # 1. Quantitative Metrics Table
    m_table = Table(title="⏱️ Quantitative Editing & Pacing Metrics", border_style="dim", header_style="bold yellow")
    m_table.add_column("Metric", style="bold")
    m_table.add_column("Measurement", justify="right")
    m_table.add_column("Cinematic Assessment", style="dim")

    dur = m.get("total_duration_sec", 0.0)
    asl = m.get("average_shot_length_sec", 0.0)
    cpm = m.get("cuts_per_minute", 0.0)
    shots = m.get("shot_count", 0)
    pacing = m.get("pacing_category", "Unknown")
    speech_pct = m.get("speech_coverage_ratio", 0.0) * 100
    wpm = m.get("words_per_minute", 0.0)

    m_table.add_row("Total Runtime", f"{dur:.1f}s", f"{format_timestamp(dur)}")
    m_table.add_row("Total Cuts / Shots", f"{shots} shots", f"Cut density: {cpm:.1f} CPM")
    m_table.add_row("Average Shot Length (ASL)", f"{asl:.2f}s", f"Pacing: [bold green]{pacing}[/bold green]")
    m_table.add_row("Median Shot Length", f"{m.get('median_shot_length_sec', 0.0):.2f}s", f"Min {m.get('min_shot_length_sec', 0.0):.1f}s / Max {m.get('max_shot_length_sec', 0.0):.1f}s")
    m_table.add_row("Fast Cuts (<1s / <2s)", f"{m.get('fast_cuts_under_1s', 0)} / {m.get('fast_cuts_under_2s', 0)}", f"Avg Motion Intensity: {m.get('avg_motion_score', 0.0):.2f}")
    t_counts = m.get("transition_counts") or {}
    if t_counts:
        t_str = ", ".join(f"{k}: {v}" for k, v in t_counts.items())
        m_table.add_row("Detected Transitions", f"{sum(t_counts.values())} total", t_str)
    m_table.add_row("Speech Coverage", f"{speech_pct:.1f}%", f"{wpm:.0f} WPM ({m.get('dialogue_tempo', 'N/A')})")
    console.print(m_table)

    # 2. Visual & Camera Craft Table
    v_table = Table(title="🎥 Visual Grammar & Camera Language", border_style="dim", header_style="bold magenta")
    v_table.add_column("Dimension", style="bold")
    v_table.add_column("Style Profile", style="cyan")
    v_table.add_column("Director Insights", style="dim")

    for dim in [style.editing_rhythm, style.visual_storytelling, style.camera_dynamics, style.color_lighting]:
        if dim:
            v_table.add_row(dim.label, dim.value, dim.notes)
    console.print(v_table)

    # 3. Narrative & Storytelling Dynamics Table
    n_table = Table(title="📖 Narrative Architecture & Storytelling Style", border_style="dim", header_style="bold green")
    n_table.add_column("Dimension", style="bold")
    n_table.add_column("Narrative Execution", style="green")
    n_table.add_column("Story Impact", style="dim")

    for dim in [style.narrative_arc, style.hook_strategy, style.emotional_tone, style.audio_pacing]:
        if dim:
            n_table.add_row(dim.label, dim.value, dim.notes)
    console.print(n_table)

    # 4. Editorial Guidelines Box
    if style.editing_rules:
        rule_lines = []
        for i, r in enumerate(style.editing_rules, 1):
            clean_r = r.lstrip("- 0123456789.")
            rule_lines.append(f"[bold yellow]{i}.[/bold yellow] {clean_r}")
        console.print(
            Panel(
                "\n".join(rule_lines),
                title="📐 [bold]Editorial Rules to Emulate This Style[/bold]",
                border_style="yellow",
            )
        )
    console.print()


# ---------------------------------------------------------------------------
# Core Public API
# ---------------------------------------------------------------------------

def analyze_video_style(
    video_path: str,
    fps: float | int | None = None,
    vision_model: str | None = None,
    llm_model: str | None = None,
    whisper_model: str | None = None,
    language: str | None = None,
    output_json: str | None = None,
    output_report: str | None = None,
    no_cache: bool = False,
    verbose: bool = False,
) -> VideoStyle:
    """Analyze a reference video to extract comprehensive editing and storytelling style."""
    cfg = Config()
    vision_model = vision_model or cfg.vision_model
    llm_model = llm_model or cfg.llm_model
    whisper_model = whisper_model or cfg.whisper_model
    language = language or cfg.language

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    video_name = os.path.basename(video_path)
    stem = os.path.splitext(video_name)[0]
    duration = _get_duration(video_path)

    mode_label = "Adaptive Motion-Based FPS (0.35-3.0 fps)" if fps is None else f"Fixed {float(fps)} fps"
    console.print(f"\n[bold cyan]🎞️  Analyzing Editing & Storytelling Style for: {video_name}[/bold cyan]")
    console.print(f"   (Runtime: {duration:.1f}s | Sampling: {mode_label})")

    # Check style cache
    cache_dir = os.path.join(cfg.temp_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    mtime = os.path.getmtime(video_path) if os.path.exists(video_path) else 0
    cache_path = os.path.join(cache_dir, f"style_{stem}_{mtime:.0f}.json")

    if not no_cache and os.path.isfile(cache_path):
        try:
            cached_style = VideoStyle.load_json(cache_path)
            console.print("   ⚡ [green]Loaded style profile from cache[/green]")
            print_style_report(cached_style)
            if output_json:
                cached_style.save_json(output_json)
            if output_report:
                with open(output_report, "w", encoding="utf-8") as f:
                    f.write(cached_style.to_markdown_report())
            return cached_style
        except Exception:
            pass

    # Step 1: Optical Cut, Transition & Motion Detection
    console.print("   1/5 Detecting fast cuts, transitions, and scene motion...")
    dynamics: dict[str, Any] = {}
    try:
        dynamics = detect_cuts_and_transitions(video_path)
        t_counts = dynamics.get("transition_counts", {})
        t_summary = ", ".join(f"{k}={v}" for k, v in t_counts.items()) or "continuous shot"
        console.print(
            f"   🎞️  Detected {len(dynamics.get('shots', []))} shots | "
            f"Transitions: {t_summary} | Avg motion: {dynamics.get('avg_motion_score', 0.0):.2f}"
        )
    except Exception as e:
        console.print(f"   [yellow]⚠ Optical cut detection warning ({e}), falling back to text clustering[/yellow]")

    # Step 2: Speech Transcription (Audio pacing)
    console.print("   2/5 Transcribing audio and measuring speech density...")
    transcripts: list[TranscriptSegment] = []
    try:
        transcripts = transcribe(video_path, model_size=whisper_model, language=language)
    except Exception as e:
        console.print(f"   [yellow]⚠ Speech transcription skipped ({e})[/yellow]")

    # Step 3: Variable-Pace Frame Extraction & Vision Analysis (matching raw footage ingestion)
    if fps is None:
        cache_tag = "adaptive"
    else:
        fps_f = float(fps)
        cache_tag = f"{int(fps_f)}fps" if fps_f.is_integer() else f"{fps_f}fps"
    frame_cache_file = os.path.join(cache_dir, f"{stem}_{cache_tag}_{vision_model.replace(':', '_')}.json")
    frame_descs: list[FrameDescription] = []

    if not no_cache and os.path.isfile(frame_cache_file):
        try:
            with open(frame_cache_file, "r", encoding="utf-8") as f:
                cdata = json.load(f)
            if cdata.get("mtime") == mtime and "frame_descriptions" in cdata:
                frame_descs = [FrameDescription(**fd) for fd in cdata["frame_descriptions"]]
                console.print(f"   ⚡ [green]Loaded {len(frame_descs)} frame descriptions from cache[/green]")
        except Exception:
            frame_descs = []

    if not frame_descs:
        if fps is None:
            console.print("   3/5 Extracting variable-pace frames driven by scene motion & cuts...")
            frames, dynamics = extract_frames_adaptive(
                video_path,
                min_fps=0.35,
                max_fps=3.0,
                max_frames=140,
                dynamics=dynamics or None,
            )
        else:
            console.print(f"   3/5 Extracting frames at {float(fps)} fps...")
            frames = extract_frames(video_path, fps=float(fps))
        console.print(f"   4/5 Analyzing {len(frames)} keyframes with {vision_model}...")
        frame_descs = analyze_frames(frames, model=vision_model, video_name=video_name, verbose=verbose)
        cleanup_frames()
    else:
        console.print("   4/5 Visual analysis ready")

    # Step 4: Build Optical-Aligned Shots (identical to raw video scene analysis) & Compute Metrics
    optical_shots = dynamics.get("shots") if dynamics else None
    shots = build_scenes(frame_descs, transcripts, source_file=video_path, cuts=optical_shots)

    # Save raw-style scene cache + <stem>_descriptions.txt alongside Style DNA
    try:
        with open(frame_cache_file, "w", encoding="utf-8") as f:
            json.dump({
                "mtime": mtime,
                "frame_descriptions": [fd.model_dump() for fd in frame_descs],
                "scenes": [s.model_dump() for s in shots],
            }, f, indent=2)
    except Exception:
        pass

    ref_dir = os.path.dirname(video_path) or "."
    ref_desc_file = os.path.join(ref_dir, f"{stem}_descriptions.txt")
    try:
        with open(ref_desc_file, "w", encoding="utf-8") as f:
            f.write(format_scenes_text(shots))
        console.print(f"   📝 [green]Reference scene descriptions saved to: {ref_desc_file}[/green]")
    except Exception:
        pass

    metrics = compute_editing_metrics(
        duration,
        shots,
        transcripts,
        transitions=dynamics.get("transitions") if dynamics else None,
        avg_motion_score=dynamics.get("avg_motion_score", 0.0) if dynamics else 0.0,
    )

    # Step 5: LLM Directorial & Storytelling Synthesis
    console.print(f"   5/5 Synthesizing narrative arc & directorial style with {llm_model}...")
    prompt = _build_style_prompt(video_name, metrics, shots, transcripts)

    raw_response = ""
    try:
        resp = requests.post(
            f"{cfg.ollama_url}/api/generate",
            json={
                "model": llm_model,
                "prompt": prompt,
                "format": "json",
                "stream": False,
                "options": {
                    "num_ctx": 8192,
                    "num_predict": 4096,
                    "temperature": 0.2,
                },
            },
            timeout=180,
        )
        if resp.status_code == 200:
            raw_response = resp.json().get("response", "")
        else:
            console.print(f"   [yellow]⚠ Ollama LLM returned status {resp.status_code}, applying metric synthesis[/yellow]")
    except Exception as e:
        console.print(f"   [yellow]⚠ Ollama request failed ({e}), applying metric synthesis[/yellow]")

    style = _parse_style_response(
        raw_response,
        video_path,
        metrics,
        transitions=dynamics.get("transitions") if dynamics else None,
    )
    style.reference_scenes = [s.model_dump() for s in shots]

    # Cache result
    try:
        style.save_json(cache_path)
    except Exception:
        pass

    # Save exports
    if output_json:
        style.save_json(output_json)
        console.print(f"   💾 [green]Style profile JSON saved to: {output_json}[/green]")

    if output_report:
        with open(output_report, "w", encoding="utf-8") as f:
            f.write(style.to_markdown_report())
        console.print(f"   📝 [green]Style dossier report saved to: {output_report}[/green]")

    # Print dashboard
    print_style_report(style)
    return style


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze video editing rhythm, camera craft, and storytelling style (CutSense AI).",
    )
    parser.add_argument("video_path", help="Path to reference video file to analyze")
    parser.add_argument("--output", "-o", default=None, help="Save structured style profile to JSON file")
    parser.add_argument("--report", "-r", default=None, help="Save comprehensive markdown dossier report")
    parser.add_argument("--fps", type=float, default=None, help="Frame extraction rate (e.g. 1.0 or 0.5)")
    parser.add_argument("--vision-model", default=None, help="Ollama vision model (default: from config)")
    parser.add_argument("--llm-model", default=None, help="Ollama LLM model (default: from config)")
    parser.add_argument("--whisper-model", default=None, help="Whisper model size (default: small)")
    parser.add_argument("--language", "-l", default=None, help="Spoken language code (e.g. 'en')")
    parser.add_argument("--no-cache", action="store_true", help="Force re-analyzing video even if cached")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print detailed frame logs")

    args = parser.parse_args()

    analyze_video_style(
        video_path=args.video_path,
        fps=args.fps,
        vision_model=args.vision_model,
        llm_model=args.llm_model,
        whisper_model=args.whisper_model,
        language=args.language,
        output_json=args.output,
        output_report=args.report,
        no_cache=args.no_cache,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
