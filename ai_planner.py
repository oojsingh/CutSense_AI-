"""AI planner: scenes + script → edit plan (EDL) via Ollama LLM."""

from __future__ import annotations

import json
import os
import re

from typing import TYPE_CHECKING

import requests
from rich.console import Console

from config import Config
from models import EditInstruction, EditPlan, ReviewResult, VideoScene, VideoStyle

if TYPE_CHECKING:
    from vector_store import FootageVectorStore

console = Console()

MAX_SCENES_FOR_PROMPT = 120


def _summarize_scenes(scenes: list[VideoScene]) -> list[VideoScene]:
    """Condense consecutive micro-scenes from the same clip into coherent shot options."""
    if not scenes:
        return []
    condensed: list[VideoScene] = []
    for s in scenes:
        if (
            condensed
            and condensed[-1].source_file == s.source_file
            and (s.end_time - s.start_time < 2.5 or condensed[-1].end_time - condensed[-1].start_time < 2.5)
        ):
            prev = condensed[-1]
            prev.end_time = s.end_time
            if s.dialogue:
                prev.dialogue = (prev.dialogue or "") + " " + s.dialogue
        else:
            condensed.append(
                VideoScene(
                    scene_id=len(condensed) + 1,
                    source_file=s.source_file,
                    start_time=s.start_time,
                    end_time=s.end_time,
                    visual_description=s.visual_description,
                    dialogue=s.dialogue,
                    mood=s.mood,
                )
            )
    return condensed


def _extract_script_timecodes(script: str) -> dict:
    """Extract explicit timecodes and scene durations from the screenplay if present."""
    def _parse_tc(s: str) -> float:
        parts = [float(p) for p in s.strip().split(":")]
        if len(parts) == 2:
            return parts[0] * 60 + parts[1]
        elif len(parts) == 3:
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
        return float(parts[0])

    tc_pattern = re.compile(r"(?:Timecode\s*:\s*)?(\d+:\d{2})\s*[–\-—]\s*(\d+:\d{2})")
    blocks = re.split(r"(?i)(?=(?:Scene\s+\d+|Beat\s+\d+))", script)
    scene_targets = []
    for b in blocks:
        b = b.strip()
        if not b:
            continue
        first_line = b.splitlines()[0].strip()
        if re.match(r"(?i)^(?:Scene|Beat)\s+\d+", first_line):
            m = tc_pattern.search(b)
            if m:
                s_sec = _parse_tc(m.group(1))
                e_sec = _parse_tc(m.group(2))
                scene_targets.append({
                    "title": first_line,
                    "start": s_sec,
                    "end": e_sec,
                    "duration": max(1.0, e_sec - s_sec),
                })

    if not scene_targets:
        all_tcs = tc_pattern.findall(script)
        if all_tcs:
            for i, (start_str, end_str) in enumerate(all_tcs):
                s_sec = _parse_tc(start_str)
                e_sec = _parse_tc(end_str)
                scene_targets.append({
                    "title": f"Scene {i+1}",
                    "start": s_sec,
                    "end": e_sec,
                    "duration": max(1.0, e_sec - s_sec),
                })

    has_timecodes = len(scene_targets) > 0
    total_dur = max((s["end"] for s in scene_targets), default=0.0) if has_timecodes else 0.0

    return {
        "has_timecodes": has_timecodes,
        "total_target_seconds": total_dur,
        "scene_targets": scene_targets,
    }


def _get_clip_max_durations(scenes: list[VideoScene]) -> dict[str, float]:
    """Return physical video durations per normalized clip key (falling back to max scene end_time)."""
    spans: dict[str, float] = {}
    for s in scenes:
        raw_p = s.source_file or ""
        k = os.path.normcase(os.path.normpath(raw_p)) if raw_p else f"scene_{s.scene_id}"
        spans[k] = max(spans.get(k, 0.0), float(s.end_time or 0.0))

    # Override with true file duration when the file exists on disk so scenes never overshoot physical length
    checked: set[str] = set()
    for s in scenes:
        raw_p = s.source_file or ""
        if not raw_p:
            continue
        k = os.path.normcase(os.path.normpath(raw_p))
        if k in checked:
            continue
        checked.add(k)
        if os.path.isfile(raw_p):
            try:
                from frame_extractor import _get_duration
                td = float(_get_duration(raw_p) or 0.0)
                if td > 0:
                    spans[k] = td
            except Exception:
                pass
    return spans


def _resolve_style_pacing_targets(
    scenes: list[VideoScene],
    style: VideoStyle | None = None,
    target_duration: float | None = None,
) -> dict[str, float | int]:
    """Compute target duration, average shot length, and beat count from user goal + reference style."""
    clip_spans = _get_clip_max_durations(scenes)
    total_available = sum(clip_spans.values())

    metrics = (style.editing_metrics or {}) if style else {}
    ref_total = float(metrics.get("total_duration_sec") or 0.0)
    ref_shots = int(metrics.get("shot_count") or 0)
    ref_asl = float(metrics.get("average_shot_length_sec") or 0.0)

    raw_target = float(target_duration) if (target_duration and target_duration > 0) else ref_total
    eff_target = raw_target
    if eff_target > 0 and total_available > 0:
        eff_target = min(eff_target, total_available)

    eff_asl = max(1.5, min(35.0, ref_asl)) if ref_asl > 0 else 5.0

    if ref_shots > 0 and eff_asl >= 10.0:
        eff_beats = max(2, min(8, ref_shots))
    elif eff_target > 0:
        eff_beats = max(2, min(12, int(round(eff_target / max(3.0, eff_asl)))))
    else:
        eff_beats = min(max(3, len(clip_spans) or len(scenes)), 6)

    return {
        "total_available": round(total_available, 2),
        "ref_total": round(ref_total, 2),
        "eff_target": round(eff_target, 2),
        "eff_asl": round(eff_asl, 2),
        "ref_shots": ref_shots,
        "eff_beats": eff_beats,
    }


def _keyword_fallback(
    scenes: list[VideoScene],
    script: str,
    vector_store: FootageVectorStore | None = None,
    blank_beats: set[str] | None = None,
    skip_beats: set[str] | None = None,
    style: VideoStyle | None = None,
    target_duration: float | None = None,
) -> EditPlan:
    """Dynamic script-driven fallback: maps arbitrary script beats to footage using semantic RAG and keyword extraction."""
    # 1. Dynamically extract narrative beats from whatever script is provided
    beats = _extract_script_beats(script)

    # 2. Extract timecode targets if present in the script
    tc_info = _extract_script_timecodes(script)
    has_timecodes = tc_info["has_timecodes"]
    scene_targets = {st["title"].lower(): st for st in tc_info.get("scene_targets", [])}

    pacing = _resolve_style_pacing_targets(scenes, style=style, target_duration=target_duration)
    style_asl = float(pacing["eff_asl"])

    used_scene_ids = set()
    instructions = []

    for i, (beat_title, beat_text) in enumerate(beats, start=1):
        if skip_beats and any(s.lower() in beat_title.lower() for s in skip_beats):
            continue

        is_blank = blank_beats and any(b.lower() in beat_title.lower() for b in blank_beats)

        # Determine target duration dynamically from timecodes or reference style ASL
        target_dur = style_asl
        if has_timecodes:
            for title_key, st in scene_targets.items():
                if title_key in beat_title.lower() or beat_title.lower() in title_key:
                    target_dur = st["duration"]
                    break

        if is_blank:
            instructions.append(
                EditInstruction(
                    order=len(instructions) + 1,
                    source_file="__BLANK__",
                    source_start=0.0,
                    source_end=target_dur,
                    script_section=beat_title,
                    reason=f"Intentional blank placeholder for {beat_title}",
                    is_placeholder=True,
                )
            )
            continue

        best_scene = None

        # 1. Use semantic RAG retrieval with the beat's actual title and text
        if vector_store:
            query = f"{beat_title}: {beat_text[:300]}"
            matches = vector_store.retrieve_scenes(query, top_k=1, exclude_scene_ids=used_scene_ids)
            if matches:
                best_scene = matches[0]

        # 2. Dynamic content keyword overlap between beat text and scene descriptions
        if not best_scene:
            beat_words = set(re.findall(r"[a-z0-9]{3,}", (beat_title + " " + beat_text).lower()))
            best_overlap = 0
            for s in scenes:
                if s.scene_id in used_scene_ids:
                    continue
                s_words = set(re.findall(r"[a-z0-9]{3,}", ((s.visual_description or "") + " " + (s.dialogue or "")).lower()))
                overlap = len(beat_words & s_words)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_scene = s

        # 3. Unused scene fallback in chronological sequence
        if not best_scene:
            for s in scenes:
                if s.scene_id not in used_scene_ids:
                    best_scene = s
                    break

        if best_scene:
            used_scene_ids.add(best_scene.scene_id)
            s_start = float(best_scene.start_time)
            s_end = min(s_start + target_dur, float(best_scene.end_time))
            if s_end <= s_start:
                s_start = 0.0
                s_end = min(target_dur, float(best_scene.end_time))

            instructions.append(
                EditInstruction(
                    order=len(instructions) + 1,
                    source_file=best_scene.source_file,
                    source_start=s_start,
                    source_end=s_end,
                    script_section=beat_title,
                    reason=f"Semantic alignment: {best_scene.visual_description[:70]}",
                )
            )
        elif blank_beats is not None:
            instructions.append(
                EditInstruction(
                    order=len(instructions) + 1,
                    source_file="__BLANK__",
                    source_start=0.0,
                    source_end=target_dur,
                    script_section=beat_title,
                    reason=f"Blank placeholder for missing footage: {beat_title}",
                    is_placeholder=True,
                )
            )

    if not instructions and scenes:
        # Emergency safety fallback if script has no parseable beats
        for i, s in enumerate(scenes[:8], start=1):
            instructions.append(
                EditInstruction(
                    order=i,
                    source_file=s.source_file,
                    source_start=s.start_time,
                    source_end=min(s.start_time + 5.0, s.end_time),
                    script_section="Footage",
                    reason=f"Default sequence cut: {s.visual_description[:60]}",
                )
            )

    total_planned = sum(float(instr.source_end) - float(instr.source_start) for instr in instructions)
    return EditPlan(
        instructions=instructions,
        warnings=["Applied dynamic script-driven fallback alignment"],
        summary=f"Dynamically aligned {len(instructions)} narrative scenes totaling ~{total_planned:.1f}s",
    )


def _extract_script_beats(script: str) -> list[tuple[str, str]]:
    """Extract narrative beats or scenes from any screenplay, beat sheet, or free-form script."""
    if not script or not script.strip():
        return []

    lines = script.splitlines()
    beats: list[tuple[str, str]] = []
    current_title = ""
    current_lines: list[str] = []

    heading_pat = re.compile(
        r"^(?:Scene\s+\d+|Beat\s+\d+|Act\s+[IVX\d]+|Chapter\s+\d+|#{2,3}\s+.+|\d+[.)]\s+[A-Z].+)",
        flags=re.IGNORECASE,
    )

    for line in lines:
        stripped = line.strip()
        if heading_pat.match(stripped):
            if current_title:
                beats.append((current_title, "\n".join(current_lines).strip() or current_title))
                current_lines = []
            current_title = stripped.lstrip("#").strip()
        elif stripped:
            current_lines.append(stripped)

    if current_title or current_lines:
        beats.append((current_title or "Story", "\n".join(current_lines).strip() or current_title or "Story"))

    if not beats:
        chunks = [p.strip() for p in script.split("\n\n") if len(p.strip()) > 30]
        beats = [(f"Beat {i+1}", chunk) for i, chunk in enumerate(chunks)] if chunks else [("Story", script)]

    return beats


def _auto_beats_fallback(
    scenes: list[VideoScene],
    style: VideoStyle | None = None,
    target_duration: float | None = None,
    vibe: str | None = None,
) -> dict:
    """Deterministic story-arc beat builder when LLM auto-beat generation is unavailable."""
    if not scenes:
        return {"story_title": "Auto Edit", "narrative_arc": "Empty", "beats": []}

    pacing = _resolve_style_pacing_targets(scenes, style=style, target_duration=target_duration)
    asl = float(pacing["eff_asl"])
    eff_target = float(pacing["eff_target"])

    # Order scenes into a clean arc: wide/establishing first, dialogue/energetic middle, calm/closing last
    wide_kw = ("wide", "aerial", "establishing", "horizon", "sunrise", "dawn", "landscape", "crowd")
    close_kw = ("close", "portrait", "face", "hand", "prayer", "calm", "peaceful", "sunset", "credits", "title")

    opening: list[VideoScene] = []
    middle: list[VideoScene] = []
    closing: list[VideoScene] = []

    for s in scenes:
        desc_l = (s.visual_description or "").lower()
        if any(k in desc_l for k in wide_kw) and len(opening) < max(1, len(scenes) // 4):
            opening.append(s)
        elif any(k in desc_l for k in close_kw) and s != scenes[0]:
            closing.append(s)
        else:
            middle.append(s)

    ordered = opening + middle + closing
    if eff_target > 0:
        max_beats = max(2, int(round(eff_target / max(2.5, min(asl, 20.0)))))
        ordered = ordered[:max(max_beats, int(pacing["eff_beats"]))]
    else:
        ordered = ordered[:12]

    beats = []
    for idx, s in enumerate(ordered, start=1):
        role = "Opening Hook" if idx == 1 else ("Closing Resolution" if idx == len(ordered) else "Story Progression")
        raw_span = max(2.0, float(s.end_time - s.start_time))
        clip_dur = raw_span if asl >= raw_span else max(2.0, min(asl, raw_span))
        if eff_target > 0 and len(ordered) > 0:
            per_beat = eff_target / len(ordered)
            clip_dur = max(2.0, min(per_beat, max(raw_span, per_beat)))
        beats.append({
            "beat_title": f"Beat {idx}: {role}",
            "visual_intent": (s.visual_description or "Visual action").strip(),
            "dialogue_cue": (s.dialogue or "").strip(),
            "mood": s.mood or "neutral",
            "target_duration": round(clip_dur, 1),
        })

    narrative_arc_str = (
        style.narrative_arc.value
        if (style and style.narrative_arc and not vibe)
        else "Opening Hook -> Visual Development -> Resolution"
    )
    return {
        "story_title": f"Auto-Assembled Story ({vibe})" if vibe else (
            f"Reference-Matched Narrative ({style.emotional_tone.value[:45]})"
            if (style and style.emotional_tone)
            else "Auto-Assembled Visual Story"
        ),
        "narrative_arc": narrative_arc_str,
        "beats": beats,
    }


def format_auto_beats_as_script(auto_data: dict) -> str:
    """Convert synthesized auto-beats JSON into a clean structured script string."""
    title = auto_data.get("story_title") or "Auto-Generated Storyboard"
    arc = auto_data.get("narrative_arc") or ""
    beats = auto_data.get("beats") or []

    lines = [f"# {title}"]
    if arc:
        lines.append(f"Narrative Arc: {arc}")
    lines.append("")

    cursor = 0.0
    for idx, b in enumerate(beats, start=1):
        b_title = str(b.get("beat_title") or f"Beat {idx}").strip()
        if not re.match(r"^(?:Scene|Beat|Chapter|Act)\s+\d+", b_title, flags=re.IGNORECASE):
            b_title = f"Beat {idx}: {b_title}"
        dur = max(1.5, float(b.get("target_duration") or 4.5))
        end_t = cursor + dur
        tc_start = f"{int(cursor // 60)}:{int(cursor % 60):02d}"
        tc_end = f"{int(end_t // 60)}:{int(end_t % 60):02d}"
        cursor = end_t

        lines.append(b_title)
        lines.append(f"Timecode: {tc_start} - {tc_end}")
        if b.get("visual_intent"):
            lines.append(f"Visual: {b['visual_intent']}")
        if b.get("dialogue_cue"):
            lines.append(f"Dialogue: \"{b['dialogue_cue']}\"")
        if b.get("mood"):
            lines.append(f"Mood: {b['mood']}")
        lines.append("")

    return "\n".join(lines).strip()


def generate_auto_beats(
    scenes: list[VideoScene],
    model: str | None = None,
    style: VideoStyle | None = None,
    target_duration: float | None = None,
    vibe: str | None = None,
) -> tuple[str, dict]:
    """Synthesize a narrative beat sheet & structured script directly from raw scenes (no user script needed)."""
    cfg = Config()
    model = model or cfg.llm_model
    condensed = _summarize_scenes(scenes)[:MAX_SCENES_FOR_PROMPT]

    console.print("✨ [bold cyan]Auto-Beat Mode: Synthesizing narrative beats from raw footage...[/bold cyan]")

    scene_lines = []
    for s in condensed:
        desc = (s.visual_description or "").strip()
        if len(desc) > 160:
            desc = desc[:160].rsplit(" ", 1)[0] + "..."
        line = f"  Scene {s.scene_id} [{os.path.basename(s.source_file)}] ({s.end_time - s.start_time:.1f}s, mood={s.mood or 'neutral'}): {desc}"
        if s.dialogue:
            line += f" | dialogue: \"{s.dialogue[:80]}\""
        scene_lines.append(line)

    pacing = _resolve_style_pacing_targets(scenes, style=style, target_duration=target_duration)
    eff_target = float(pacing["eff_target"])
    eff_asl = float(pacing["eff_asl"])
    eff_beats = int(pacing["eff_beats"])
    total_avail = float(pacing["total_available"])

    style_block = f"\n{style.to_prompt_text()}\n" if style else ""
    if eff_target > 0:
        dur_note = (
            f"Target total runtime: ~{eff_target:.0f} seconds (available raw footage: ~{total_avail:.0f}s) "
            f"across ~{eff_beats} cohesive story beats (~{eff_target / max(1, eff_beats):.1f}s per beat, reference ASL ~{eff_asl:.1f}s)."
        )
    else:
        dur_note = "Target total runtime: natural length suited to the best available footage (typically 30s to 90s)."
    vibe_note = f"Desired tone / creative direction: {vibe}." if vibe else (
        "DEFAULT NARRATIVE RULE (user did not specify an override): Mirror the reference video's narrative arc, opening hook strategy, emotional trajectory, and visual framing progression act-by-act using your raw footage!"
        if style
        else "Choose the strongest, most cohesive narrative tone supported by the footage."
    )

    narrative_mirror_block = ""
    if style and not (vibe and vibe.strip()):
        arc_val = style.narrative_arc.value if style.narrative_arc else ""
        arc_notes = style.narrative_arc.notes if style.narrative_arc else ""
        hook_val = style.hook_strategy.value if style.hook_strategy else ""
        tone_val = style.emotional_tone.value if style.emotional_tone else ""
        frame_val = style.visual_storytelling.value if style.visual_storytelling else ""
        ref_scene_lines = ""
        if getattr(style, "reference_scenes", None):
            rs_items = []
            for idx, rsc in enumerate(style.reference_scenes[:10], start=1):
                st = float(rsc.get("start_time", 0.0))
                en = float(rsc.get("end_time", 0.0))
                vis = str(rsc.get("visual_description") or "").strip()[:140]
                rs_items.append(f"  Ref Shot {idx} [{st:.1f}s-{en:.1f}s]: {vis}")
            if rs_items:
                ref_scene_lines = "\nReference Video Scene Sequence to Mirror in Order:\n" + "\n".join(rs_items)
        narrative_mirror_block = f"""
MANDATORY NARRATIVE MIRRORING (Follow reference video story flow until user specifies otherwise):
- Reference Narrative Arc: {arc_val} ({arc_notes})
- Opening Hook Strategy to Mirror: {hook_val}
- Emotional Trajectory to Mirror: {tone_val}
- Framing Progression to Mirror: {frame_val}{ref_scene_lines}
- Map the raw footage scenes so Beat 1 opens in the EXACT setting/spirit as Ref Shot 1, middle beats follow Ref Shot 2's progression/setting, and the closing beat mirrors the final Ref Shot's resolution. Do NOT jump out of order or place outdoor ending shots before indoor opening shots.
"""

    prompt = f"""You are an experienced film editor and story producer.
The user provided raw video clips WITHOUT a written script. Your job is to inspect all available visual scenes and spoken dialogue, organize them into a compelling, ordered beat sheet.

AVAILABLE RAW SCENES:
{chr(10).join(scene_lines)}
{style_block}{narrative_mirror_block}
CREATIVE BRIEF:
- {dur_note}
- {vibe_note}
- Structure the story with a clear Opening Hook, middle development, and Closing Resolution{(" faithful to the reference narrative arc" if (style and not (vibe and vibe.strip())) else "")}.
- Keep the number of beats concise (~{eff_beats} major beats) and avoid fracturing the edit into unnecessary short cuts.
- Every beat must map cleanly to real visual content present in the raw scenes above (ignore single-word/garbled Whisper background-noise artifacts when clips are visual B-roll).

Return ONLY a valid JSON object matching this exact schema:
{{
  "story_title": "<short compelling title for this edit>",
  "narrative_arc": "<e.g. Visual Hook -> Context -> Climax -> Quiet Resolution>",
  "beats": [
    {{
      "beat_title": "Beat 1: <concise beat name>",
      "visual_intent": "<what happens visually and which scene elements to feature>",
      "dialogue_cue": "<relevant spoken phrase ONLY if clearly spoken in the raw scenes, else empty string>",
      "mood": "<mood keyword>",
      "target_duration": <float seconds summing near ~{int(eff_target or 45)}s total, e.g. {round(max(4.0, (eff_target / max(1, eff_beats)) if eff_target > 0 else eff_asl), 1)}>
    }}
  ]
}}"""

    auto_data: dict | None = None
    try:
        resp = requests.post(
            f"{cfg.ollama_url}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "format": "json",
                "think": False,
                "stream": False,
                "options": {
                    "num_ctx": 8192,
                    "num_predict": 3072,
                    "temperature": 0.3,
                },
            },
            timeout=150,
        )
        if resp.status_code == 200:
            raw = resp.json().get("response", "").strip()
            raw = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.IGNORECASE).strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                m = re.search(r"\{[\s\S]*\}", raw)
                parsed = json.loads(m.group(0)) if m else None
            if isinstance(parsed, dict) and isinstance(parsed.get("beats"), list) and parsed["beats"]:
                auto_data = parsed
    except Exception as e:
        console.print(f"   [yellow]⚠ Auto-beat LLM synthesis warning ({e}), using deterministic arc builder[/yellow]")

    if not auto_data:
        auto_data = _auto_beats_fallback(condensed or scenes, style=style, target_duration=target_duration, vibe=vibe)

    generated_script = format_auto_beats_as_script(auto_data)
    console.print(f"   🎬 Synthesized {len(auto_data.get('beats', []))} narrative beats: [bold]{auto_data.get('story_title', 'Auto Story')}[/bold]")
    return generated_script, auto_data


def _build_prompt(
    scenes: list[VideoScene],
    script: str,
    feedback: str | None = None,
    iteration: int = 1,
    rag_suggestions: str | None = None,
    blank_beats: set[str] | None = None,
    skip_beats: set[str] | None = None,
    style: VideoStyle | None = None,
    target_duration: float | None = None,
) -> str:
    scene_lines = []
    for s in scenes:
        desc = (s.visual_description or "").strip()
        if len(desc) > 180:
            desc = desc[:180].rsplit(" ", 1)[0] + "..."
        line = f"  Scene {s.scene_id} [{s.source_file}]: {s.start_time:.1f}s - {s.end_time:.1f}s | visual: {desc}"
        if s.dialogue:
            dial = s.dialogue.strip()
            if len(dial) > 90:
                dial = dial[:90].rsplit(" ", 1)[0] + "..."
            line += f" | audio: \"{dial}\""
        scene_lines.append(line)
    scenes_text = "\n".join(scene_lines)

    rag_section = ""
    if rag_suggestions:
        rag_section = f"""
VIDEO RAG SEMANTIC FOOTAGE MATCHES (Retrieved via dense embeddings):
The AI vector store analyzed the script and found these top footage scenes for each story beat:
{rag_suggestions}
Use these high-confidence footage recommendations when mapping scenes to script sections!
"""

    blank_section = ""
    if blank_beats:
        blank_section = f"""
INTENTIONAL BLANK PLACEHOLDERS (No raw footage available):
The user requested that the following script sections be kept as BLANK SCREEN PLACEHOLDERS in the edit:
{', '.join(f"'{b}'" for b in blank_beats)}
For each of these sections, output an instruction with:
  "source_file": "__BLANK__", "source_start": 0.0, "source_end": 4.0, "reason": "Intentional blank placeholder for missing footage"
"""

    skip_section = ""
    if skip_beats:
        skip_section = f"""
OMITTED SECTIONS (User requested to skip):
{', '.join(f"'{b}'" for b in skip_beats)}
Do NOT generate any edit instructions for these skipped sections.
"""

    style_section = ""
    if style:
        style_section = f"\n{style.to_prompt_text()}\n"

    feedback_section = ""
    if feedback and iteration > 1:
        feedback_section = f"""
CRITICAL COMPLIANCE FIXES REQUIRED FROM PREVIOUS REVIEW (iteration {iteration - 1}):
{feedback}

YOU MUST EXPLICITLY RESOLVE EVERY ISSUE LISTED ABOVE:
- Re-order the instructions so that the narrative strictly follows the script beats in chronological order from start to finish.
- If any beat/section was flagged as missing or having wrong coverage, select the most accurate available footage for it.
- Adjust shot durations and cut points to resolve any pacing or continuity issues.
"""

    pacing = _resolve_style_pacing_targets(scenes, style=style, target_duration=target_duration)
    eff_target = float(pacing["eff_target"])
    eff_asl = float(pacing["eff_asl"])
    total_avail = float(pacing["total_available"])

    tc_info = _extract_script_timecodes(script)
    timecode_section = ""
    if style and style.editing_metrics and "average_shot_length_sec" in style.editing_metrics:
        len_hint = f" and total output duration of ~{eff_target:.0f}s (available raw footage: ~{total_avail:.0f}s)" if eff_target > 0 else ""
        pacing_rule = (
            f"3. PACING, LENGTH & CUT RESTRAINT:\n"
            f"   - Target ~{eff_asl:.1f}s average shot length{len_hint} matching the reference style.\n"
            f"   - DO NOT over-cut or trim clips short unnecessarily — keep each chosen clip at its FULL natural duration (0.0s -> end_time) unless trimming dead air.\n"
            f"   - When individual raw clips are shorter than a long beat, group 2-4 complementary full uncut clips sequentially under that beat so total runtime hits ~{eff_target or 45:.0f}s."
        )
    else:
        pacing_rule = "3. PACING & CUT RESTRAINT: Prefer full natural clip durations without needless micro-cuts, typically 3.5 to 12.0 seconds per shot."

    if tc_info["has_timecodes"]:
        total_sec = max(float(tc_info["total_target_seconds"]), eff_target) if eff_target > 0 else float(tc_info["total_target_seconds"])
        targets_str = "\n".join(
            f"   - {st['title']}: target duration {st['duration']:.0f}s ({st['start']:.0f}s - {st['end']:.0f}s)"
            for st in tc_info["scene_targets"]
        )
        timecode_section = f"""
TIMECODE SPECIFICATIONS (Detected from Script / Reference Length):
Target Total Video Duration: {total_sec:.0f} seconds ({total_sec / 60:.1f} minutes)
Your edit plan MUST reach this total runtime cleanly!
For longer beats, play clips in FULL (do not trim a 6s or 18s clip down to 2-3s!) or chain multiple complementary uncut clips rather than stopping short.

Scene Targets:
{targets_str}
"""
        pacing_rule = f"""3. PACING, TARGET LENGTH & CUT RESTRAINT:
   - Aim for the target total duration of ~{total_sec:.0f}s ({total_sec/60:.1f} minutes) while targeting ~{eff_asl:.1f}s average shot length when clips permit.
   - DO NOT trim or chop clips unnecessarily — use full uncut clips (`0.0s -> end_time`) whenever they fit naturally."""

    beats = _extract_script_beats(script)
    active_beats = [
        (bt, btxt) for bt, btxt in beats
        if not (skip_beats and any(s.lower() in bt.lower() for s in skip_beats))
    ]
    beat_checklist = "\n".join(
        f"   {idx}. {bt} — {btxt.splitlines()[0][:110]}"
        for idx, (bt, btxt) in enumerate(active_beats, start=1)
    ) or "   1. Full Story"

    return f"""You are an expert film and documentary video editor.
Your task is to assemble raw footage into an Edit Decision List (EDL) that STRICTLY follows the chronological sequence and narrative intent of the script below.

AVAILABLE SCENES (source footage):
{scenes_text}
{rag_section}
{blank_section}
{skip_section}
{timecode_section}
{style_section}
USER SCRIPT / STORYBOARD:
{script}
{feedback_section}

DYNAMIC SEQUENCE & EDITORIAL RULES:
1. Cover every active beat below in exact chronological order from start to finish:
{beat_checklist}
   - Match each beat to the most visually and aurally relevant scene(s) from AVAILABLE SCENES (and prioritize VIDEO RAG matches when provided).
   - Strictly use ONLY real source_file paths and valid time ranges within each clip's actual duration shown in AVAILABLE SCENES (NEVER set `source_end` beyond a clip's actual `end_time` — instead chain multiple distinct clips sequentially to match longer target durations).
   - Do NOT invent filenames, and avoid repeating the exact same shot back-to-back unless extending a single beat.
2. CRITICAL ORDER & NO DUPLICATE CLIPS: The `order` of instructions MUST advance strictly forward following the script beats and Reference Scene Sequence (if present). Do NOT repeat the same source clip or overlapping time range back-and-forth (never bounce Clip A -> Clip B -> Clip A -> Clip B). Use each distinct raw clip cleanly ONCE in chronological flow.
{pacing_rule}
4. Return ONLY a valid JSON object with this exact structure (no markdown fences or extra text):
{{
  "instructions": [
    {{
      "order": 1,
      "source_file": "<exact source_file from AVAILABLE SCENES>",
      "source_start": 0.0,
      "source_end": 5.0,
      "script_section": "<exact beat/scene title>",
      "reason": "<brief editorial rationale for choosing this shot and cut range>"
    }}
  ],
  "warnings": [],
  "summary": "<concise summary of the assembled edit plan>"
}}"""


def _parse_response(raw: str, available_scenes: list[VideoScene] | None = None) -> EditPlan:
    """Extract and parse JSON from LLM response with resilient formatting and filename matching."""
    text = raw.strip()
    # Strip <think> tags if emitted by Ollama reasoning models
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()

    # Extract markdown code fence if present
    code_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if code_match:
        text = code_match.group(1).strip()

    data = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Fallback 1: search for outermost curly braces
        brace_start = text.find("{")
        brace_end = text.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            try:
                data = json.loads(text[brace_start : brace_end + 1])
            except json.JSONDecodeError:
                pass

        # Fallback 2: recover individual completed instructions if response truncated mid-stream
        if not data or not isinstance(data, dict):
            instruction_matches = re.findall(
                r'\{\s*"order"\s*:\s*\d+[\s\S]*?"reason"\s*:\s*"[^"]*"\s*\}',
                text
            )
            if instruction_matches:
                recovered = []
                for m in instruction_matches:
                    try:
                        recovered.append(json.loads(m))
                    except Exception:
                        pass
                if recovered:
                    data = {
                        "instructions": recovered,
                        "warnings": ["Response was partially truncated; recovered completed instructions"],
                        "summary": "Recovered instructions from partial response",
                    }

    if not data or not isinstance(data, dict):
        raise ValueError(f"Could not extract valid JSON from response: {raw[:300]}")

    def _clean_str(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", os.path.basename(s).lower())

    # Build filename alias map for robust resolution
    filename_map: dict[str, str] = {}
    clean_map: dict[str, str] = {}
    if available_scenes:
        for s in available_scenes:
            if s.source_file:
                orig = s.source_file
                filename_map[orig] = orig
                filename_map[os.path.basename(orig)] = orig
                clean_map[_clean_str(orig)] = orig
                clean_map[_clean_str(os.path.splitext(orig)[0])] = orig

    instructions_raw = (
        data.get("instructions")
        or data.get("edits")
        or data.get("scenes")
        or data.get("video_plan")
        or data.get("shots")
        or []
    )
    if isinstance(instructions_raw, dict):
        instructions_raw = list(instructions_raw.values())

    instructions = []
    for instr in instructions_raw:
        if not isinstance(instr, dict):
            continue
        src = str(instr.get("source_file", "")).strip()
        if src.upper() in ("__BLANK__", "BLANK", "PLACEHOLDER") or instr.get("is_placeholder"):
            instr["source_file"] = "__BLANK__"
            instr["is_placeholder"] = True
        elif filename_map:
            matched = (
                filename_map.get(src)
                or filename_map.get(os.path.basename(src))
                or clean_map.get(_clean_str(src))
                or clean_map.get(_clean_str(os.path.splitext(src)[0]))
            )
            if not matched:
                s_clean = _clean_str(src)
                for k, v in clean_map.items():
                    if s_clean and (s_clean in k or k in s_clean):
                        matched = v
                        break
            if matched:
                instr["source_file"] = matched

        if "order" not in instr:
            instr["order"] = len(instructions) + 1
        if "source_start" not in instr:
            instr["source_start"] = instr.get("start", instr.get("start_time", 0.0))
        if "source_end" not in instr:
            instr["source_end"] = instr.get("end", instr.get("end_time", 4.0 if instr.get("is_placeholder") else 5.0))
        if "script_section" not in instr:
            instr["script_section"] = instr.get("section", "")
        if "reason" not in instr:
            instr["reason"] = instr.get("description", instr.get("why", ""))

        instructions.append(EditInstruction(**instr))

    return EditPlan(
        instructions=instructions,
        warnings=data.get("warnings", []),
        summary=data.get("summary", ""),
    )


def _enforce_duration_and_avoid_overcut(
    plan: EditPlan,
    scenes: list[VideoScene],
    style: VideoStyle | None = None,
    target_duration: float | None = None,
) -> EditPlan:
    """Merge consecutive redundant splits and match target/reference video length without needless trimming."""
    if not plan.instructions or not scenes:
        return plan

    pacing = _resolve_style_pacing_targets(scenes, style=style, target_duration=target_duration)
    eff_target = float(pacing["eff_target"])

    def _clip_key(p: str) -> str:
        return os.path.normcase(os.path.normpath(p)) if p else ""

    clip_max_end = _get_clip_max_durations(scenes)
    unique_clips: list[VideoScene] = []
    seen_keys: set[str] = set()
    for s in scenes:
        k = _clip_key(s.source_file)
        if not k:
            continue
        if k not in seen_keys:
            seen_keys.add(k)
            unique_clips.append(s)

    # 0. Clamp each instruction to its source clip's true physical duration so out-of-bounds LLM timestamps never inflate runtime
    clamped: list[EditInstruction] = []
    for instr in plan.instructions:
        item = instr.model_copy()
        if not item.is_placeholder:
            k = _clip_key(item.source_file)
            max_end = clip_max_end.get(k, 0.0)
            if max_end > 0:
                item.source_start = max(0.0, min(float(item.source_start), max(0.0, max_end - 0.5)))
                item.source_end = max(item.source_start + 0.5, min(float(item.source_end), max_end))
        clamped.append(item)

    # 1. Merge consecutive cuts AND eliminate non-consecutive overlapping duplicate repeats of the same clip
    merged: list[EditInstruction] = []
    used_intervals: dict[str, list[tuple[float, float]]] = {}
    for instr in clamped:
        if (
            merged
            and not instr.is_placeholder
            and not merged[-1].is_placeholder
            and _clip_key(merged[-1].source_file) == _clip_key(instr.source_file)
            and float(instr.source_start) <= float(merged[-1].source_end) + 0.75
            and float(instr.source_end) >= float(merged[-1].source_start)
        ):
            merged[-1].source_start = min(float(merged[-1].source_start), float(instr.source_start))
            merged[-1].source_end = max(float(merged[-1].source_end), float(instr.source_end))
            k = _clip_key(merged[-1].source_file)
            used_intervals.setdefault(k, [])
            if used_intervals[k]:
                used_intervals[k][-1] = (float(merged[-1].source_start), float(merged[-1].source_end))
            continue

        if not instr.is_placeholder:
            k = _clip_key(instr.source_file)
            s_a, s_b = float(instr.source_start), float(instr.source_end)
            dur_i = max(0.5, s_b - s_a)
            is_dup = False
            for prev_a, prev_b in used_intervals.get(k, []):
                ov = max(0.0, min(s_b, prev_b) - max(s_a, prev_a))
                if ov >= 0.4 * dur_i:
                    is_dup = True
                    break
            if is_dup:
                continue
            used_intervals.setdefault(k, []).append((s_a, s_b))

        merged.append(instr.model_copy())

    # 2. If target/reference duration is known and plan is noticeably shorter, avoid trimming & append unused footage
    if eff_target > 0:
        cur_dur = sum(max(0.5, float(i.source_end) - float(i.source_start)) for i in merged)

        if cur_dur < 0.85 * eff_target:
            for i in merged:
                if cur_dur >= 0.94 * eff_target:
                    break
                if i.is_placeholder:
                    continue
                k = _clip_key(i.source_file)
                max_end = clip_max_end.get(k, 0.0)
                if max_end <= 0:
                    continue
                orig_dur = float(i.source_end) - float(i.source_start)
                # Expand start to 0.0 if cut near start, and expand end toward clip's natural full length
                if float(i.source_start) > 0.0 and float(i.source_start) <= 2.5 and cur_dur < 0.94 * eff_target:
                    gain = min(float(i.source_start), max(0.0, eff_target - cur_dur))
                    i.source_start = round(float(i.source_start) - gain, 2)
                    cur_dur += gain
                if float(i.source_end) < max_end and cur_dur < 0.94 * eff_target:
                    room = max(0.0, eff_target - cur_dur)
                    gain = min(max_end - float(i.source_end), room)
                    if gain >= 0.5:
                        i.source_end = round(float(i.source_end) + gain, 2)
                        cur_dur += gain
                if float(i.source_end) - float(i.source_start) > orig_dur + 0.4:
                    i.reason = f"{i.reason} (extended naturally to preserve flow)".strip()

        if cur_dur < 0.82 * eff_target:
            used_keys = {_clip_key(i.source_file) for i in merged if not i.is_placeholder}
            for s in unique_clips:
                if cur_dur >= 0.94 * eff_target:
                    break
                k = _clip_key(s.source_file)
                if k in used_keys:
                    continue
                max_end = clip_max_end.get(k, float(s.end_time or 0.0))
                if max_end < 1.0:
                    continue
                take_end = min(max_end, max(1.5, eff_target - cur_dur + 1.0)) if (max_end > (eff_target - cur_dur) + 2.0) else max_end
                section_label = merged[-1].script_section if merged else "Story Continuation"
                merged.append(
                    EditInstruction(
                        order=len(merged) + 1,
                        source_file=s.source_file,
                        source_start=0.0,
                        source_end=round(take_end, 2),
                        script_section=section_label,
                        reason=f"Full clip continuation matching target runtime (~{eff_target:.0f}s): {(s.visual_description or '')[:60]}",
                    )
                )
                used_keys.add(k)
                cur_dur += take_end

    for idx, instr in enumerate(merged, start=1):
        instr.order = idx
    plan.instructions = merged
    return plan


def plan_edit(
    scenes: list[VideoScene],
    script: str | None = None,
    feedback: str | None = None,
    iteration: int = 1,
    model: str | None = None,
    vector_store: FootageVectorStore | None = None,
    blank_beats: set[str] | None = None,
    skip_beats: set[str] | None = None,
    style: VideoStyle | None = None,
    target_duration: float | None = None,
    vibe: str | None = None,
) -> EditPlan:
    """Generate an edit plan from scenes + optional script (or auto-synthesized beats) using Ollama LLM and Video RAG."""
    cfg = Config()
    model = model or cfg.llm_model

    if not script or not script.strip():
        script, _ = generate_auto_beats(
            scenes,
            model=model,
            style=style,
            target_duration=target_duration,
            vibe=vibe,
        )

    rag_suggestions_text: str | None = None
    prompt_scenes: list[VideoScene] = []

    if vector_store:
        try:
            beats = _extract_script_beats(script)
            suggestions_lines = []
            rag_scenes: list[VideoScene] = []
            seen_ids = set()

            used_rag_files: set[str] = set()
            for beat_title, beat_text in beats:
                if skip_beats and any(s.lower() in beat_title.lower() for s in skip_beats):
                    continue
                if blank_beats and any(b.lower() in beat_title.lower() for b in blank_beats):
                    suggestions_lines.append(f"  • {beat_title} → [INTENTIONAL BLANK PLACEHOLDER]")
                    continue

                query = f"{beat_title}: {beat_text[:300]}"
                matched = vector_store.retrieve_scenes(query, top_k=cfg.rag_top_k, exclude_scene_ids=seen_ids)
                if not matched:
                    matched = vector_store.retrieve_scenes(query, top_k=cfg.rag_top_k)
                # Prefer clips not yet assigned to earlier beats so beats do not repeat the same video
                fresh = [s for s in matched if s.source_file not in used_rag_files] or matched
                labels = []
                for s in fresh:
                    if s.scene_id not in seen_ids:
                        rag_scenes.append(s)
                        seen_ids.add(s.scene_id)
                    if s.source_file:
                        used_rag_files.add(s.source_file)
                    labels.append(f"Scene {s.scene_id} [{os.path.basename(s.source_file)} {s.start_time:.1f}s-{s.end_time:.1f}s]")
                if labels:
                    suggestions_lines.append(f"  • {beat_title} → Top matches: {', '.join(labels[:3])}")

            if suggestions_lines:
                rag_suggestions_text = "\n".join(suggestions_lines)
                console.print(f"   🧠 [cyan]Video RAG matched footage for {len(suggestions_lines)} script beats[/cyan]")

            # For large footage collections, prioritize RAG-retrieved scenes
            if len(scenes) > MAX_SCENES_FOR_PROMPT and rag_scenes:
                prompt_scenes = _summarize_scenes(sorted(rag_scenes, key=lambda s: s.scene_id))
        except Exception as e:
            console.print(f"   [yellow]⚠ RAG beat retrieval warning: {e}[/yellow]")

    if not prompt_scenes:
        prompt_scenes = _summarize_scenes(scenes)

    prompt = _build_prompt(
        prompt_scenes,
        script,
        feedback=feedback,
        iteration=iteration,
        rag_suggestions=rag_suggestions_text,
        blank_beats=blank_beats,
        skip_beats=skip_beats,
        style=style,
        target_duration=target_duration,
    )
    console.print(f"🤖 Planning edit... (iteration {iteration}/{cfg.max_iterations})")

    try:
        resp = requests.post(
            f"{cfg.ollama_url}/api/generate",
            json={
                "model": model,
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
            raise RuntimeError(f"Ollama request failed: {resp.text[:300]}")

        raw = resp.json().get("response", "")
        plan = _parse_response(raw, available_scenes=scenes)

        if not plan.instructions:
            console.print("   [yellow]⚠ LLM returned no instructions, using keyword fallback[/yellow]")
            plan = _keyword_fallback(
                scenes,
                script,
                vector_store=vector_store,
                blank_beats=blank_beats,
                skip_beats=skip_beats,
                style=style,
                target_duration=target_duration,
            )
    except Exception as e:
        console.print(f"   [yellow]⚠ LLM planning failed ({e}), using keyword fallback[/yellow]")
        plan = _keyword_fallback(
            scenes,
            script,
            vector_store=vector_store,
            blank_beats=blank_beats,
            skip_beats=skip_beats,
            style=style,
            target_duration=target_duration,
        )

    plan = _enforce_duration_and_avoid_overcut(plan, scenes, style=style, target_duration=target_duration)

    total_duration = sum(
        instr.source_end - instr.source_start for instr in plan.instructions
    )
    console.print(f"   → {len(plan.instructions)} segments, ~{total_duration:.0f}s estimated")

    if plan.warnings:
        for w in plan.warnings:
            console.print(f"   [yellow]⚠ {w}[/yellow]")

    return plan