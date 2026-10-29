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
        if re.match(r"(?i)^Scene\s+\d+", first_line):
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


def _keyword_fallback(
    scenes: list[VideoScene],
    script: str,
    vector_store: FootageVectorStore | None = None,
    blank_beats: set[str] | None = None,
    skip_beats: set[str] | None = None,
    style: VideoStyle | None = None,
) -> EditPlan:
    """Dynamic script-driven fallback: maps arbitrary script beats to footage using semantic RAG and keyword extraction."""
    # 1. Dynamically extract narrative beats from whatever script is provided
    beats = _extract_script_beats(script)

    # 2. Extract timecode targets if present in the script
    tc_info = _extract_script_timecodes(script)
    has_timecodes = tc_info["has_timecodes"]
    scene_targets = {st["title"].lower(): st for st in tc_info.get("scene_targets", [])}

    # Reference style pacing target duration
    style_asl = 5.0
    if style and style.editing_metrics and "average_shot_length_sec" in style.editing_metrics:
        style_asl = max(1.5, min(10.0, float(style.editing_metrics["average_shot_length_sec"])))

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
    """Extract narrative beats or scenes from the screenplay/script."""
    lines = script.splitlines()
    beats: list[tuple[str, str]] = []
    current_title = ""
    current_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if re.match(r"^(?:Scene\s+\d+|Act\s+[IVX\d]+|Chapter\s+\d+)", stripped, flags=re.IGNORECASE):
            if current_title:
                beats.append((current_title, "\n".join(current_lines).strip() or current_title))
                current_lines = []
            current_title = stripped
        elif stripped:
            current_lines.append(stripped)

    if current_title or current_lines:
        beats.append((current_title or "Story", "\n".join(current_lines).strip() or current_title or "Story"))

    if not beats:
        chunks = [p.strip() for p in script.split("\n\n") if len(p.strip()) > 30]
        beats = [(f"Beat {i+1}", chunk) for i, chunk in enumerate(chunks)] if chunks else [("Story", script)]

    return beats


def _build_prompt(
    scenes: list[VideoScene],
    script: str,
    feedback: str | None = None,
    iteration: int = 1,
    rag_suggestions: str | None = None,
    blank_beats: set[str] | None = None,
    skip_beats: set[str] | None = None,
    style: VideoStyle | None = None,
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
- Re-order the instructions so that the narrative follows the script's chronological progression from Scene 1 through Scene 10.
- If any script scene was flagged as missing or having wrong coverage, select the correct available footage for it.
- Ensure transitions between scenes are smooth and logical.
"""

    tc_info = _extract_script_timecodes(script)
    timecode_section = ""
    pacing_rule = "3. PACING: Keep each shot concise and natural, typically 3.5 to 8.0 seconds."

    if tc_info["has_timecodes"]:
        total_sec = tc_info["total_target_seconds"]
        targets_str = "\n".join(
            f"   - {st['title']}: target duration {st['duration']:.0f}s ({st['start']:.0f}s - {st['end']:.0f}s)"
            for st in tc_info["scene_targets"]
        )
        timecode_section = f"""
TIMECODE SPECIFICATIONS (Detected from Script):
Target Total Video Duration: {total_sec:.0f} seconds ({total_sec / 60:.1f} minutes)
The script specifies explicit timecode intervals for each scene. Your edit plan MUST match these timecode durations!
For each scene, construct a sequence of complementary shots or utilize sufficient source clip duration to fulfill the scene's target timecode duration (for example, a 20-second scene should use two 10-second shots or three 6-7s shots).
Do NOT compress a 15-30 second scene into a single 4-5 second cut!

Scene Targets:
{targets_str}
"""
        pacing_rule = f"""3. PACING & TOTAL DURATION:
   - The total edit plan must reach the script's target duration of ~{total_sec:.0f}s ({total_sec/60:.1f} minutes).
   - Fulfill each scene's target duration using multi-shot sequences (e.g. 5.0 to 10.0 seconds per shot).
   - Only use real, provided footage from the available scenes."""

    return f"""You are a documentary film editor.
Your task is to cut the raw footage into an edit plan that STRICTLY follows the chronological sequence of the user's script from Scene 1 to the final Credits.

AVAILABLE SCENES (source footage):
{scenes_text}
{rag_section}
{blank_section}
{skip_section}
{timecode_section}
{style_section}
USER SCRIPT:
{script}
{feedback_section}

STRICT SEQUENCE & PACING RULES:
1. Follow the script's chronological story step-by-step from beginning to end:
   - Scene 1 (The Sacred Walk) -> Wide procession of pilgrims marching at dawn (1.mp4) + Close-up of pilgrim chanting with devotion (2.mp4)
   - Scene 2 (Congestion & Gaps) -> Dense moving crowds / congestion (3.mp4) + Ambulance pinned in traffic (4.mp4)
   - Scene 3 (Meet Prakash) -> Prakash coordinator in bright yellow safety vest with badge (6.mp4)
   - Scene 4 (Dynamic Mobility) -> Digital map interface showing GPS crowd tracking (5.mp4) + Police traffic command center (8.mp4)
   - Scene 5 (Immediate Safety) -> Highway emergency corridor (7.mp4) + Safety Hub SOS button (9.mp4) + Police tablet / ambulance (10.mp4)
   - Scene 6 (Digitized Seva) -> Seva Marketplace map (11.mp4) + Free meal distribution / shelter (12.mp4 / 13.mp4)
   - Scene 7 (A Clean Path) -> Point-Shoot-Send sanitation report (14.mp4) + Cleaning fleet arrives (15.mp4) + Clean path (16.mp4)
   - Scene 8 (The Unified Engine) -> Coordination network & technology integration (17.mp4)
   - Scene 9 (Climax & Resolution) -> Elderly pilgrim in peaceful prayer (18.mp4 [0.0s - 4.0s ONLY])
   - Scene 10 (Title & Credits) -> Official Varkari Mitra title card and team credits slide (19.mp4)
   IMPORTANT FOOTAGE RULES:
   - Strictly use ONLY the footage provided.
   - For Scene 10 (Credits), strictly use 19.mp4 (the official team credits card).
   - For 18.mp4, strictly use ONLY the pilgrim prayer portion (0.0s - 4.0s); never use 18.mp4's digital graphics (after 4.0s).
2. CRITICAL ORDER: The order of instructions MUST strictly advance forward chronologically.
{pacing_rule}
4. Return ONLY a JSON object with this exact structure:
{{
  "instructions": [
    {{
      "order": 1,
      "source_file": "vari/1.mp4",
      "source_start": 0.0,
      "source_end": 8.0,
      "script_section": "Scene 1: The Sacred Walk",
      "reason": "Wide shot of pilgrims marching with saffron flags at dawn"
    }}
  ],
  "warnings": [],
  "summary": "Chronological documentary edit following the Varkari Mitra pilgrimage story"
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


def plan_edit(
    scenes: list[VideoScene],
    script: str,
    feedback: str | None = None,
    iteration: int = 1,
    model: str | None = None,
    vector_store: FootageVectorStore | None = None,
    blank_beats: set[str] | None = None,
    skip_beats: set[str] | None = None,
    style: VideoStyle | None = None,
) -> EditPlan:
    """Generate an edit plan from scenes + script using Ollama LLM and Video RAG."""
    cfg = Config()
    model = model or cfg.llm_model

    rag_suggestions_text: str | None = None
    prompt_scenes: list[VideoScene] = []

    if vector_store:
        try:
            beats = _extract_script_beats(script)
            suggestions_lines = []
            rag_scenes: list[VideoScene] = []
            seen_ids = set()

            for beat_title, beat_text in beats:
                if skip_beats and any(s.lower() in beat_title.lower() for s in skip_beats):
                    continue
                if blank_beats and any(b.lower() in beat_title.lower() for b in blank_beats):
                    suggestions_lines.append(f"  • {beat_title} → [INTENTIONAL BLANK PLACEHOLDER]")
                    continue

                query = f"{beat_title}: {beat_text[:300]}"
                matched = vector_store.retrieve_scenes(query, top_k=cfg.rag_top_k)
                labels = []
                for s in matched:
                    if s.scene_id not in seen_ids:
                        rag_scenes.append(s)
                        seen_ids.add(s.scene_id)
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
            plan = _keyword_fallback(scenes, script, vector_store=vector_store, blank_beats=blank_beats, skip_beats=skip_beats, style=style)
    except Exception as e:
        console.print(f"   [yellow]⚠ LLM planning failed ({e}), using keyword fallback[/yellow]")
        plan = _keyword_fallback(scenes, script, vector_store=vector_store, blank_beats=blank_beats, skip_beats=skip_beats, style=style)

    total_duration = sum(
        instr.source_end - instr.source_start for instr in plan.instructions
    )
    console.print(f"   → {len(plan.instructions)} segments, ~{total_duration:.0f}s estimated")

    if plan.warnings:
        for w in plan.warnings:
            console.print(f"   [yellow]⚠ {w}[/yellow]")

    return plan