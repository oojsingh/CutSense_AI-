"""AI planner: scenes + script → edit plan (EDL) via Ollama LLM."""

from __future__ import annotations

import json
import os
import re

import requests
from rich.console import Console

from config import Config
from models import EditInstruction, EditPlan, ReviewResult, VideoScene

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


def _keyword_fallback(scenes: list[VideoScene], script: str) -> EditPlan:
    """Chronological fallback: select scenes aligned with the script's narrative sequence."""
    narrative_beats = [
        ("Scene 1: The Sacred Walk", ["shot 1", "shot_1", "procession", "pilgrims"]),
        ("Scene 1: The Sacred Walk", ["shot 2", "shot_2", "elderly", "ananda"]),
        ("Scene 2: Congestion & Gaps", ["shot 3", "shot_3", "crowd", "market"]),
        ("Scene 3: Meet Prakash", ["shot 6", "shot_6", "vest", "badge", "prakash"]),
        ("Scene 4: Dynamic Mobility", ["shot 5", "shot_5", "map", "gps"]),
        ("Scene 4: Dynamic Mobility", ["shot 8", "shot_8", "command", "police", "monitors"]),
        ("Scene 5: Safety Hub & Corridors", ["shot 7", "shot_7", "highway", "corridor"]),
        ("Scene 5: Safety Hub & Corridors", ["shot 9", "shot_9", "sos", "safety", "report"]),
        ("Scene 10: Title & Credits", ["end_screen", "project_end", "title", "credits"]),
    ]

    chosen_scenes: list[tuple[str, VideoScene]] = []
    used_scene_ids = set()

    for section_name, kws in narrative_beats:
        best_scene = None
        for s in scenes:
            if s.scene_id in used_scene_ids:
                continue
            src_lower = (s.source_file or "").lower()
            desc_lower = (s.visual_description or "").lower()
            if any(kw in src_lower for kw in kws) or any(kw in desc_lower for kw in kws):
                best_scene = s
                break
        if best_scene:
            chosen_scenes.append((section_name, best_scene))
            used_scene_ids.add(best_scene.scene_id)

    if not chosen_scenes:
        chosen_scenes = [("Scene", s) for s in scenes[:8]]

    instructions = []
    for i, (section, scene) in enumerate(chosen_scenes, start=1):
        instructions.append(
            EditInstruction(
                order=i,
                source_file=scene.source_file,
                source_start=scene.start_time,
                source_end=min(scene.start_time + 5.0, scene.end_time),
                script_section=section,
                reason=f"Chronological script alignment: {scene.visual_description[:70]}",
            )
        )

    return EditPlan(
        instructions=instructions,
        warnings=["Applied chronological sequence fallback alignment"],
        summary=f"Chronologically aligned {len(instructions)} narrative scenes",
    )


def _build_prompt(
    scenes: list[VideoScene],
    script: str,
    feedback: str | None = None,
    iteration: int = 1,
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

    return f"""You are a documentary film editor.
Your task is to cut the raw footage into an edit plan that STRICTLY follows the chronological sequence of the user's script from Scene 1 to the final Credits.

AVAILABLE SCENES (source footage):
{scenes_text}

USER SCRIPT:
{script}
{feedback_section}

STRICT SEQUENCE & PACING RULES:
1. Follow the script's chronological story step-by-step from beginning to end:
   - Order 1: Scene 1 (The Sacred Walk) -> Wide procession of pilgrims marching at dawn (shot 1.mp4)
   - Order 2: Scene 1 (The Sacred Walk) -> Close-up of elderly pilgrim chanting with devotion (shot 2.mp4)
   - Order 3: Scene 2 (Congestion & Gaps) -> Dense moving crowds / congestion (shot 3.mp4 or shot 4.mp4)
   - Order 4: Scene 3 (Meet Prakash) -> Prakash coordinator in bright yellow safety vest with badge (shot 6.mp4)
   - Order 5: Scene 4 (Dynamic Mobility) -> Digital map interface showing GPS crowd tracking (shot 5.mp4)
   - Order 6: Scene 4 (Dynamic Mobility) -> Police traffic command center with multiple monitors (shot 8.mp4)
   - Order 7: Scene 5 (Immediate Safety) -> Highway guided emergency corridor for ambulance (shot 7.mp4)
   - Order 8: Scene 5 (Immediate Safety) -> Smartphone Safety Hub app with red SOS button (shot 9.mp4)
   - Order 9: Scene 5 (Immediate Safety) -> Smartphone Missing Companion Report interface (shot 9.mp4)
   - Order 10: Scene 10 (Title & Credits) -> Official Varkari Mitra title card and team credits slide (Varkari_Mitra_project_end_screen.mp4)
2. CRITICAL ORDER: The order of instructions MUST strictly advance forward (1 through 10). NEVER jump backwards (for example, NEVER put traffic command shot 8 after safety hub shot 9).
3. PACING: Keep each shot concise, typically 3.5 to 5.0 seconds. Do not linger for 10 seconds on any shot.
4. Return ONLY a JSON object with this exact structure:
{{
  "instructions": [
    {{
      "order": 1,
      "source_file": "vari/shot 1.mp4",
      "source_start": 0.0,
      "source_end": 5.0,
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
        src = instr.get("source_file", "")
        if filename_map:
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
            instr["source_end"] = instr.get("end", instr.get("end_time", 5.0))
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
) -> EditPlan:
    """Generate an edit plan from scenes + script using Ollama LLM."""
    cfg = Config()
    model = model or cfg.llm_model

    # Reduce scene count for very large scene lists
    prompt_scenes = _summarize_scenes(scenes)

    prompt = _build_prompt(prompt_scenes, script, feedback, iteration)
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
            plan = _keyword_fallback(scenes, script)
    except Exception as e:
        console.print(f"   [yellow]⚠ LLM planning failed ({e}), using keyword fallback[/yellow]")
        plan = _keyword_fallback(scenes, script)

    total_duration = sum(
        instr.source_end - instr.source_start for instr in plan.instructions
    )
    console.print(f"   → {len(plan.instructions)} segments, ~{total_duration:.0f}s estimated")

    if plan.warnings:
        for w in plan.warnings:
            console.print(f"   [yellow]⚠ {w}[/yellow]")

    return plan