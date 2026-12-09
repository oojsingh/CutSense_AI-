"""Unit tests for Dynamic Planner, Dynamic Reviewer, and Scriptless Auto-Beat Synthesis."""

from __future__ import annotations

import sys

if sys.platform == "win32":
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from ai_planner import (
    _auto_beats_fallback,
    _build_prompt as build_planner_prompt,
    _enforce_duration_and_avoid_overcut,
    _extract_script_beats,
    _extract_script_timecodes,
    _keyword_fallback,
    _resolve_style_pacing_targets,
    format_auto_beats_as_script,
)
from models import EditInstruction, EditPlan, StyleDimension, VideoScene, VideoStyle
from reviewer import _build_prompt as build_reviewer_prompt


def test_dynamic_planner_prompt_has_no_hardcoded_script():
    scenes = [
        VideoScene(
            scene_id=1,
            source_file="kitchen/prep.mp4",
            start_time=0.0,
            end_time=6.0,
            visual_description="Chef chopping fresh basil on a wooden cutting board",
            mood="bright",
        ),
        VideoScene(
            scene_id=2,
            source_file="kitchen/simmer.mp4",
            start_time=0.0,
            end_time=8.0,
            visual_description="Close-up of tomato sauce simmering in a cast iron pan",
            mood="warm",
        ),
    ]
    cooking_script = """Scene 1: Fresh Prep
Close-up of chopping basil and garlic.

Scene 2: The Simmer
Rich tomato sauce bubbling slowly."""

    prompt = build_planner_prompt(scenes, cooking_script)
    assert "Chef chopping fresh basil" in prompt
    assert "Scene 1: Fresh Prep" in prompt
    assert "Scene 2: The Simmer" in prompt
    # Ensure old hardcoded Varkari Mitra instructions are gone
    assert "Prakash" not in prompt
    assert "Varkari" not in prompt
    assert "19.mp4" not in prompt
    print("✓ test_dynamic_planner_prompt_has_no_hardcoded_script passed")


def test_dynamic_reviewer_prompt_scripted_and_scriptless():
    cooking_script = """Beat 1: Fresh Prep
Chopping herbs on board.

Beat 2: Plating
Serving pasta in a ceramic bowl."""
    timeline = "  Shot 1 [00:00:00 - 00:00:04] (0.0s - 4.0s): Chef chopping herbs\n  Shot 2 [00:00:04 - 00:00:08] (4.0s - 8.0s): Pasta plated"

    prompt_scripted = build_reviewer_prompt(cooking_script, timeline, iteration=1)
    assert "Beat 1: Fresh Prep" in prompt_scripted
    assert "Beat 2: Plating" in prompt_scripted
    assert "Prakash" not in prompt_scripted
    assert "safety hub SOS" not in prompt_scripted.lower()

    # Pure scriptless mode
    style = VideoStyle(
        editing_rhythm=StyleDimension(name="editing_rhythm", label="Rhythm", value="Fast 2.5s cuts", score=0.8),
        editing_metrics={"average_shot_length_sec": 2.5},
        summary="Punchy visual montage",
    )
    prompt_freeform = build_reviewer_prompt(None, timeline, iteration=1, style=style)
    assert "scriptless / freeform assembly edit" in prompt_freeform
    assert "~2.5s average shot length" in prompt_freeform
    print("✓ test_dynamic_reviewer_prompt_scripted_and_scriptless passed")


def test_auto_beats_fallback_and_timecodes():
    scenes = [
        VideoScene(
            scene_id=1,
            source_file="trip/intro.mp4",
            start_time=0.0,
            end_time=6.0,
            visual_description="Wide aerial view of coastal cliffs at sunrise",
            mood="calm",
        ),
        VideoScene(
            scene_id=2,
            source_file="trip/hike.mp4",
            start_time=0.0,
            end_time=5.0,
            visual_description="Hikers walking along a rocky mountain trail",
            dialogue="The view from up here is incredible",
            mood="energetic",
        ),
        VideoScene(
            scene_id=3,
            source_file="trip/camp.mp4",
            start_time=0.0,
            end_time=5.0,
            visual_description="Close-up of campfire glowing peacefully at dusk",
            mood="calm",
        ),
    ]

    style = VideoStyle(
        editing_metrics={"average_shot_length_sec": 3.0},
        summary="Fast adventure montage",
    )

    auto_data = _auto_beats_fallback(scenes, style=style, target_duration=12.0, vibe="adventure highlight")
    assert len(auto_data["beats"]) >= 2
    assert "adventure highlight" in auto_data["story_title"]

    script_text = format_auto_beats_as_script(auto_data)
    beats = _extract_script_beats(script_text)
    assert len(beats) == len(auto_data["beats"])

    tc = _extract_script_timecodes(script_text)
    assert tc["has_timecodes"] is True
    assert len(tc["scene_targets"]) == len(auto_data["beats"])

    plan = _keyword_fallback(scenes, script_text, style=style)
    assert len(plan.instructions) == len(auto_data["beats"])
    print("✓ test_auto_beats_fallback_and_timecodes passed")


def test_ui_auto_beat_schema():
    from ui_server import EditJobRequest
    req = EditJobRequest(video_paths=["vari"], auto_beat=True, vibe="energetic", target_duration=45.0)
    assert req.script_text == ""
    assert req.auto_beat is True
    assert req.target_duration == 45.0
    assert req.fps is None
    assert req.adaptive_fps is True
    print("✓ test_ui_auto_beat_schema passed")


def test_reference_length_matching_and_anti_overcut():
    scenes = [
        VideoScene(scene_id=1, source_file="raw/clip_a.mp4", start_time=0.0, end_time=20.0, visual_description="Wide campus establishing shot"),
        VideoScene(scene_id=2, source_file="raw/clip_b.mp4", start_time=0.0, end_time=22.0, visual_description="Students conversing in hallway"),
        VideoScene(scene_id=3, source_file="raw/clip_c.mp4", start_time=0.0, end_time=20.0, visual_description="Outdoor courtyard walk"),
    ]
    style = VideoStyle(
        editing_metrics={
            "total_duration_sec": 60.0,
            "shot_count": 3,
            "average_shot_length_sec": 20.0,
        },
        summary="Long contemplative takes",
    )

    targets = _resolve_style_pacing_targets(scenes, style=style)
    assert targets["eff_target"] == 60.0
    assert targets["eff_asl"] == 20.0
    assert targets["eff_beats"] == 3

    # Simulate LLM over-cutting clip_a into 2 consecutive short pieces & trimming clip_b short
    plan = EditPlan(
        instructions=[
            EditInstruction(order=1, source_file="raw/clip_a.mp4", source_start=0.0, source_end=4.0, script_section="Beat 1", reason="Intro 1"),
            EditInstruction(order=2, source_file="raw/clip_a.mp4", source_start=4.0, source_end=8.0, script_section="Beat 1", reason="Intro 2"),
            EditInstruction(order=3, source_file="raw/clip_b.mp4", source_start=0.0, source_end=5.0, script_section="Beat 2", reason="Mid"),
        ],
        summary="Over-cut draft",
    )
    fixed = _enforce_duration_and_avoid_overcut(plan, scenes, style=style)
    total_dur = sum(i.source_end - i.source_start for i in fixed.instructions)
    # Consecutive clip_a slices merged (no split!), trimmed clips expanded, unused clip_c appended to reach ~60s
    assert len(fixed.instructions) == 3
    assert total_dur >= 55.0

    # Simulate LLM hallucinating source_end=62.0 on an 18.0s clip -> clamped & backfilled with remaining clips
    hallucinated = EditPlan(
        instructions=[
            EditInstruction(order=1, source_file="raw/clip_a.mp4", source_start=0.0, source_end=62.0, script_section="Beat 1", reason="Over-extended"),
        ],
        summary="Over-extended clip",
    )
    bounded = _enforce_duration_and_avoid_overcut(hallucinated, scenes, style=style)
    assert bounded.instructions[0].source_end <= 20.0
    assert sum(i.source_end - i.source_start for i in bounded.instructions) >= 55.0
    assert len(bounded.instructions) == 3

    # Non-consecutive overlapping repeat (A -> B -> A overlap -> B overlap) gets deduplicated cleanly
    bouncing = EditPlan(
        instructions=[
            EditInstruction(order=1, source_file="raw/clip_a.mp4", source_start=0.0, source_end=20.0, script_section="Beat 1", reason="A1"),
            EditInstruction(order=2, source_file="raw/clip_b.mp4", source_start=0.0, source_end=15.0, script_section="Beat 2", reason="B1"),
            EditInstruction(order=3, source_file="raw/clip_a.mp4", source_start=2.0, source_end=18.0, script_section="Beat 3", reason="A dup"),
            EditInstruction(order=4, source_file="raw/clip_c.mp4", source_start=0.0, source_end=20.0, script_section="Beat 3", reason="C1"),
        ],
        summary="Bouncing duplicate test",
    )
    deduped = _enforce_duration_and_avoid_overcut(bouncing, scenes, style=style)
    srcs = [i.source_file for i in deduped.instructions]
    assert len(srcs) == len(set(srcs)), f"Expected unique non-repeating clips, got {srcs}"
    print(f"✓ test_reference_length_matching_and_anti_overcut passed ({len(fixed.instructions)} cuts, {total_dur:.1f}s)")


def test_narrative_mirroring_until_told():
    scenes = [
        VideoScene(scene_id=1, source_file="clip1.mp4", start_time=0.0, end_time=15.0, visual_description="Group classroom scene"),
        VideoScene(scene_id=2, source_file="clip2.mp4", start_time=0.0, end_time=15.0, visual_description="Solo hallway walk"),
        VideoScene(scene_id=3, source_file="clip3.mp4", start_time=0.0, end_time=15.0, visual_description="Close-up peaceful reflection"),
    ]
    ref_style = VideoStyle(
        narrative_arc=StyleDimension(name="narrative_arc", label="Narrative Arc", value="Group dynamics -> individual revelation -> quiet resolution", score=0.8),
        emotional_tone=StyleDimension(name="emotional_tone", label="Tone", value="Casual social energy to introspective quiet", score=0.7),
        narrative_beats=[{"role": "Opening Hook", "visual_focus": "Group classroom", "emotional_tone": "Casual", "duration_sec": 15.0}],
        editing_metrics={"total_duration_sec": 45.0, "shot_count": 3, "average_shot_length_sec": 15.0},
    )

    # Without user override (vibe=None): narrative mirrors reference video
    mirrored = _auto_beats_fallback(scenes, style=ref_style, vibe=None)
    assert "Group dynamics -> individual revelation -> quiet resolution" in mirrored["narrative_arc"]
    assert "Reference-Matched Narrative" in mirrored["story_title"]
    assert "Target Runtime: ~45.0s" in ref_style.to_prompt_text()
    assert "REFERENCE NARRATIVE BEAT PROGRESSION" in ref_style.to_prompt_text()

    # With explicit user override (vibe="high-energy hype trailer"): user direction takes precedence
    overridden = _auto_beats_fallback(scenes, style=ref_style, vibe="high-energy hype trailer")
    assert "high-energy hype trailer" in overridden["story_title"]
    print("✓ test_narrative_mirroring_until_told passed")


if __name__ == "__main__":
    test_dynamic_planner_prompt_has_no_hardcoded_script()
    test_dynamic_reviewer_prompt_scripted_and_scriptless()
    test_auto_beats_fallback_and_timecodes()
    test_ui_auto_beat_schema()
    test_reference_length_matching_and_anti_overcut()
    test_narrative_mirroring_until_told()
    print("\n🎉 ALL DYNAMIC PLANNER, REVIEWER & AUTO-BEAT TESTS PASSED!")
