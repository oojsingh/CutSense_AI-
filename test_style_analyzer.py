"""Unit tests for the Video Editing & Storytelling Style Analyzer."""

import json
import os
import tempfile
from pathlib import Path

from models import (
    FrameDescription,
    StyleDimension,
    TranscriptSegment,
    VideoScene,
    VideoStyle,
)
from style_analyzer import (
    classify_camera_motion,
    classify_lighting_mood,
    classify_shot_scale,
    compute_editing_metrics,
    _build_style_prompt,
    _parse_style_response,
)
from ai_planner import _build_prompt, _keyword_fallback


def test_cinematic_classifiers():
    # Shot Scale
    assert classify_shot_scale("Macro close-up detail of person's eyes") == "extreme_close_up"
    assert classify_shot_scale("Tight portrait headshot of the speaker") == "close_up"
    assert classify_shot_scale("Medium shot waist-up conversation between two people") == "medium_shot"
    assert classify_shot_scale("Wide establishing shot of the rural temple") == "wide_shot"
    assert classify_shot_scale("Drone aerial bird's eye view over the valley") == "extreme_wide_shot"

    # Camera Motion
    assert classify_camera_motion("Fixed tripod stationary shot of the gate") == "static"
    assert classify_camera_motion("Intense handheld run-and-gun motion through the crowd") == "handheld"
    assert classify_camera_motion("Camera panning smoothly across the horizon") == "pan_tilt"
    assert classify_camera_motion("Steadicam tracking shot following the guide") == "tracking_dolly"
    assert classify_camera_motion("Rapid crash zoom onto the digital screen") == "zoom"

    # Lighting / Mood
    assert classify_lighting_mood("Bright sunny daylight open sky") == "high_key_bright"
    assert classify_lighting_mood("Dark moody shadow silhouette at night") == "low_key_moody"
    assert classify_lighting_mood("Warm golden hour sunset over the river") == "warm_golden"
    assert classify_lighting_mood("Cool blue clinical fluorescent lighting") == "cool_clinical"
    assert classify_lighting_mood("Vibrant colorful saturated saffron flags") == "saturated_vibrant"
    assert classify_lighting_mood("Muted desaturated grayscale architectural view") == "desaturated_muted"

    print("✓ test_cinematic_classifiers passed")


def test_compute_editing_metrics():
    scenes = [
        VideoScene(
            scene_id=1,
            source_file="test.mp4",
            start_time=0.0,
            end_time=3.0,
            visual_description="Wide establishing shot of the sunrise",
        ),
        VideoScene(
            scene_id=2,
            source_file="test.mp4",
            start_time=3.0,
            end_time=5.0,
            visual_description="Close-up portrait of pilgrim chanting",
        ),
        VideoScene(
            scene_id=3,
            source_file="test.mp4",
            start_time=5.0,
            end_time=9.0,
            visual_description="Steadicam tracking shot following the guide through the crowd",
        ),
    ]

    transcripts = [
        TranscriptSegment(start_time=0.5, end_time=2.5, text="Welcome to the sacred journey"),
        TranscriptSegment(start_time=3.0, end_time=4.5, text="Chanting with pure devotion"),
    ]

    metrics = compute_editing_metrics(total_duration=9.0, shots=scenes, transcripts=transcripts)

    assert metrics["total_duration_sec"] == 9.0
    assert metrics["shot_count"] == 3
    assert abs(metrics["average_shot_length_sec"] - 3.0) < 0.05
    assert metrics["min_shot_length_sec"] == 2.0
    assert metrics["max_shot_length_sec"] == 4.0
    assert metrics["cuts_per_minute"] == 20.0  # (3 cuts / 9s) * 60 = 20 CPM
    assert "Fast" in metrics["pacing_category"]

    # Speech density
    # Speech duration = (2.5 - 0.5) + (4.5 - 3.0) = 2.0 + 1.5 = 3.5s
    # Coverage = 3.5 / 9.0 ≈ 0.389
    assert 0.35 <= metrics["speech_coverage_ratio"] <= 0.45
    assert metrics["total_words"] == 9
    assert metrics["shot_scale_distribution"]["wide_shot"] >= 1
    assert metrics["shot_scale_distribution"]["close_up"] >= 1
    assert metrics["camera_motion_distribution"]["tracking_dolly"] >= 1

    print("✓ test_compute_editing_metrics passed")


def test_style_response_parsing():
    raw_llm_json = """<think>
Evaluating video style and pacing dynamics.
</think>
```json
{
  "editing_rhythm": {
    "value": "Fast-cut rhythmic pacing with ~2.5s ASL",
    "score": 0.82,
    "notes": "Sharp, energetic cuts timed to crowd movement"
  },
  "visual_storytelling": {
    "value": "Alternates wide contextual vistas with intimate human close-ups",
    "score": 0.78,
    "notes": "Creates strong emotional connection"
  },
  "camera_dynamics": {
    "value": "Dynamic handheld with energetic push-ins",
    "score": 0.85,
    "notes": "High kinetic energy"
  },
  "color_lighting": {
    "value": "Warm golden sunrise palette with rich cultural tones",
    "score": 0.90,
    "notes": "Evocative atmosphere"
  },
  "narrative_arc": {
    "value": "Linear pilgrimage odyssey: Morning prayer to evening celebration",
    "score": 0.88,
    "notes": "Clear emotional escalation"
  },
  "hook_strategy": {
    "value": "Instant visual impact with wide golden vista in first 2s",
    "score": 0.92,
    "notes": "Hooks the audience immediately"
  },
  "emotional_tone": {
    "value": "Reverent, communal, and uplifting",
    "score": 0.85,
    "notes": "Inspires deep empathy"
  },
  "audio_pacing": {
    "value": "Ambient chanting underscored by rhythmic narrator commentary",
    "score": 0.70,
    "notes": "Balanced soundscape"
  },
  "summary": "An energetic cultural travelogue combining fast rhythmic cutting with intimate character portraits.",
  "editing_rules": [
    "Cut every 2.0 to 3.0 seconds to maintain forward momentum.",
    "Pair every wide establishing shot with an immediate close-up.",
    "Sync visual cuts to rhythmic audio cadence.",
    "Maintain warm golden color grading throughout."
  ]
}
```"""

    metrics = {
        "total_duration_sec": 30.0,
        "shot_count": 12,
        "average_shot_length_sec": 2.5,
        "pacing_category": "Fast / Dynamic Commercial",
        "cuts_per_minute": 24.0,
    }

    style = _parse_style_response(raw_llm_json, "reference_video.mp4", metrics)

    assert style.source_video == "reference_video.mp4"
    assert style.editing_rhythm is not None
    assert "Fast-cut" in style.editing_rhythm.value
    assert style.editing_rhythm.score == 0.82
    assert style.visual_storytelling is not None
    assert style.camera_dynamics is not None
    assert style.narrative_arc is not None
    assert len(style.editing_rules) == 4
    assert "energetic cultural travelogue" in style.summary

    print("✓ test_style_response_parsing passed")


def test_video_style_serialization_and_reporting():
    style = VideoStyle(
        source_video="ref.mp4",
        editing_rhythm=StyleDimension(
            name="editing_rhythm",
            label="Editing Rhythm & Pacing",
            value="Fast cuts, ~2.5s ASL",
            score=0.8,
            notes="Dynamic cuts",
        ),
        visual_storytelling=StyleDimension(
            name="visual_storytelling",
            label="Visual Storytelling",
            value="Wide to close-up contrast",
            score=0.75,
            notes="Strong visual variety",
        ),
        narrative_arc=StyleDimension(
            name="narrative_arc",
            label="Narrative Arc",
            value="3-Act Hero Journey",
            score=0.85,
            notes="Clear resolution",
        ),
        editing_rules=[
            "Cut every 2.5s",
            "Pair wide with close-up",
        ],
        editing_metrics={
            "total_duration_sec": 45.0,
            "shot_count": 18,
            "average_shot_length_sec": 2.5,
            "cuts_per_minute": 24.0,
            "pacing_category": "Fast / Dynamic Commercial",
            "speech_coverage_ratio": 0.40,
            "words_per_minute": 120.0,
            "shot_scale_distribution": {"close_up": 10, "wide_shot": 8},
        },
        summary="A fast-paced inspirational short.",
    )

    # Test prompt formatting
    prompt_text = style.to_prompt_text()
    assert "REFERENCE VIDEO STYLE PROFILE" in prompt_text
    assert "Target ASL: ~2.5s/shot" in prompt_text
    assert "Cut Tempo: ~24.0 cuts/min" in prompt_text
    assert "Fast cuts, ~2.5s ASL" in prompt_text
    assert "RULES TO EMULATE THIS EDITING STYLE" in prompt_text

    # Test markdown report formatting
    report = style.to_markdown_report()
    assert "# 🎬 Cinematic Style Dossier: ref.mp4" in report
    assert "Average Shot Length (ASL)" in report
    assert "Fast / Dynamic Commercial" in report
    assert "Editing Rules for Recreating This Style" in report

    # Test JSON serialization / deserialization roundtrip
    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = os.path.join(tmpdir, "style.json")
        style.save_json(json_path)
        assert os.path.exists(json_path)

        loaded = VideoStyle.load_json(json_path)
        assert loaded.source_video == "ref.mp4"
        assert loaded.editing_rhythm.value == "Fast cuts, ~2.5s ASL"
        assert loaded.editing_metrics["average_shot_length_sec"] == 2.5
        assert len(loaded.editing_rules) == 2

    print("✓ test_video_style_serialization_and_reporting passed")


def test_planner_style_integration():
    style = VideoStyle(
        source_video="ref.mp4",
        editing_rhythm=StyleDimension(
            name="editing_rhythm",
            label="Editing Rhythm & Pacing",
            value="Fast cuts (~2.2s ASL)",
            score=0.85,
        ),
        editing_metrics={
            "average_shot_length_sec": 2.2,
            "cuts_per_minute": 27.2,
            "pacing_category": "Fast / Dynamic Commercial",
        },
        editing_rules=["Cut every 2.2 seconds"],
        reference_scenes=[
            {"scene_id": 1, "start_time": 0.0, "end_time": 2.2, "visual_description": "Wide courtyard", "dialogue": "Start", "mood": "bright"}
        ],
        summary="High-speed dynamic edit.",
    )

    assert "REFERENCE VIDEO SCENE-BY-SCENE BREAKDOWN" in style.to_prompt_text()
    assert "Reference Scene-by-Scene Analysis" in style.to_markdown_report()

    scenes = [
        VideoScene(
            scene_id=1,
            source_file="vari/shot 1.mp4",
            start_time=0.0,
            end_time=10.0,
            visual_description="Pilgrims marching at dawn",
        )
    ]

    # Test prompt generation incorporates style
    prompt = _build_prompt(
        scenes=scenes,
        script="Scene 1: Dawn March\nPilgrims move forward.",
        style=style,
    )
    assert "REFERENCE VIDEO STYLE PROFILE" in prompt
    assert "Target ASL: ~2.2s/shot" in prompt
    assert "Fast cuts (~2.2s ASL)" in prompt

    # Test fallback target duration adopts style ASL
    plan = _keyword_fallback(
        scenes=scenes,
        script="Scene 1: Dawn March\nPilgrims move forward.",
        style=style,
    )
    assert len(plan.instructions) > 0
    # Expected duration for the cut should equal style ASL (2.2s) rather than default 5.0s!
    cut_dur = plan.instructions[0].source_end - plan.instructions[0].source_start
    assert abs(cut_dur - 2.2) < 0.01

    print("✓ test_planner_style_integration passed")


if __name__ == "__main__":
    test_cinematic_classifiers()
    test_compute_editing_metrics()
    test_style_response_parsing()
    test_video_style_serialization_and_reporting()
    test_planner_style_integration()
    print("\n🎉 ALL STYLE ANALYZER UNIT TESTS PASSED!")
