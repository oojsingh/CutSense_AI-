"""Test script for timestamped video descriptions."""

import os
import sys
import tempfile
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent))

from models import FrameDescription, VideoScene
from visual_analyzer import format_timestamp, format_frame_descriptions, write_descriptions_to_file
from scene_builder import format_scenes_text, write_scenes_to_file
from main import _write_combined_clip_description, _write_consolidated_descriptions


def test_timestamp_formatting():
    assert format_timestamp(0.0) == "00:00:00", f"Got {format_timestamp(0.0)}"
    assert format_timestamp(45.2) == "00:00:45", f"Got {format_timestamp(45.2)}"
    assert format_timestamp(125.0) == "00:02:05", f"Got {format_timestamp(125.0)}"
    assert format_timestamp(3665.0) == "01:01:05", f"Got {format_timestamp(3665.0)}"
    assert format_timestamp(1.234, include_ms=True) == "00:00:01.234", f"Got {format_timestamp(1.234, include_ms=True)}"
    print("✓ test_timestamp_formatting passed")


def test_write_descriptions_to_file():
    descs = [
        FrameDescription(timestamp=0.0, description="Intro establishing shot of conference room."),
        FrameDescription(timestamp=1.0, description="Close-up of engineer typing code."),
        FrameDescription(timestamp=2.5, description="Team collaborating at the whiteboard."),
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "test_desc.txt"
        saved = write_descriptions_to_file(descs, out_path, video_name="shot1.mp4")
        assert os.path.exists(saved)
        content = out_path.read_text(encoding="utf-8")
        assert "Timestamped Visual Descriptions for: shot1.mp4" in content
        assert "[00:00:00] (  0.0s): Intro establishing shot of conference room." in content
        assert "[00:00:01] (  1.0s): Close-up of engineer typing code." in content
        assert "[00:00:02] (  2.5s): Team collaborating at the whiteboard." in content
    print("✓ test_write_descriptions_to_file passed")


def test_scene_formatting():
    scenes = [
        VideoScene(
            scene_id=1,
            source_file="vari/shot 1.mp4",
            start_time=0.0,
            end_time=5.0,
            visual_description="Wide establishing shot of the city center.",
            dialogue="Welcome to the event.",
            mood="cheerful",
        ),
        VideoScene(
            scene_id=2,
            source_file="vari/shot 1.mp4",
            start_time=5.0,
            end_time=10.0,
            visual_description="People walking in the streets.",
            dialogue=None,
            mood="calm",
        ),
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "test_scenes.txt"
        saved = write_scenes_to_file(scenes, out_path, video_name="shot 1.mp4")
        assert os.path.exists(saved)
        content = out_path.read_text(encoding="utf-8")
        assert "Scene 1 [00:00:00 - 00:00:05]" in content
        assert "Mood: cheerful" in content
        assert 'Dialogue: "Welcome to the event."' in content
        assert "Scene 2 [00:00:05 - 00:00:10]" in content
    print("✓ test_scene_formatting passed")


def test_combined_and_consolidated():
    descs = [
        FrameDescription(timestamp=0.0, description="Shot of monument."),
        FrameDescription(timestamp=1.0, description="Crowd chanting."),
    ]
    scenes = [
        VideoScene(
            scene_id=1,
            source_file="clipA.mp4",
            start_time=0.0,
            end_time=2.0,
            visual_description="Shot of monument and crowd.",
            dialogue="Haripath chant",
            mood="energetic",
        )
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        clip_file = Path(tmpdir) / "clipA_descriptions.txt"
        _write_combined_clip_description(
            output_path=str(clip_file),
            video_name="clipA.mp4",
            video_path="videos/clipA.mp4",
            frame_descs=descs,
            scenes=scenes,
        )
        assert clip_file.exists()
        clip_content = clip_file.read_text(encoding="utf-8")
        assert "FRAME-BY-FRAME VISUAL DESCRIPTIONS" in clip_content
        assert "DETECTED SCENES & DIALOGUE BREAKDOWN" in clip_content

        cons_file = Path(tmpdir) / "video_descriptions.txt"
        _write_consolidated_descriptions(
            output_path=str(cons_file),
            all_clip_data=[("clipA.mp4", "videos/clipA.mp4", descs, scenes)],
        )
        assert cons_file.exists()
        cons_content = cons_file.read_text(encoding="utf-8")
        assert "CONSOLIDATED RAW VIDEO FOOTAGE DESCRIPTIONS" in cons_content
        assert "Total video clips analyzed: 1" in cons_content
    print("✓ test_combined_and_consolidated passed")


if __name__ == "__main__":
    test_timestamp_formatting()
    test_write_descriptions_to_file()
    test_scene_formatting()
    test_combined_and_consolidated()
    print("\nAll tests passed successfully!")
