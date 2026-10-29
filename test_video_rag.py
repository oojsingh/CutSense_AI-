"""Unit test for Video RAG vector store and planner integration."""

import os
import shutil
import tempfile
from models import VideoScene
from vector_store import FootageVectorStore
from ai_planner import _extract_script_beats, _keyword_fallback, _build_prompt, _extract_script_timecodes


def test_video_rag_indexing_and_retrieval():
    temp_dir = tempfile.mkdtemp()
    try:
        db_path = os.path.join(temp_dir, "test_chroma")
        store = FootageVectorStore(collection_name="test_scenes", db_path=db_path)

        scenes = [
            VideoScene(
                scene_id=1,
                source_file="vari/shot 1.mp4",
                start_time=0.0,
                end_time=5.0,
                visual_description="Wide shot of pilgrims carrying saffron flags marching at dawn",
                dialogue="Sacred pilgrimage of faith",
                mood="calm",
            ),
            VideoScene(
                scene_id=2,
                source_file="vari/shot 6.mp4",
                start_time=0.0,
                end_time=4.5,
                visual_description="Prakash volunteer wearing bright yellow safety vest with official badge",
                dialogue="I am here to guide and coordinate",
                mood="energetic",
            ),
            VideoScene(
                scene_id=3,
                source_file="vari/shot 8.mp4",
                start_time=0.0,
                end_time=4.0,
                visual_description="Police traffic command room with multiple digital monitors tracking GPS",
                dialogue=None,
                mood="tense",
            ),
        ]

        count = store.index_scenes(scenes)
        assert count == 3, f"Expected 3 indexed scenes, got {count}"

        # Test semantic search for volunteer
        results = store.retrieve_scenes("Meet Prakash the safety volunteer in yellow vest", top_k=1)
        assert len(results) > 0, "No scenes retrieved"
        assert results[0].scene_id == 2, f"Expected scene 2 (Prakash), got scene {results[0].scene_id}"

        # Test semantic search for traffic command
        results = store.retrieve_scenes("Digital command center monitors and police dispatch", top_k=1)
        assert len(results) > 0, "No scenes retrieved"
        assert results[0].scene_id == 3, f"Expected scene 3 (Command center), got scene {results[0].scene_id}"

        print("✓ test_video_rag_indexing_and_retrieval passed")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_script_beat_extraction():
    sample_script = """Scene 1: The Sacred Walk
Wide aerial tracking shot of a rural highway at dawn. Millions of pilgrims march.

Scene 2: Congestion & Gaps
Handheld camera moves into intense crowd congestion.

Scene 3: Meet Prakash
Prakash stands tall wearing yellow vest."""

    beats = _extract_script_beats(sample_script)
    assert len(beats) >= 3, f"Expected at least 3 beats, got {len(beats)}"
    assert "Scene 1" in beats[0][0], f"Expected Scene 1, got {beats[0][0]}"
    print("✓ test_script_beat_extraction passed")


def test_rag_keyword_fallback():
    scenes = [
        VideoScene(
            scene_id=1,
            source_file="vari/shot 1.mp4",
            start_time=0.0,
            end_time=5.0,
            visual_description="Pilgrims marching at dawn",
            dialogue=None,
            mood="calm",
        )
    ]
    plan = _keyword_fallback(scenes, "Scene 1: The Sacred Walk")
    assert len(plan.instructions) > 0, "Expected at least 1 instruction"
    print("✓ test_rag_keyword_fallback passed")


def test_audit_coverage_and_blank_placeholders():
    temp_dir = tempfile.mkdtemp()
    try:
        db_path = os.path.join(temp_dir, "test_chroma")
        store = FootageVectorStore(collection_name="test_audit", db_path=db_path)

        scenes = [
            VideoScene(
                scene_id=1,
                source_file="vari/shot 1.mp4",
                start_time=0.0,
                end_time=5.0,
                visual_description="Pilgrims marching at dawn with saffron flags",
                dialogue=None,
                mood="calm",
            )
        ]
        store.index_scenes(scenes)

        beats = [
            ("Scene 1: The Sacred Walk", "Pilgrims walking at dawn"),
            ("Scene 99: Alien Spaceship Landing", "Cybernetic alien saucer descends onto mars volcanic craters"),
        ]

        audit = store.audit_coverage(beats, distance_threshold=0.40)
        assert len(audit) == 2
        # First beat should match
        assert audit[0]["has_match"] is True, f"Expected match for Scene 1, got distance {audit[0]['distance']}"
        # Second beat should NOT match (missing footage!)
        assert audit[1]["has_match"] is False, f"Expected no match for Alien Spaceship, got distance {audit[1]['distance']}"

        # Test fallback with blank_beats
        blank_beats = {"Scene 99: Alien Spaceship Landing"}
        plan = _keyword_fallback(scenes, "Scene 99: Alien Spaceship Landing", blank_beats=blank_beats)
        assert any(i.source_file == "__BLANK__" and i.is_placeholder for i in plan.instructions), "Blank placeholder not generated"

        print("✓ test_audit_coverage_and_blank_placeholders passed")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_script_timecode_enforcement():
    with open("script.txt", "r", encoding="utf-8") as f:
        script_with_tc = f.read()

    tc_with = _extract_script_timecodes(script_with_tc)
    assert tc_with["has_timecodes"] is True
    assert tc_with["total_target_seconds"] == 180.0
    assert len(tc_with["scene_targets"]) == 10

    script_no_tc = "Scene 1: Pilgrims walking\nScene 2: Traffic congestion"
    tc_no = _extract_script_timecodes(script_no_tc)
    assert tc_no["has_timecodes"] is False
    assert tc_no["total_target_seconds"] == 0.0

    print("✓ test_script_timecode_enforcement passed")


if __name__ == "__main__":
    test_script_beat_extraction()
    test_rag_keyword_fallback()
    test_video_rag_indexing_and_retrieval()
    test_audit_coverage_and_blank_placeholders()
    test_script_timecode_enforcement()
    print("\nAll Video RAG tests passed successfully!")
