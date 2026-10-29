"""Unit tests for audio track mixing functionality."""

import os
import sys
import tempfile

if sys.platform == "win32":
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from models import AudioTrack, EditPlan, EditInstruction


def test_audio_track_model():
    track = AudioTrack(
        path="music.mp3",
        track_type="background",
        volume=0.25,
        fade_in=1.5,
        fade_out=2.0,
        loop=True,
    )
    assert track.path == "music.mp3"
    assert track.track_type == "background"
    assert track.volume == 0.25
    assert track.fade_in == 1.5
    assert track.fade_out == 2.0
    assert track.loop is True

    # Test EditPlan with audio_tracks
    plan = EditPlan(
        instructions=[
            EditInstruction(
                order=1,
                source_file="shot1.mp4",
                source_start=0.0,
                source_end=5.0,
                script_section="Scene 1",
                reason="Intro",
            )
        ],
        audio_tracks=[track],
    )
    assert len(plan.audio_tracks) == 1
    assert plan.audio_tracks[0].path == "music.mp3"
    print("✓ test_audio_track_model passed")


def test_audio_extensions_support():
    from video_editor import AUDIO_EXTENSIONS
    for ext in [".mp3", ".wav", ".aac", ".ogg", ".flac", ".m4a"]:
        assert ext in AUDIO_EXTENSIONS, f"Expected {ext} in AUDIO_EXTENSIONS"
    print("✓ test_audio_extensions_support passed")


if __name__ == "__main__":
    test_audio_track_model()
    test_audio_extensions_support()
    print("\n🎉 ALL AUDIO TRACK TESTS PASSED!")
