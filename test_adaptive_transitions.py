"""Tests for motion-adaptive variable-FPS frame extraction and cut/transition detection."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

if sys.platform == "win32":
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np

from frame_extractor import detect_cuts_and_transitions, extract_frames_adaptive
from models import FrameDescription, TranscriptSegment
from scene_builder import build_scenes
from style_analyzer import compute_editing_metrics


def _make_synthetic_test_video(path: str, fps: int = 30) -> None:
    """Create a 9.0s synthetic MP4 with fade-in, static shot, 0.45s fast cut, high-motion shot, dissolve, and fade-out."""
    w, h = 320, 180
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))

    total_frames = int(9.0 * fps)  # 270 frames
    for idx in range(total_frames):
        t = idx / fps
        frame = np.zeros((h, w, 3), dtype=np.uint8)

        if t < 0.4:
            # Fade-in to blue scene
            alpha = t / 0.4
            frame[:] = (int(200 * alpha), int(90 * alpha), int(30 * alpha))
        elif t < 3.0:
            # Static low-motion blue scene
            frame[:] = (200, 90, 30)
            cv2.rectangle(frame, (40, 40), (110, 110), (240, 200, 80), -1)
        elif t < 3.45:
            # Rapid 0.45s red flash/fast-cut scene
            frame[:] = (30, 40, 220)
            cv2.circle(frame, (160, 90), 45, (255, 255, 255), -1)
        elif t < 6.0:
            # High-motion green scene (fast-moving blocks)
            frame[:] = (40, 175, 45)
            x1 = int(((idx * 17) % (w - 60)))
            y1 = int(((idx * 11) % (h - 50)))
            cv2.rectangle(frame, (x1, y1), (x1 + 60, y1 + 50), (255, 240, 220), -1)
            cv2.circle(frame, (w - x1 - 20, h - y1 - 20), 22, (20, 20, 240), -1)
        elif t < 6.8:
            # Smooth cross-dissolve (0.8s) from green scene to magenta scene
            alpha = (t - 6.0) / 0.8
            src_a = np.full((h, w, 3), (40, 175, 45), dtype=np.float32)
            src_b = np.full((h, w, 3), (200, 50, 180), dtype=np.float32)
            cv2.rectangle(src_b, (90, 35), (230, 145), (50, 230, 250), -1)
            blended = (1.0 - alpha) * src_a + alpha * src_b
            frame = np.clip(blended, 0, 255).astype(np.uint8)
        elif t < 8.5:
            # Stable magenta scene
            frame[:] = (200, 50, 180)
            cv2.rectangle(frame, (90, 35), (230, 145), (50, 230, 250), -1)
        else:
            # Fade-out to black (8.5s - 9.0s)
            alpha = max(0.0, 1.0 - (t - 8.5) / 0.5)
            frame[:] = (int(200 * alpha), int(50 * alpha), int(180 * alpha))

        writer.write(frame)
    writer.release()


def test_fast_cuts_transitions_and_variable_fps():
    with tempfile.TemporaryDirectory() as tmpdir:
        vid_path = os.path.join(tmpdir, "synthetic_cuts.mp4")
        frames_dir = os.path.join(tmpdir, "frames")
        _make_synthetic_test_video(vid_path, fps=30)

        dynamics = detect_cuts_and_transitions(vid_path)
        shots = dynamics["shots"]
        transitions = dynamics["transitions"]
        t_counts = dynamics["transition_counts"]

        print(f"Detected {len(shots)} shots, transitions: {t_counts}")
        for sh in shots:
            print(f"  Shot {sh['shot_id']}: {sh['start_time']:.2f}s - {sh['end_time']:.2f}s (dur={sh['duration']:.2f}s, motion={sh['avg_motion']:.3f}, {sh['entry_transition']}->{sh['exit_transition']})")

        # Must catch the fast 0.45s cut (< 1.0s)
        fast_shots = [s for s in shots if s["duration"] < 1.0]
        assert len(fast_shots) >= 1, f"Expected >= 1 fast shot (<1.0s), got shots: {shots}"

        # Must detect fade_in, hard_cut, dissolve, and fade_out
        t_types = {t["transition_type"] for t in transitions}
        assert "fade_in" in t_types, f"Expected fade_in in {t_types}"
        assert "hard_cut" in t_types, f"Expected hard_cut in {t_types}"
        assert "dissolve" in t_types, f"Expected dissolve in {t_types}"
        assert "fade_out" in t_types, f"Expected fade_out in {t_types}"

        # High-motion green shot (~3.45s-6.0s) must have higher avg_motion than static blue shot (~0.4s-3.0s)
        static_shot = next((s for s in shots if 0.5 <= (s["start_time"] + s["end_time"]) / 2 <= 2.8), None)
        motion_shot = next((s for s in shots if 3.8 <= (s["start_time"] + s["end_time"]) / 2 <= 5.8), None)
        assert static_shot is not None and motion_shot is not None
        assert motion_shot["avg_motion"] > static_shot["avg_motion"] * 2.0, (
            f"Expected high-motion shot ({motion_shot['avg_motion']}) > 2x static ({static_shot['avg_motion']})"
        )

        # Run variable-pace extraction
        frames, _ = extract_frames_adaptive(
            vid_path,
            min_fps=0.35,
            max_fps=3.0,
            out_dir=frames_dir,
            dynamics=dynamics,
        )
        assert len(frames) >= 6
        for _, fpath in frames:
            assert os.path.isfile(fpath)

        # Verify variable pace: more frames during 3.5s-6.0s high-motion than 0.5s-3.0s static (same 2.5s window!)
        static_win_frames = [t for t, _ in frames if 0.5 <= t <= 2.95]
        motion_win_frames = [t for t, _ in frames if 3.5 <= t <= 5.95]
        assert len(motion_win_frames) > len(static_win_frames), (
            f"Expected more adaptive frames in high-motion ({len(motion_win_frames)}) than static ({len(static_win_frames)})"
        )

        # Verify rapid 0.45s cut received at least 1 keyframe
        fast_cut_frames = [t for t, _ in frames if 2.95 <= t <= 3.5]
        assert len(fast_cut_frames) >= 1, f"Fast cut window missed in adaptive extraction: {[t for t, _ in frames]}"

        # Verify optical-aligned build_scenes + compute_editing_metrics
        mock_descs = [FrameDescription(timestamp=ts, description="Wide shot of colorful scene") for ts, _ in frames]
        scenes = build_scenes(mock_descs, [], source_file=vid_path, cuts=shots)
        assert len(scenes) == len(shots)

        metrics = compute_editing_metrics(
            dynamics["duration"],
            scenes,
            transitions=transitions,
            avg_motion_score=dynamics["avg_motion_score"],
        )
        assert metrics["fast_cuts_under_1s"] >= 1
        assert metrics["transition_counts"].get("hard_cut", 0) >= 1
        assert metrics["transition_counts"].get("dissolve", 0) >= 1

        print("✓ test_fast_cuts_transitions_and_variable_fps passed")


def test_real_workspace_video_dynamics():
    if not os.path.isfile("final_video.mp4"):
        print("⚠ Skipping real video test (final_video.mp4 not found)")
        return
    dynamics = detect_cuts_and_transitions("final_video.mp4")
    assert dynamics["duration"] > 0
    assert len(dynamics["shots"]) >= 2
    print(
        f"✓ test_real_workspace_video_dynamics passed "
        f"(final_video.mp4: {len(dynamics['shots'])} shots, transitions={dynamics['transition_counts']}, avg_motion={dynamics['avg_motion_score']})"
    )


if __name__ == "__main__":
    test_fast_cuts_transitions_and_variable_fps()
    test_real_workspace_video_dynamics()
    print("\n🎉 ALL ADAPTIVE EXTRACTION & TRANSITION TESTS PASSED!")
