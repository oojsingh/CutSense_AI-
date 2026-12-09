from __future__ import annotations

import math
import os
import statistics
import subprocess
from pathlib import Path
from typing import Any

from rich.console import Console

from config import Config, find_ffmpeg

console = Console()


def _get_ffmpeg() -> str:
    """Return path to ffmpeg binary."""
    path = find_ffmpeg()
    if path is None:
        raise RuntimeError("FFmpeg not found. Install it from https://ffmpeg.org/")
    return path


def _get_ffprobe() -> str:
    """Return path to ffprobe binary."""
    path = find_ffmpeg()
    if path is None:
        raise RuntimeError("FFmpeg not found.")
    d = os.path.dirname(path)
    probe = os.path.join(d, "ffprobe.exe")
    if os.path.isfile(probe):
        return probe
    return "ffprobe"


def extract_frames(
    video_path: str,
    fps: float | int | None = None,
    out_dir: str | None = None,
) -> list[tuple[float, str]]:
    """Extract frames at the given FPS. Returns list of (timestamp, frame_path)."""
    cfg = Config()
    fps = fps if fps is not None else cfg.fps
    out_dir = out_dir or cfg.frames_dir
    os.makedirs(out_dir, exist_ok=True)

    # Clean any existing frames
    for f in Path(out_dir).glob("frame_*.jpg"):
        f.unlink()

    ffmpeg = _get_ffmpeg()
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-i", video_path,
        "-vf", f"fps={fps}",
        "-q:v", "2",
        os.path.join(out_dir, "frame_%04d.jpg"),
    ]
    subprocess.run(cmd, check=True)

    # Get video duration to compute timestamps
    duration = _get_duration(video_path)
    num_frames = len(list(Path(out_dir).glob("frame_*.jpg")))
    interval = 1.0 / fps

    frames: list[tuple[float, str]] = []
    for i in range(num_frames):
        ts = min(i * interval, duration)
        path = os.path.join(out_dir, f"frame_{i+1:04d}.jpg")
        if os.path.exists(path):
            frames.append((ts, path))

    return frames


def _get_duration(video_path: str) -> float:
    """Get video duration in seconds via ffprobe."""
    ffprobe = _get_ffprobe()
    cmd = [
        ffprobe, "-v", "error",
        "-show_entries", "format=duration",
        "-of", "csv=p=0",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


def cleanup_frames(out_dir: str | None = None) -> None:
    """Remove extracted frames."""
    out_dir = out_dir or Config().frames_dir
    for f in Path(out_dir).glob("frame_*.jpg"):
        try:
            f.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Frame-Accurate Cut, Transition & Motion Analysis + Variable-FPS Extraction
# ---------------------------------------------------------------------------

def detect_cuts_and_transitions(
    video_path: str,
    hard_cut_threshold: float = 0.26,
    min_shot_len: float = 0.18,
) -> dict[str, Any]:
    """Scan native video frames with OpenCV to detect fast cuts, transitions, and per-frame motion.

    Detects:
      - hard_cut: sharp single-frame visual boundary (catches fast cuts down to ~0.18s)
      - dissolve: gradual multi-frame cross-dissolve between two distinct shots
      - fade_in / fade_out: smooth luminance ramp from/to black
      - flash_cut: sudden high-luminance flash transition
      - whip_pan: high-motion blur transition connecting distinct shots
    """
    import cv2
    import numpy as np

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video with OpenCV: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if native_fps <= 0 or math.isnan(native_fps):
        native_fps = 30.0

    timestamps: list[float] = []
    lumas: list[float] = []
    pixel_diffs: list[float] = [0.0]
    hist_dists: list[float] = [0.0]
    cut_scores: list[float] = [0.0]
    motion_scores: list[float] = [0.0]
    hists: list[Any] = []

    prev_small = None
    prev_hist = None
    rate_norm = native_fps / 30.0
    idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = idx / native_fps
            small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            hist = hist / max(1e-7, float(hist.sum()))

            luma = float(np.mean(gray))
            timestamps.append(ts)
            lumas.append(luma)
            hists.append(hist)

            if prev_small is not None and prev_hist is not None:
                pdiff = float(np.mean(np.abs(small.astype(np.int16) - prev_small.astype(np.int16))) / 255.0)
                hdist = max(0.0, min(1.0, float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))))
                cscore = 0.55 * hdist + 0.45 * pdiff
                mscore = min(1.0, pdiff * 4.5 * rate_norm)

                pixel_diffs.append(pdiff)
                hist_dists.append(hdist)
                cut_scores.append(cscore)
                motion_scores.append(mscore)

            prev_small = small
            prev_hist = hist
            idx += 1
    finally:
        cap.release()

    n_frames = len(timestamps)
    duration = (n_frames / native_fps) if n_frames > 0 else _get_duration(video_path)
    if n_frames < 2:
        return {
            "fps": native_fps,
            "duration": duration,
            "frame_count": n_frames,
            "shots": [{"shot_id": 1, "start_time": 0.0, "end_time": duration, "duration": duration, "avg_motion": 0.0, "peak_motion": 0.0, "entry_transition": "none", "exit_transition": "none"}],
            "transitions": [],
            "motion_profile": [(0.0, 0.0)],
            "transition_counts": {},
            "avg_motion_score": 0.0,
        }

    transitions: list[dict[str, Any]] = []
    min_gap_frames = max(2, int(round(min_shot_len * native_fps)))

    # 1. Detect Fade-Ins and Fade-Outs via luminance floor crossings
    dark_thresh = 18.0
    bright_thresh = 28.0
    i = 0
    while i < n_frames:
        if lumas[i] < dark_thresh:
            # Scan backward for fade_out start
            if i > 2 and lumas[i - 1] >= dark_thresh:
                j = i - 1
                while j > 0 and lumas[j] < bright_thresh and (i - j) < int(2.5 * native_fps):
                    j -= 1
                if lumas[j] >= bright_thresh and (i - j) >= 3:
                    transitions.append({
                        "timestamp": round(timestamps[j], 3),
                        "end_timestamp": round(timestamps[i], 3),
                        "duration": round(timestamps[i] - timestamps[j], 3),
                        "transition_type": "fade_out",
                        "confidence": 0.85,
                    })
            # Scan forward out of dark floor for fade_in
            k = i
            while k < n_frames - 1 and lumas[k] < dark_thresh:
                k += 1
            if k < n_frames - 1 and lumas[k] >= dark_thresh:
                m = k
                while m < n_frames - 1 and lumas[m] < bright_thresh and (m - k) < int(2.5 * native_fps):
                    m += 1
                if lumas[m] >= bright_thresh and (m - i) >= 3:
                    transitions.append({
                        "timestamp": round(timestamps[i], 3),
                        "end_timestamp": round(timestamps[m], 3),
                        "duration": round(timestamps[m] - timestamps[i], 3),
                        "transition_type": "fade_in",
                        "confidence": 0.85,
                    })
                i = m + 1
                continue
        i += 1

    # 2. Detect Hard Cuts, Flash Cuts, and Whip Pans
    cut_frames: list[int] = []
    for i in range(1, n_frames):
        # Local window median (excluding immediate neighbors)
        win_lo = max(1, i - 12)
        win_hi = min(n_frames, i + 13)
        neighbors = [cut_scores[j] for j in range(win_lo, win_hi) if abs(j - i) > 1]
        local_med = statistics.median(neighbors) if neighbors else 0.02

        score = cut_scores[i]
        is_peak = (i == 1 or score >= cut_scores[i - 1]) and (i == n_frames - 1 or score >= cut_scores[i + 1])

        if is_peak and score >= hard_cut_threshold and score >= 2.4 * (local_med + 0.02):
            if cut_frames and (i - cut_frames[-1]) < min_gap_frames:
                # Replace previous if this peak is stronger
                if score > cut_scores[cut_frames[-1]]:
                    cut_frames[-1] = i
                continue
            cut_frames.append(i)

    for cf in cut_frames:
        # Classify transition type around cut frame
        pre_luma = statistics.mean(lumas[max(0, cf - 4):cf]) if cf >= 1 else lumas[0]
        cur_luma = lumas[cf]
        post_luma = statistics.mean(lumas[cf + 1:min(n_frames, cf + 5)]) if cf + 1 < n_frames else cur_luma

        win_motion = statistics.mean(motion_scores[max(0, cf - 2):min(n_frames, cf + 3)])
        pre_h = hists[max(0, cf - 3)]
        post_h = hists[min(n_frames - 1, cf + 3)]
        end_dist = max(0.0, min(1.0, float(cv2.compareHist(pre_h, post_h, cv2.HISTCMP_BHATTACHARYYA))))

        if cur_luma > pre_luma + 55 and cur_luma > post_luma + 45:
            t_type = "flash_cut"
        elif win_motion >= 0.65 and end_dist >= 0.25 and cut_scores[cf] < 0.55:
            t_type = "whip_pan"
        else:
            t_type = "hard_cut"

        # Skip if already inside a detected fade window
        ts = timestamps[cf]
        in_fade = any(
            tr["transition_type"] in ("fade_in", "fade_out") and tr["timestamp"] - 0.15 <= ts <= tr["end_timestamp"] + 0.15
            for tr in transitions
        )
        if not in_fade:
            transitions.append({
                "timestamp": round(ts, 3),
                "end_timestamp": round(ts, 3),
                "duration": 0.0,
                "transition_type": t_type,
                "confidence": round(min(1.0, cut_scores[cf] / max(hard_cut_threshold, 0.01) * 0.65), 3),
            })

    # 3. Detect Cross-Dissolves (sustained gradual delta between two distinct histograms)
    base_pdiff = statistics.median(pixel_diffs[1:]) if n_frames > 2 else 0.02
    step = max(2, int(round(0.25 * native_fps)))
    win_len = max(4, int(round(0.65 * native_fps)))
    pos = 1
    while pos + win_len < n_frames:
        t_start = timestamps[pos]
        t_end = timestamps[pos + win_len]
        # Skip if a hard cut or fade overlaps this window
        has_overlap = any(
            (tr["timestamp"] <= t_end + 0.2 and tr["end_timestamp"] >= t_start - 0.2)
            for tr in transitions
        )
        if has_overlap:
            pos += step
            continue

        avg_pd = statistics.mean(pixel_diffs[pos:pos + win_len])
        min_l = min(lumas[pos:pos + win_len])
        end_hdist = max(0.0, min(1.0, float(cv2.compareHist(hists[pos], hists[pos + win_len], cv2.HISTCMP_BHATTACHARYYA))))

        if min_l >= 20.0 and avg_pd > max(0.012, 1.6 * base_pdiff) and end_hdist >= 0.35:
            # Confirm it's smooth rather than a single jump
            max_pd = max(pixel_diffs[pos:pos + win_len])
            if max_pd < 0.25:
                transitions.append({
                    "timestamp": round(t_start, 3),
                    "end_timestamp": round(t_end, 3),
                    "duration": round(t_end - t_start, 3),
                    "transition_type": "dissolve",
                    "confidence": round(min(1.0, end_hdist), 3),
                })
                pos += win_len + step
                continue
        pos += step

    transitions.sort(key=lambda t: t["timestamp"])

    # Build optical shot boundaries from transitions
    boundary_times: list[tuple[float, str]] = []
    for tr in transitions:
        mid_t = (tr["timestamp"] + tr["end_timestamp"]) / 2.0
        if tr["transition_type"] == "fade_in" and tr["timestamp"] < 0.5:
            # Opening fade-in starts shot 1 rather than splitting
            continue
        if tr["transition_type"] == "fade_out" and tr["end_timestamp"] > duration - 0.5:
            continue
        if mid_t <= 0.1 or mid_t >= duration - 0.1:
            continue
        if boundary_times and (mid_t - boundary_times[-1][0]) < min_shot_len:
            continue
        boundary_times.append((mid_t, tr["transition_type"]))

    split_points = [0.0] + [b[0] for b in boundary_times] + [duration]
    shots: list[dict[str, Any]] = []
    for s_idx in range(len(split_points) - 1):
        st = split_points[s_idx]
        en = split_points[s_idx + 1]
        if en <= st:
            continue
        f_lo = min(n_frames - 1, max(0, int(st * native_fps)))
        f_hi = min(n_frames, max(f_lo + 1, int(en * native_fps)))
        seg_motion = motion_scores[f_lo:f_hi] or [0.0]

        entry_tr = "none"
        if s_idx == 0 and any(tr["transition_type"] == "fade_in" and tr["timestamp"] < 0.5 for tr in transitions):
            entry_tr = "fade_in"
        elif s_idx > 0:
            entry_tr = boundary_times[s_idx - 1][1]

        exit_tr = "none"
        if s_idx < len(boundary_times):
            exit_tr = boundary_times[s_idx][1]
        elif any(tr["transition_type"] == "fade_out" and tr["end_timestamp"] > duration - 0.5 for tr in transitions):
            exit_tr = "fade_out"

        shots.append({
            "shot_id": len(shots) + 1,
            "start_time": round(st, 3),
            "end_time": round(en, 3),
            "duration": round(en - st, 3),
            "avg_motion": round(float(statistics.mean(seg_motion)), 3),
            "peak_motion": round(float(max(seg_motion)), 3),
            "entry_transition": entry_tr,
            "exit_transition": exit_tr,
        })

    t_counts: dict[str, int] = {}
    for tr in transitions:
        tt = tr["transition_type"]
        t_counts[tt] = t_counts.get(tt, 0) + 1

    avg_motion = float(statistics.mean(motion_scores)) if motion_scores else 0.0

    return {
        "fps": round(native_fps, 3),
        "duration": round(duration, 3),
        "frame_count": n_frames,
        "shots": shots,
        "transitions": transitions,
        "motion_profile": list(zip(timestamps, motion_scores)),
        "transition_counts": t_counts,
        "avg_motion_score": round(avg_motion, 3),
    }


def extract_frames_adaptive(
    video_path: str,
    min_fps: float = 0.35,
    max_fps: float = 3.0,
    motion_sensitivity: float = 1.25,
    max_frames: int | None = None,
    out_dir: str | None = None,
    dynamics: dict[str, Any] | None = None,
) -> tuple[list[tuple[float, str]], dict[str, Any]]:
    """Extract frames at a variable pace driven by scene motion and shot boundaries.

    - Static / low-motion scenes sample slowly near `min_fps` (saving VLM tokens/time).
    - High-motion / fast-action scenes ramp smoothly up toward `max_fps`.
    - Every detected shot receives at least 1 keyframe right after entry so fast cuts are never skipped.

    Returns (frames, dynamics_dict).
    """
    import cv2

    cfg = Config()
    out_dir = out_dir or cfg.frames_dir
    os.makedirs(out_dir, exist_ok=True)

    for f in Path(out_dir).glob("frame_*.jpg"):
        f.unlink()

    if dynamics is None:
        dynamics = detect_cuts_and_transitions(video_path)

    motion_profile: list[tuple[float, float]] = dynamics.get("motion_profile", [])
    shots: list[dict[str, Any]] = dynamics.get("shots", [])
    duration: float = float(dynamics.get("duration") or _get_duration(video_path))
    native_fps: float = float(dynamics.get("fps") or 30.0)

    # 1. Determine variable-pace target timestamps
    selected_times: list[float] = []
    if motion_profile:
        # Accumulate fractional frame budget over each native frame interval
        acc = 1.0  # trigger first frame at t=0
        dt = 1.0 / max(1.0, native_fps)
        for ts, mscore in motion_profile:
            scaled = min(1.0, max(0.0, mscore * motion_sensitivity))
            inst_fps = min_fps + (max_fps - min_fps) * scaled
            acc += inst_fps * dt
            if acc >= 1.0:
                selected_times.append(ts)
                acc -= 1.0

    # Ensure every detected shot (including <1s fast cuts) has a keyframe shortly after entry
    for sh in shots:
        s_start = float(sh["start_time"])
        s_dur = float(sh["duration"])
        anchor_t = min(duration - 0.02, s_start + min(0.18, s_dur * 0.35))
        anchor_t = max(0.0, anchor_t)
        if not any(abs(t - anchor_t) < 0.22 for t in selected_times):
            selected_times.append(anchor_t)

    if not selected_times:
        selected_times = [0.0]

    selected_times = sorted(set(round(t, 3) for t in selected_times))

    # Optional cap while preserving shot anchors first, then evenly thinning dense regions
    if max_frames and len(selected_times) > max_frames:
        anchors = {
            round(max(0.0, min(duration - 0.02, float(sh["start_time"]) + min(0.18, float(sh["duration"]) * 0.35))), 3)
            for sh in shots
        }
        anchor_list = sorted(a for a in anchors if a <= duration)
        if len(anchor_list) >= max_frames:
            step = len(anchor_list) / max_frames
            selected_times = [anchor_list[int(i * step)] for i in range(max_frames)]
        else:
            remaining_budget = max_frames - len(anchor_list)
            non_anchors = [t for t in selected_times if all(abs(t - a) >= 0.22 for a in anchor_list)]
            if len(non_anchors) > remaining_budget and remaining_budget > 0:
                step = len(non_anchors) / remaining_budget
                non_anchors = [non_anchors[int(i * step)] for i in range(remaining_budget)]
            selected_times = sorted(anchor_list + non_anchors[:remaining_budget])

    # 2. Extract exact JPEGs at selected timestamps via OpenCV
    cap = cv2.VideoCapture(video_path)
    frames: list[tuple[float, str]] = []
    try:
        for i, ts in enumerate(selected_times, start=1):
            frame_idx = max(0, int(round(ts * native_fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, img = cap.read()
            if not ok:
                continue
            out_path = os.path.join(out_dir, f"frame_{i:04d}.jpg")
            cv2.imwrite(out_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if os.path.exists(out_path):
                frames.append((ts, out_path))
    finally:
        cap.release()

    return frames, dynamics