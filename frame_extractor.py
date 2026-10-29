from __future__ import annotations

import os
import subprocess
from pathlib import Path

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