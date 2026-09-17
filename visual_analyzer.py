"""Visual analysis of keyframes using Ollama vision model."""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path

import requests
from rich.console import Console
from rich.progress import Progress

from config import Config
from models import FrameDescription

console = Console()

PROMPT = (
    "Describe this video frame in 1-2 concise sentences. Focus on: "
    "who/what is visible, specific action or motion taking place, "
    "camera framing (close-up, medium, wide/establishing shot), "
    "and the visual setting/mood. Reply with only the description, no extra text."
)


def format_timestamp(seconds: float, include_ms: bool = False) -> str:
    """Format seconds into HH:MM:SS (or HH:MM:SS.mmm)."""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if include_ms:
        ms = int(round((seconds - int(seconds)) * 1000))
        return f"{hrs:02d}:{mins:02d}:{secs:02d}.{ms:03d}"
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def format_frame_descriptions(
    descriptions: list[FrameDescription],
    video_name: str = "",
) -> str:
    """Format a list of FrameDescription objects into readable timestamped text."""
    lines: list[str] = []
    title = f"Timestamped Visual Descriptions for: {video_name}" if video_name else "Timestamped Visual Descriptions"
    lines.append("=" * max(len(title), 60))
    lines.append(title)
    lines.append("=" * max(len(title), 60))
    lines.append("")

    if not descriptions:
        lines.append("(No frame descriptions recorded)")
        return "\n".join(lines)

    for fd in descriptions:
        time_str = format_timestamp(fd.timestamp)
        lines.append(f"[{time_str}] ({fd.timestamp:5.1f}s): {fd.description}")

    return "\n".join(lines)


def write_descriptions_to_file(
    descriptions: list[FrameDescription],
    output_path: str | Path,
    video_name: str = "",
) -> str:
    """Write timestamped descriptions to a text file and return the absolute path."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    content = format_frame_descriptions(descriptions, video_name=video_name)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(content + "\n")
    return str(out_file.resolve())


def _encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def analyze_frames(
    frames: list[tuple[float, str]],
    model: str | None = None,
    output_file: str | Path | None = None,
    video_name: str = "",
    verbose: bool = False,
) -> list[FrameDescription]:
    """Send each frame to Ollama vision model for description and optionally write timestamped output."""
    cfg = Config()
    model = model or cfg.vision_model

    console.print(f"👁️ Analyzing frames with Ollama ({model})...")

    descriptions: list[FrameDescription] = []
    with Progress(console=console) as progress:
        task = progress.add_task("Analyzing frames", total=len(frames))
        for timestamp, path in frames:
            desc = "[analysis failed]"
            try:
                b64 = _encode_image(path)
                resp = requests.post(
                    f"{cfg.ollama_url}/api/generate",
                    json={
                        "model": model,
                        "prompt": PROMPT,
                        "images": [b64],
                        "stream": False,
                    },
                    timeout=120,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    desc = data.get("response", "").strip()
                else:
                    progress.console.print(f"   [yellow]⚠ Ollama status {resp.status_code} at {timestamp:.1f}s[/yellow]")
            except Exception as e:
                progress.console.print(f"   [red]Error on frame at {timestamp:.1f}s: {e}[/red]")

            fd = FrameDescription(timestamp=timestamp, description=desc)
            descriptions.append(fd)

            time_str = format_timestamp(timestamp)
            if verbose:
                progress.console.print(f"   [dim][{time_str}][/dim] {desc}")

            progress.advance(task)

    if output_file:
        try:
            saved_path = write_descriptions_to_file(descriptions, output_file, video_name=video_name)
            console.print(f"   📝 [green]Timestamped descriptions written to:[/green] {saved_path}")
        except Exception as e:
            console.print(f"   [red]Failed to write descriptions file {output_file}: {e}[/red]")

    return descriptions


def analyze_video(
    video_path: str,
    fps: int | None = None,
    model: str | None = None,
    output_file: str | Path | None = None,
    verbose: bool = False,
) -> list[FrameDescription]:
    """Extract frames and analyze a video file directly, writing timestamped descriptions."""
    from frame_extractor import extract_frames, cleanup_frames

    cfg = Config()
    target_fps = fps if fps is not None else cfg.fps
    video_name = os.path.basename(video_path)

    if output_file is None:
        stem = Path(video_path).stem
        output_file = Path(video_path).parent / f"{stem}_descriptions.txt"

    console.print(f"[bold]🎥 Extracting frames from {video_name} at {target_fps} fps...[/bold]")
    frames = extract_frames(video_path, fps=target_fps)
    try:
        descriptions = analyze_frames(
            frames=frames,
            model=model,
            output_file=output_file,
            video_name=video_name,
            verbose=verbose,
        )
        return descriptions
    finally:
        cleanup_frames()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze raw video footage and write timestamped descriptions.")
    parser.add_argument("video_path", help="Path to video file to analyze")
    parser.add_argument("--output", "-o", default=None, help="Path to write timestamped descriptions (.txt)")
    parser.add_argument("--fps", type=int, default=None, help="Extraction rate (default from config, e.g. 1 fps)")
    parser.add_argument("--model", "-m", default=None, help="Ollama vision model name")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print each frame description as analyzed")
    args = parser.parse_args()

    analyze_video(
        video_path=args.video_path,
        fps=args.fps,
        model=args.model,
        output_file=args.output,
        verbose=args.verbose,
    )