"""Video editing: execute edit plan → render output using MoviePy."""

from __future__ import annotations

import os
from pathlib import Path

from rich.console import Console
from rich.progress import Progress

from config import Config
from models import EditPlan

console = Console()


def render_video(
    source_videos: str | list[str],
    plan: EditPlan,
    output_path: str,
    crossfade: float | None = None,
) -> str:
    """Render the edited video from source + edit plan.

    source_videos can be a single path or a list of paths (multi-clip).
    Each instruction may reference a different source file via source_file.
    """
    from moviepy import VideoFileClip, concatenate_videoclips

    cfg = Config()
    crossfade = crossfade if crossfade is not None else cfg.crossfade

    # Normalize to a lookup dict: basename → full path
    raw_inputs = source_videos if isinstance(source_videos, list) else [source_videos]
    expanded_sources = []
    for s in raw_inputs:
        if os.path.isdir(s):
            for entry in sorted(os.listdir(s)):
                full = os.path.join(s, entry)
                if os.path.isfile(full):
                    expanded_sources.append(full)
        else:
            expanded_sources.append(s)
    sources = expanded_sources

    import re

    def _clean_str(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", os.path.basename(s).lower())

    def _resolve_source_file(key: str, available_sources: list[str]) -> str:
        if not key and available_sources:
            return available_sources[0]
        # 1. Direct or basename match
        for s in available_sources:
            if key == s or key == os.path.basename(s):
                return s
        # 2. Alphanumeric match (ignores spaces, underscores, case, slashes)
        k_clean = _clean_str(key)
        for s in available_sources:
            if _clean_str(s) == k_clean:
                return s
        # 3. Stem match (without extension)
        k_stem = _clean_str(os.path.splitext(key)[0])
        for s in available_sources:
            if _clean_str(os.path.splitext(s)[0]) == k_stem:
                return s
        # 4. Substring / partial match
        for s in available_sources:
            s_clean = _clean_str(s)
            if k_stem and (k_stem in s_clean or s_clean in k_stem):
                return s
        raise KeyError(
            f"Could not resolve source_file '{key}'. Available: {available_sources}"
        )

    console.print("✂️ Rendering...")
    clips = []
    clip_cache: dict[str, VideoFileClip] = {}

    for instr in plan.instructions:
        src_path = _resolve_source_file(instr.source_file, sources)

        if src_path not in clip_cache:
            clip_cache[src_path] = VideoFileClip(src_path)

        total_dur = clip_cache[src_path].duration
        # Clamp start and end times safely within the clip's physical duration
        start_t = max(0.0, min(float(instr.source_start), max(0.0, total_dur - 0.5)))
        end_t = max(start_t + 0.5, min(float(instr.source_end), total_dur))

        clip = clip_cache[src_path].subclipped(
            start_time=start_t,
            end_time=end_t,
        )
        clips.append(clip)

    if not clips:
        raise RuntimeError("No instructions in edit plan")

    final = concatenate_videoclips(clips, method="compose")
    total = final.duration

    with Progress(console=console) as progress:
        task = progress.add_task("Rendering", total=100)
        final.write_videofile(
            output_path,
            codec="libx264",
            audio_codec="aac",
            fps=30,
            logger=None,
            threads=4,
        )
        progress.update(task, completed=100)

    # Cleanup
    for clip in clip_cache.values():
        try:
            clip.close()
        except Exception:
            pass
    for clip in clips:
        try:
            clip.close()
        except Exception:
            pass

    console.print(f"   ✅ Saved to {output_path} ({total:.0f}s)")
    return output_path