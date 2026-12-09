"""Merge visual descriptions + transcript into unified scenes."""

from __future__ import annotations

from pathlib import Path

from models import FrameDescription, TranscriptSegment, VideoScene
from visual_analyzer import format_timestamp


BOILERPLATE_WORDS = {
    "the", "a", "an", "in", "on", "at", "of", "and", "with", "shows", "video",
    "frame", "camera", "framing", "shot", "captures", "setting", "mood",
    "background", "foreground", "appears", "visible", "suggesting", "indicating",
    "reflecting", "outdoor", "bustling", "lively", "vibrant", "people", "crowd",
    "scene", "displaying", "giving", "view", "image", "cut", "close", "up",
    "medium", "wide", "establishing", "to", "is", "are", "by", "for", "from",
    "it", "as", "that", "this", "be", "was", "were", "into", "over", "also",
}


def _content_words(text: str) -> set[str]:
    import re
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    return words - BOILERPLATE_WORDS


def _similarity(a: str, b: str) -> float:
    """Keyword-overlap similarity between two descriptions, ignoring vision boilerplate."""
    words_a = _content_words(a)
    words_b = _content_words(b)
    if not words_a or not words_b:
        return 0.0
    overlap = len(words_a & words_b)
    return overlap / max(len(words_a), len(words_b))


def _infer_mood(description: str) -> str:
    """Infer mood from visual description keywords."""
    desc = description.lower()
    mood_keywords = {
        "bright": "bright",
        "sunny": "bright",
        "dark": "dark",
        "shadow": "dark",
        "tense": "tense",
        "dramatic": "dramatic",
        "calm": "calm",
        "peaceful": "calm",
        "energetic": "energetic",
        "fast": "energetic",
        "happy": "cheerful",
        "joyful": "cheerful",
        "sad": "somber",
        "gloomy": "somber",
    }
    for kw, mood in mood_keywords.items():
        if kw in desc:
            return mood
    return "neutral"


def build_scenes(
    frame_descriptions: list[FrameDescription],
    transcript_segments: list[TranscriptSegment],
    similarity_threshold: float = 0.42,
    source_file: str = "",
    cuts: list[dict] | None = None,
) -> list[VideoScene]:
    """Group frames into scenes (using optical cuts when provided, else keyword similarity) and attach transcript."""
    if not frame_descriptions:
        return []

    if cuts:
        scenes: list[VideoScene] = []
        for idx, shot in enumerate(cuts, start=1):
            start_time = float(shot["start_time"])
            end_time = float(shot["end_time"])
            if end_time <= start_time:
                continue

            matching_frames = [
                f for f in frame_descriptions
                if start_time - 0.05 <= f.timestamp < end_time
            ]
            if not matching_frames:
                # Pick nearest frame to shot midpoint
                mid = (start_time + end_time) / 2.0
                nearest = min(frame_descriptions, key=lambda f: abs(f.timestamp - mid))
                matching_frames = [nearest]

            # Combine distinct descriptions if motion caused multiple varied frames
            unique_descs: list[str] = []
            for f in matching_frames:
                d = f.description.strip()
                if d and not any(_similarity(d, prev) >= 0.75 for prev in unique_descs):
                    unique_descs.append(d)
            merged_desc = " ".join(unique_descs[:2]) if unique_descs else matching_frames[0].description

            dialogue_parts: list[str] = []
            for seg in transcript_segments:
                if seg.start_time < end_time and seg.end_time > start_time:
                    dialogue_parts.append(seg.text)
            dialogue = " ".join(dialogue_parts) if dialogue_parts else None
            mood = _infer_mood(merged_desc)

            scenes.append(
                VideoScene(
                    scene_id=idx,
                    source_file=source_file,
                    start_time=round(start_time, 3),
                    end_time=round(end_time, 3),
                    visual_description=merged_desc,
                    dialogue=dialogue,
                    mood=mood,
                )
            )
        if scenes:
            return scenes

    # Group consecutive similar frames into scenes
    scenes_raw: list[list[FrameDescription]] = [[frame_descriptions[0]]]
    for frame in frame_descriptions[1:]:
        last_desc = scenes_raw[-1][-1].description
        if _similarity(last_desc, frame.description) >= similarity_threshold:
            scenes_raw[-1].append(frame)
        else:
            scenes_raw.append([frame])

    # Estimate frame interval from timestamps
    frame_interval = 1.0
    if len(frame_descriptions) >= 2:
        diffs = [
            frame_descriptions[i].timestamp - frame_descriptions[i - 1].timestamp
            for i in range(1, min(10, len(frame_descriptions)))
            if frame_descriptions[i].timestamp > frame_descriptions[i - 1].timestamp
        ]
        if diffs:
            frame_interval = sum(diffs) / len(diffs)

    scenes: list[VideoScene] = []
    for idx, group in enumerate(scenes_raw, start=1):
        start_time = group[0].timestamp
        end_time = group[-1].timestamp + frame_interval  # accurate scene end based on FPS
        if source_file:
            import os
            if os.path.isfile(source_file):
                try:
                    from frame_extractor import _get_duration
                    true_dur = float(_get_duration(source_file) or 0.0)
                    if true_dur > 0:
                        end_time = min(end_time, true_dur)
                        start_time = min(start_time, max(0.0, true_dur - 0.5))
                except Exception:
                    pass

        # Merge descriptions: take the most common keywords / use the longest
        merged_desc = max((f.description for f in group), key=len)

        # Find overlapping transcript segments
        dialogue_parts: list[str] = []
        for seg in transcript_segments:
            if seg.start_time < end_time and seg.end_time > start_time:
                dialogue_parts.append(seg.text)

        dialogue = " ".join(dialogue_parts) if dialogue_parts else None
        mood = _infer_mood(merged_desc)

        scenes.append(
            VideoScene(
                scene_id=idx,
                source_file=source_file,
                start_time=start_time,
                end_time=end_time,
                visual_description=merged_desc,
                dialogue=dialogue,
                mood=mood,
            )
        )

    return scenes


def format_scenes_text(
    scenes: list[VideoScene],
    video_name: str = "",
) -> str:
    """Format a list of VideoScene objects into readable timestamped text."""
    lines: list[str] = []
    title = f"Detected Scenes & Dialogue for: {video_name}" if video_name else "Detected Scenes & Dialogue"
    lines.append("-" * max(len(title), 60))
    lines.append(title)
    lines.append("-" * max(len(title), 60))
    lines.append("")

    if not scenes:
        lines.append("(No scenes detected)")
        return "\n".join(lines)

    for s in scenes:
        start_str = format_timestamp(s.start_time)
        end_str = format_timestamp(s.end_time)
        mood_str = f" | Mood: {s.mood}" if s.mood else ""
        lines.append(f"Scene {s.scene_id} [{start_str} - {end_str}] ({s.start_time:.1f}s - {s.end_time:.1f}s){mood_str}")
        if s.source_file:
            lines.append(f"  Source: {s.source_file}")
        lines.append(f"  Visual: {s.visual_description}")
        if s.dialogue:
            lines.append(f"  Dialogue: \"{s.dialogue}\"")
        lines.append("")

    return "\n".join(lines)


def write_scenes_to_file(
    scenes: list[VideoScene],
    output_path: str | Path,
    video_name: str = "",
) -> str:
    """Write timestamped scene breakdown to a text file and return the path."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    content = format_scenes_text(scenes, video_name=video_name)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(content + "\n")
    return str(out_file.resolve())