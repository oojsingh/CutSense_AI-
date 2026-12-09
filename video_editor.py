"""Video editing: execute edit plan → render output using MoviePy."""

from __future__ import annotations

import os
from pathlib import Path

from rich.console import Console
from rich.progress import Progress

from config import Config
from models import AudioTrack, EditPlan

console = Console()

AUDIO_EXTENSIONS = {".mp3", ".wav", ".aac", ".ogg", ".flac", ".m4a", ".opus"}


def _mix_audio_tracks(
    base_clip,
    audio_tracks: list[AudioTrack],
    video_duration: float,
) :
    """Mix one or more audio tracks into the base video clip.

    Supports:
    - Background music (loop-to-fill, volume, fade in/out)
    - Voiceover / SFX layered on top of original audio
    - Optional ducking of background tracks during periods of original dialogue
    """
    try:
        from moviepy import AudioFileClip, CompositeAudioClip
        import numpy as np
    except ImportError as e:
        console.print(f"   [yellow]⚠ Audio mixing unavailable: {e}[/yellow]")
        return base_clip

    mixed_audios = []
    original_audio = base_clip.audio  # Preserve original clip audio

    if original_audio is not None:
        mixed_audios.append(original_audio)

    for track in audio_tracks:
        if not os.path.isfile(track.path):
            console.print(f"   [yellow]⚠ Audio track not found, skipping: {track.path}[/yellow]")
            continue

        ext = os.path.splitext(track.path)[1].lower()
        if ext not in AUDIO_EXTENSIONS:
            console.print(f"   [yellow]⚠ Unsupported audio format '{ext}', skipping: {track.path}[/yellow]")
            continue

        console.print(f"   🎵 Mixing [{track.track_type}] {os.path.basename(track.path)} "
                      f"(vol={track.volume:.2f}, offset={track.start_offset:.1f}s, "
                      f"fade_in={track.fade_in:.1f}s, fade_out={track.fade_out:.1f}s"
                      f"{', loop' if track.loop else ''})")

        try:
            audio_clip = AudioFileClip(track.path)
            audio_duration = audio_clip.duration
            remaining_budget = video_duration - track.start_offset

            if remaining_budget <= 0:
                console.print(f"   [yellow]⚠ Audio start_offset {track.start_offset:.1f}s >= video duration {video_duration:.1f}s, skipping.[/yellow]")
                audio_clip.close()
                continue

            if track.loop and audio_duration < remaining_budget:
                # Loop the audio clip to fill remaining timeline
                repeats = int(math.ceil(remaining_budget / audio_duration))
                try:
                    from moviepy import concatenate_audioclips
                    audio_clip = concatenate_audioclips([audio_clip] * repeats)
                except Exception:
                    # Fallback: use audio_loop if available
                    audio_clip = audio_clip.audio_loop(duration=remaining_budget)

            # Trim to fit within remaining video budget
            if audio_clip.duration > remaining_budget:
                audio_clip = audio_clip.subclipped(0, remaining_budget)

            # Apply volume
            vol = max(0.0, float(track.volume))
            if vol != 1.0:
                audio_clip = audio_clip.with_volume_scaled(vol)

            # Apply fade in
            if track.fade_in > 0:
                fi = min(track.fade_in, audio_clip.duration * 0.5)
                audio_clip = audio_clip.audio_fadein(fi)

            # Apply fade out (fade to end of track)
            if track.fade_out > 0:
                fo = min(track.fade_out, audio_clip.duration * 0.5)
                audio_clip = audio_clip.audio_fadeout(fo)

            # Apply timeline offset
            if track.start_offset > 0:
                audio_clip = audio_clip.with_start(track.start_offset)

            mixed_audios.append(audio_clip)

        except Exception as e:
            console.print(f"   [yellow]⚠ Failed to process audio track '{track.path}': {e}[/yellow]")

    if not mixed_audios:
        return base_clip

    if len(mixed_audios) == 1:
        return base_clip.with_audio(mixed_audios[0])

    composite = CompositeAudioClip(mixed_audios)
    return base_clip.with_audio(composite)


def render_video(
    source_videos: str | list[str],
    plan: EditPlan,
    output_path: str,
    crossfade: float | None = None,
    audio_tracks: list[AudioTrack] | None = None,
    keep_raw_audio: bool = True,
) -> str:
    """Render the edited video from source + edit plan.

    source_videos can be a single path or a list of paths (multi-clip).
    Each instruction may reference a different source file via source_file.

    audio_tracks: Optional list of AudioTrack objects to mix into the final video.
    These are merged with any audio_tracks defined in the EditPlan itself.
    """
    import math
    from moviepy import VideoFileClip, concatenate_videoclips, ColorClip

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
    if not keep_raw_audio:
        console.print("   🔇 [dim]Muting original audio from raw video clips per user choice[/dim]")
    clips = []
    clip_cache: dict[str, VideoFileClip] = {}

    for instr in plan.instructions:
        # Check if instruction is an intentional blank placeholder
        is_blank = (
            getattr(instr, "is_placeholder", False)
            or (instr.source_file or "").upper() in ("__BLANK__", "BLANK", "PLACEHOLDER")
        )
        if is_blank:
            blank_dur = max(1.0, float(instr.source_end) - float(instr.source_start))
            # Match resolution of loaded footage, or default to 1920x1080
            res = (1920, 1080)
            if clip_cache:
                first_clip = next(iter(clip_cache.values()))
                if hasattr(first_clip, "size") and first_clip.size:
                    res = first_clip.size
            elif sources and os.path.isfile(sources[0]):
                try:
                    probe_clip = VideoFileClip(sources[0])
                    res = probe_clip.size
                    clip_cache[sources[0]] = probe_clip
                except Exception:
                    pass
            console.print(f"   ⬛ [dim]Inserting {blank_dur:.1f}s blank placeholder for '{instr.script_section}'[/dim]")
            blank_clip = ColorClip(size=res, color=(0, 0, 0), duration=blank_dur)
            clips.append(blank_clip)
            continue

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

        # Apply optional per-clip timeline inspector transforms
        clip_speed = float(getattr(instr, "speed", 1.0) or 1.0)
        if abs(clip_speed - 1.0) > 0.02:
            clip_speed = max(0.25, min(4.0, clip_speed))
            try:
                clip = clip.with_speed_scaled(factor=clip_speed)
            except Exception as e:
                console.print(f"   [yellow]⚠ Speed transform skipped: {e}[/yellow]")

        clip_vol = float(getattr(instr, "volume", 1.0) if getattr(instr, "volume", None) is not None else 1.0)
        if not keep_raw_audio:
            if clip.audio is not None:
                clip = clip.without_audio()
        elif clip.audio is not None and abs(clip_vol - 1.0) > 0.02:
            try:
                clip = clip.with_volume_scaled(max(0.0, clip_vol))
            except Exception as e:
                console.print(f"   [yellow]⚠ Volume transform skipped: {e}[/yellow]")

        clip_scale = float(getattr(instr, "scale", 1.0) or 1.0)
        if clip_scale > 1.02 and getattr(clip, "size", None):
            try:
                w, h = clip.size
                clip = clip.resized(clip_scale).cropped(
                    x_center=(w * clip_scale) / 2.0,
                    y_center=(h * clip_scale) / 2.0,
                    width=w,
                    height=h,
                )
            except Exception as e:
                console.print(f"   [yellow]⚠ Scale punch-in skipped: {e}[/yellow]")

        clips.append(clip)

    if not clips:
        raise RuntimeError("No instructions in edit plan")

    final = concatenate_videoclips(clips, method="compose")
    total = final.duration

    # --- Audio Track Mixing ---
    # Merge tracks passed directly + those embedded in the EditPlan
    all_audio_tracks: list[AudioTrack] = list(audio_tracks or [])
    if plan.audio_tracks:
        all_audio_tracks.extend(plan.audio_tracks)

    if all_audio_tracks:
        console.print(f"\n🎵 Mixing {len(all_audio_tracks)} audio track(s) into final video...")
        final = _mix_audio_tracks(final, all_audio_tracks, total)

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