"""Main CLI entry point and closed-loop orchestrator."""

from __future__ import annotations

import argparse
import json
import os
import sys

if sys.platform == "win32":
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from rich.console import Console

from config import check_dependencies, Config
from frame_extractor import extract_frames, cleanup_frames
from models import AudioTrack, FrameDescription, VideoScene, VideoStyle
from transcriber import transcribe
from visual_analyzer import analyze_frames, format_timestamp
from scene_builder import build_scenes, format_scenes_text
from ai_planner import plan_edit
from video_editor import render_video, AUDIO_EXTENSIONS
from reviewer import review_video
from style_analyzer import analyze_video_style

console = Console()


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv", ".m4v", ".ts"}


def read_script_input(script: str) -> str:
    """If script is a path to a .txt file, read it; otherwise return as-is."""
    if os.path.isfile(script):
        with open(script, "r", encoding="utf-8") as f:
            return f.read().strip()
    return script


def expand_video_inputs(paths: str | list[str]) -> list[str]:
    """Expand paths: directories → all video files inside; files → as-is."""
    if isinstance(paths, str):
        paths = [paths]

    result: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            for entry in sorted(os.listdir(p)):
                full = os.path.join(p, entry)
                if os.path.isfile(full) and os.path.splitext(entry)[1].lower() in VIDEO_EXTENSIONS:
                    result.append(full)
        elif os.path.isfile(p):
            result.append(p)
        else:
            console.print(f"[yellow]⚠ Skipping non-existent path: {p}[/yellow]")
    return result


def _write_combined_clip_description(
    output_path: str,
    video_name: str,
    video_path: str,
    frame_descs: list[FrameDescription],
    scenes: list[VideoScene],
) -> None:
    """Write comprehensive timestamped descriptions (frames + scenes + dialogue) for a clip."""
    try:
        lines: list[str] = []
        header = f"=== TIMESTAMPED VIDEO ANALYSIS: {video_name} ==="
        lines.append("=" * max(len(header), 60))
        lines.append(header)
        lines.append(f"Source file: {video_path}")
        lines.append("=" * max(len(header), 60))
        lines.append("")

        if frame_descs:
            lines.append("--- 1. FRAME-BY-FRAME VISUAL DESCRIPTIONS ---")
            for fd in frame_descs:
                t_str = format_timestamp(fd.timestamp)
                lines.append(f"[{t_str}] ({fd.timestamp:5.1f}s): {fd.description}")
            lines.append("")

        if scenes:
            lines.append("--- 2. DETECTED SCENES & DIALOGUE BREAKDOWN ---")
            for s in scenes:
                start_str = format_timestamp(s.start_time)
                end_str = format_timestamp(s.end_time)
                mood_str = f" | Mood: {s.mood}" if s.mood else ""
                lines.append(f"Scene {s.scene_id} [{start_str} - {end_str}] ({s.start_time:.1f}s - {s.end_time:.1f}s){mood_str}")
                lines.append(f"  Visual: {s.visual_description}")
                if s.dialogue:
                    lines.append(f"  Dialogue: \"{s.dialogue}\"")
                lines.append("")

        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except Exception as e:
        console.print(f"   [yellow]⚠ Could not write clip description to {output_path}: {e}[/yellow]")


def _write_consolidated_descriptions(
    output_path: str,
    all_clip_data: list[tuple[str, str, list[FrameDescription], list[VideoScene]]],
) -> None:
    """Write combined timestamped descriptions for all videos processed."""
    try:
        lines: list[str] = []
        header = "=== CONSOLIDATED RAW VIDEO FOOTAGE DESCRIPTIONS ==="
        lines.append("=" * max(len(header), 60))
        lines.append(header)
        lines.append(f"Total video clips analyzed: {len(all_clip_data)}")
        lines.append("=" * max(len(header), 60))
        lines.append("")

        for clip_name, clip_path, frame_descs, scenes in all_clip_data:
            lines.append("#" * 80)
            lines.append(f"VIDEO: {clip_name}")
            lines.append(f"Path:  {clip_path}")
            lines.append("#" * 80)
            lines.append("")

            if frame_descs:
                lines.append("--- Frame-by-Frame Timestamps ---")
                for fd in frame_descs:
                    t_str = format_timestamp(fd.timestamp)
                    lines.append(f"[{t_str}] ({fd.timestamp:5.1f}s): {fd.description}")
                lines.append("")

            if scenes:
                lines.append("--- Detected Scenes & Dialogue ---")
                for s in scenes:
                    start_str = format_timestamp(s.start_time)
                    end_str = format_timestamp(s.end_time)
                    mood_str = f" | Mood: {s.mood}" if s.mood else ""
                    lines.append(f"Scene {s.scene_id} [{start_str} - {end_str}] ({s.start_time:.1f}s - {s.end_time:.1f}s){mood_str}")
                    lines.append(f"  Visual: {s.visual_description}")
                    if s.dialogue:
                        lines.append(f"  Dialogue: \"{s.dialogue}\"")
                    lines.append("")
            lines.append("")

        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except Exception as e:
        console.print(f"[yellow]⚠ Could not write consolidated descriptions to {output_path}: {e}[/yellow]")


def run_pipeline(
    video_paths: str | list[str],
    script: str,
    output_path: str = "output.mp4",
    descriptions_file: str | None = "video_descriptions.txt",
    vision_model: str | None = None,
    llm_model: str | None = None,
    whisper_model: str | None = None,
    language: str | None = None,
    max_iterations: int = 3,
    threshold: int = 80,
    fps: int | None = None,
    no_cache: bool = False,
    no_loop: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
    use_rag: bool | None = None,
    on_missing: str = "ask",
    style_video: str | None = None,
    style_profile: str | None = None,
    audio_tracks: list[AudioTrack] | None = None,
) -> int:
    """Run the full edi pipeline. Returns exit code."""
    cfg = Config()
    if use_rag is not None:
        cfg.use_rag = use_rag
    if vision_model:
        cfg.vision_model = vision_model
    if llm_model:
        cfg.llm_model = llm_model
    if whisper_model:
        cfg.whisper_model = whisper_model
    if language:
        cfg.language = language
    if fps is not None:
        cfg.fps = fps
    cfg.max_iterations = max_iterations
    cfg.pass_threshold = threshold

    # Normalize to list
    if isinstance(video_paths, str):
        video_paths = [video_paths]

    script_text = read_script_input(script)

    # Step 1: Process each clip — extract frames, transcribe, analyze, build scenes
    all_scenes: list = []
    all_clip_data: list[tuple[str, str, list[FrameDescription], list[VideoScene]]] = []
    scene_id_counter = 1

    cache_dir = os.path.join(cfg.temp_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)

    for clip_idx, clip_path in enumerate(video_paths):
        clip_name = os.path.basename(clip_path)
        clip_stem = os.path.splitext(clip_name)[0]
        console.print(f"\n[bold]🎞️ Processing clip {clip_idx + 1}/{len(video_paths)}: {clip_name}[/bold]")

        clip_dir = os.path.dirname(clip_path) or "."
        clip_desc_file = os.path.join(clip_dir, f"{clip_stem}_descriptions.txt")

        clip_mtime = os.path.getmtime(clip_path) if os.path.exists(clip_path) else 0
        cache_filename = f"{clip_stem}_{cfg.fps}fps_{cfg.vision_model.replace(':', '_')}.json"
        cache_file = os.path.join(cache_dir, cache_filename)

        if not no_cache and os.path.isfile(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    cached_data = json.load(f)
                if cached_data.get("mtime") == clip_mtime:
                    cached_frame_descs = [
                        FrameDescription(**fd)
                        for fd in cached_data.get("frame_descriptions", [])
                    ]
                    if cached_frame_descs:
                        console.print("   ⚡ [green]Loaded analyzed frames from cache (building fine-grained scenes)[/green]")
                        transcript = transcribe(clip_path, model_size=cfg.whisper_model, language=cfg.language)
                        clip_scenes = build_scenes(cached_frame_descs, transcript, source_file=clip_path)
                        # Save updated fine-grained scenes to cache
                        try:
                            with open(cache_file, "w", encoding="utf-8") as f:
                                json.dump({
                                    "mtime": clip_mtime,
                                    "frame_descriptions": [fd.model_dump() for fd in cached_frame_descs],
                                    "scenes": [s.model_dump() for s in clip_scenes],
                                }, f, indent=2)
                        except Exception:
                            pass
                    else:
                        console.print("   ⚡ [green]Loaded analyzed scenes from cache[/green]")
                        clip_scenes = [VideoScene(**s) for s in cached_data.get("scenes", [])]

                    for s in clip_scenes:
                        s.source_file = clip_path
                        s.scene_id = scene_id_counter
                        scene_id_counter += 1
                    all_scenes.extend(clip_scenes)
                    all_clip_data.append((clip_name, clip_path, cached_frame_descs, clip_scenes))

                    _write_combined_clip_description(
                        output_path=clip_desc_file,
                        video_name=clip_name,
                        video_path=clip_path,
                        frame_descs=cached_frame_descs,
                        scenes=clip_scenes,
                    )
                    console.print(f"   📝 [green]Timestamped descriptions verified at {clip_desc_file}[/green]")
                    continue
            except Exception:
                pass

        console.print("   Extracting frames...")
        frames = extract_frames(clip_path, fps=cfg.fps)
        console.print(f"   {len(frames)} frames at {cfg.fps}fps")

        console.print("   Transcribing audio...")
        transcript = transcribe(clip_path, model_size=cfg.whisper_model, language=cfg.language)
        console.print(f"   {len(transcript)} segments")

        console.print("   Analyzing frames with Ollama...")
        frame_descs = analyze_frames(
            frames,
            model=cfg.vision_model,
            output_file=clip_desc_file,
            video_name=clip_name,
            verbose=verbose,
        )
        cleanup_frames()

        console.print("   Building scenes...")
        clip_scenes = build_scenes(frame_descs, transcript, source_file=clip_path)

        # Update clip description file with scenes and dialogue
        _write_combined_clip_description(
            output_path=clip_desc_file,
            video_name=clip_name,
            video_path=clip_path,
            frame_descs=frame_descs,
            scenes=clip_scenes,
        )
        console.print(f"   📝 [green]Timestamped descriptions saved to {clip_desc_file}[/green]")

        # Save to cache
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump({
                    "mtime": clip_mtime,
                    "frame_descriptions": [fd.model_dump() for fd in frame_descs],
                    "scenes": [s.model_dump() for s in clip_scenes]
                }, f, indent=2)
        except Exception:
            pass

        # Re-number scenes globally
        for s in clip_scenes:
            s.scene_id = scene_id_counter
            scene_id_counter += 1
        all_scenes.extend(clip_scenes)
        all_clip_data.append((clip_name, clip_path, frame_descs, clip_scenes))
        console.print(f"   {len(clip_scenes)} scenes from this clip")

    # Write consolidated description file if requested
    if descriptions_file and all_clip_data:
        _write_consolidated_descriptions(descriptions_file, all_clip_data)
        console.print(f"\n[bold green]📝 All timestamped video descriptions saved to: {descriptions_file}[/bold green]")

    console.print(f"\n[bold]🧩 Total: {len(all_scenes)} scenes across {len(video_paths)} clips[/bold]")

    if dry_run:
        console.print("\n[bold]✅ Dry run complete. No render.[/bold]")
        return 0

    # Step 3.5: Video RAG Indexing
    vector_store = None
    if cfg.use_rag:
        try:
            from vector_store import FootageVectorStore
            console.print("\n[bold cyan]🧠 Video RAG Enabled: Indexing footage scenes into Vector Store...[/bold cyan]")
            vector_store = FootageVectorStore()
            vector_store.index_scenes(all_scenes)
        except Exception as e:
            console.print(f"   [yellow]⚠ Video RAG indexing warning ({e}), proceeding without RAG index[/yellow]")
            vector_store = None

    # Step 3.6: Early Script Coverage Check & Missing Footage Resolution
    blank_beats: set[str] = set()
    skip_beats: set[str] = set()

    if vector_store:
        try:
            from ai_planner import _extract_script_beats
            beats = _extract_script_beats(script_text)
            coverage = vector_store.audit_coverage(beats, distance_threshold=0.50)
            missing = [c for c in coverage if not c["has_match"]]

            if missing:
                console.print(f"\n[bold yellow]⚠️  EARLY COVERAGE CHECK: {len(missing)} script scene(s) have no matching raw footage![/bold yellow]")
                for item in missing:
                    dist_str = f"distance {item['distance']:.2f} > 0.50" if item["best_match"] else "no footage in library"
                    console.print(f"   • [bold red]{item['beat_title']}[/bold red] ({dist_str})")

                mode = on_missing
                if mode == "ask":
                    if sys.stdin and hasattr(sys.stdin, "isatty") and sys.stdin.isatty():
                        console.print("\n[bold cyan]How would you like to handle these missing scenes?[/bold cyan]")
                        console.print("  [1] Leave missing sections as BLANK black-screen placeholders (Recommended)")
                        console.print("  [2] Provide path to additional footage file(s)")
                        console.print("  [3] Skip/omit missing scenes from the final video")
                        console.print("  [4] Use closest available footage anyway")
                        try:
                            choice = input("Enter choice [1/2/3/4] (default 1): ").strip()
                        except (EOFError, KeyboardInterrupt):
                            choice = "1"

                        if choice == "2":
                            try:
                                add_input = input("Enter path to additional video file(s) or directory: ").strip()
                                if add_input:
                                    extra_paths = expand_video_inputs(add_input.split())
                                    if extra_paths:
                                        video_paths.extend(extra_paths)
                                        console.print(f"   Ingesting {len(extra_paths)} additional clip(s)...")
                                        # Process additional clips
                                        for extra_path in extra_paths:
                                            ex_name = os.path.basename(extra_path)
                                            ex_frames = extract_frames(extra_path, fps=cfg.fps)
                                            ex_trans = transcribe(extra_path, model_size=cfg.whisper_model, language=cfg.language)
                                            ex_descs = analyze_frames(ex_frames, model=cfg.vision_model, video_name=ex_name)
                                            cleanup_frames()
                                            ex_scenes = build_scenes(ex_descs, ex_trans, source_file=extra_path)
                                            for es in ex_scenes:
                                                es.scene_id = scene_id_counter
                                                scene_id_counter += 1
                                            all_scenes.extend(ex_scenes)
                                        vector_store.index_scenes(all_scenes)
                                        console.print(f"   ✨ Added and indexed {len(extra_paths)} new clips!")
                            except Exception as ex_err:
                                console.print(f"   [yellow]⚠ Ingestion error: {ex_err}, defaulting to blank[/yellow]")
                                mode = "blank"
                        elif choice == "3":
                            mode = "skip"
                        elif choice == "4":
                            mode = "closest"
                        else:
                            mode = "blank"
                    else:
                        mode = "blank"

                if mode == "blank":
                    console.print("   ⬛ [bold]Leaving unmatched scene(s) as blank black-screen placeholders in timeline[/bold]")
                    blank_beats = {m["beat_title"] for m in missing}
                elif mode == "skip":
                    console.print("   ⏭️ [bold]Omitting unmatched scene(s) from the edit plan[/bold]")
                    skip_beats = {m["beat_title"] for m in missing}
                elif mode == "closest":
                    console.print("   ℹ️ [bold]Using closest available footage for all sections[/bold]")
        except Exception as e:
            console.print(f"   [yellow]⚠ Early coverage check warning: {e}[/yellow]")

    # Step 3.7: Reference Style Profile Resolution (Editing Rhythm & Storytelling Conditioning)
    active_style: VideoStyle | None = None
    if style_profile and os.path.isfile(style_profile):
        try:
            active_style = VideoStyle.load_json(style_profile)
            console.print(f"\n[bold magenta]🎨 Loaded Reference Style Profile from: {style_profile}[/bold magenta]")
        except Exception as e:
            console.print(f"   [yellow]⚠ Failed to load style profile ({e}), proceeding without style conditioning[/yellow]")
    elif style_video and os.path.isfile(style_video):
        try:
            console.print(f"\n[bold magenta]🎨 Analyzing Reference Video Style from: {style_video}[/bold magenta]")
            active_style = analyze_video_style(
                video_path=style_video,
                fps=cfg.fps,
                vision_model=cfg.vision_model,
                llm_model=cfg.llm_model,
                whisper_model=cfg.whisper_model,
                language=cfg.language,
                no_cache=no_cache,
                verbose=verbose,
            )
        except Exception as e:
            console.print(f"   [yellow]⚠ Reference style analysis warning ({e}), proceeding without style conditioning[/yellow]")

    # Step 4-6: Closed loop
    feedback: str | None = None
    iteration = 0
    final_result = None

    while iteration < cfg.max_iterations:
        iteration += 1
        plan = plan_edit(
            all_scenes,
            script_text,
            feedback=feedback,
            iteration=iteration,
            model=cfg.llm_model,
            vector_store=vector_store,
            blank_beats=blank_beats,
            skip_beats=skip_beats,
            style=active_style,
        )

        output = output_path if iteration == 1 else f"output_iter{iteration}.mp4"
        render_video(video_paths, plan, output, crossfade=cfg.crossfade, audio_tracks=audio_tracks)

        if no_loop:
            console.print(f"\n[bold]🎬 Done! Saved to {output}[/bold]")
            return 0

        result = review_video(
            output,
            script_text,
            iteration,
            model=cfg.vision_model,
            blank_beats=blank_beats,
            style=active_style,
        )
        final_result = result

        if result.passed:
            console.print(f"\n[bold]🎬 Done! Saved to {output} ({iteration} iteration(s))[/bold]")
            return 0

        # Prepare feedback for next iteration
        feedback = result.feedback_summary
        if result.issues:
            feedback += "\nIssues to fix:\n" + "\n".join(
                f"- [{i.severity.upper()}] ({i.issue_type}) on {i.affected_script_section}: {i.description} → Suggestion: {i.suggestion}"
                for i in result.issues
            )
        console.print("   🔄 Refining edit plan with review feedback...")

    if final_result:
        console.print(
            f"\n[bold]⚠️  Reached max iterations ({cfg.max_iterations}). "
            f"Final score: {final_result.score}/100[/bold]"
        )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="edi — AI Video Editing Agent (100% local / free)",
    )
    parser.add_argument("video_paths", nargs="+", help="Path(s) to raw video file(s)")
    parser.add_argument(
        "script",
        help="Script text, OR path to a .txt file",
    )
    parser.add_argument("--output", "-o", default="output.mp4", help="Output path (default: output.mp4)")
    parser.add_argument(
        "--descriptions-file",
        default="video_descriptions.txt",
        help="Path to write consolidated timestamped video descriptions (default: video_descriptions.txt)",
    )
    parser.add_argument(
        "--no-descriptions-file",
        action="store_true",
        help="Disable writing consolidated video descriptions file",
    )
    parser.add_argument("--vision-model", default=None, help="Ollama vision model (default: qwen2.5vl)")
    parser.add_argument("--llm-model", default=None, help="Ollama text model (default: qwen3)")
    parser.add_argument("--whisper-model", default=None, help="Whisper size: tiny/base/small (default: small)")
    parser.add_argument(
        "--language", "-l",
        default=None,
        help="Spoken language code (e.g. 'en', 'hi', 'mr'). Default: auto-detect with VAD filter",
    )
    parser.add_argument("--max-iterations", type=int, default=3, help="Max review loops (default: 3)")
    parser.add_argument("--threshold", type=int, default=80, help="Min score to pass (default: 80)")
    parser.add_argument("--fps", type=int, default=None, help="Frame extraction rate (default: 1)")
    parser.add_argument("--no-cache", action="store_true", help="Force re-analyzing clips even if cached")
    parser.add_argument("--no-loop", action="store_true", help="Skip review loop, render once")
    parser.add_argument(
        "--rag",
        dest="use_rag",
        action="store_true",
        default=True,
        help="Enable Video RAG semantic search across footage scenes (default: enabled)",
    )
    parser.add_argument(
        "--no-rag",
        dest="use_rag",
        action="store_false",
        help="Disable Video RAG",
    )
    parser.add_argument(
        "--on-missing",
        choices=["ask", "blank", "skip", "closest"],
        default="ask",
        help="Action when script scenes lack matching raw footage: ask (prompt), blank (leave black screen), skip, closest (default: ask)",
    )
    parser.add_argument(
        "--style-video",
        default=None,
        help="Path to a reference video to analyze and emulate its editing rhythm & storytelling style",
    )
    parser.add_argument(
        "--style-profile",
        default=None,
        help="Path to an existing JSON style profile (from style_analyzer.py) to emulate",
    )
    parser.add_argument("--dry-run", action="store_true", help="Analyze + plan only, no render")
    parser.add_argument("--verbose", "-v", action="store_true", help="Detailed output")
    # Audio track arguments
    parser.add_argument(
        "--music",
        dest="music_track",
        default=None,
        help="Path to background music file (.mp3/.wav/.aac) to mix into the final video",
    )
    parser.add_argument(
        "--music-volume",
        type=float,
        default=0.15,
        help="Background music volume (0.0 silent to 1.0 full, default: 0.15)",
    )
    parser.add_argument(
        "--music-fade-in",
        type=float,
        default=2.0,
        help="Background music fade-in duration in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--music-fade-out",
        type=float,
        default=3.0,
        help="Background music fade-out duration in seconds (default: 3.0)",
    )
    parser.add_argument(
        "--music-loop",
        action="store_true",
        default=True,
        help="Loop background music to fill the full video duration (default: True)",
    )
    parser.add_argument(
        "--audio",
        dest="extra_audio",
        nargs="*",
        default=[],
        metavar="PATH:TYPE:VOL",
        help=(
            "Additional audio track(s) in format PATH:TYPE:VOLUME e.g. "
            "'voiceover.mp3:voiceover:1.0' or 'sfx.wav:sfx:0.5' (can repeat)"
        ),
    )

    args = parser.parse_args()

    if not check_dependencies():
        console.print("[red]❌ Dependencies missing. Install FFmpeg and start Ollama.[/red]")
        sys.exit(1)

    video_paths = expand_video_inputs(args.video_paths)
    if not video_paths:
        console.print("[red]❌ No valid video files found.[/red]")
        sys.exit(1)

    descriptions_file = None if args.no_descriptions_file else args.descriptions_file

    # Build audio track list from CLI args
    from models import AudioTrack
    cli_audio_tracks: list[AudioTrack] = []

    if args.music_track:
        if not os.path.isfile(args.music_track):
            console.print(f"[red]❌ Music file not found: {args.music_track}[/red]")
            sys.exit(1)
        cli_audio_tracks.append(AudioTrack(
            path=args.music_track,
            track_type="background",
            volume=args.music_volume,
            fade_in=args.music_fade_in,
            fade_out=args.music_fade_out,
            loop=args.music_loop,
        ))
        console.print(f"🎵 Background music: {args.music_track} (vol={args.music_volume:.2f})")

    for entry in (args.extra_audio or []):
        parts = entry.split(":")
        path = parts[0]
        track_type = parts[1] if len(parts) > 1 else "voiceover"
        vol = float(parts[2]) if len(parts) > 2 else 1.0
        if not os.path.isfile(path):
            console.print(f"[yellow]⚠ Audio track file not found, skipping: {path}[/yellow]")
            continue
        cli_audio_tracks.append(AudioTrack(
            path=path,
            track_type=track_type,
            volume=vol,
        ))
        console.print(f"🎵 Extra audio [{track_type}]: {path} (vol={vol:.2f})")

    exit_code = run_pipeline(
        video_paths=video_paths,
        script=args.script,
        output_path=args.output,
        descriptions_file=descriptions_file,
        vision_model=args.vision_model,
        llm_model=args.llm_model,
        whisper_model=args.whisper_model,
        language=args.language,
        max_iterations=args.max_iterations,
        threshold=args.threshold,
        fps=args.fps,
        no_cache=args.no_cache,
        no_loop=args.no_loop,
        dry_run=args.dry_run,
        verbose=args.verbose,
        use_rag=args.use_rag,
        on_missing=args.on_missing,
        style_video=args.style_video,
        style_profile=args.style_profile,
        audio_tracks=cli_audio_tracks or None,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()