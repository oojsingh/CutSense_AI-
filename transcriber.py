"""Audio transcription using faster-whisper."""

import sys

from rich.console import Console

from config import Config
from models import TranscriptSegment

if sys.platform == "win32":
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

console = Console()


def _has_audio_stream(video_path: str) -> bool:
    """Return True if the media file contains at least one audio stream."""
    try:
        import av

        with av.open(video_path) as container:
            return len(container.streams.audio) > 0
    except Exception:
        return True


def transcribe(
    video_path: str,
    model_size: str | None = None,
    language: str | None = None,
    vad_filter: bool | None = None,
    initial_prompt: str | None = None,
) -> list[TranscriptSegment]:
    """Transcribe audio from a video file. Returns list of TranscriptSegment."""
    if not _has_audio_stream(video_path):
        console.print("   🔇 No audio stream found — skipping transcription")
        return []

    from faster_whisper import WhisperModel

    cfg = Config()
    model_size = model_size or cfg.whisper_model
    language = language or cfg.language
    if vad_filter is None:
        vad_filter = cfg.whisper_vad

    console.print(f"🎤 Transcribing audio... (faster-whisper {model_size})")

    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    transcribe_kwargs: dict = {
        "beam_size": 5,
        "word_timestamps": True,
        "vad_filter": vad_filter,
    }
    if language and language.lower() != "auto":
        transcribe_kwargs["language"] = language
    if initial_prompt:
        transcribe_kwargs["initial_prompt"] = initial_prompt

    try:
        segments_gen, info = model.transcribe(video_path, **transcribe_kwargs)
    except (IndexError, ValueError, RuntimeError) as exc:
        console.print(f"   [yellow]🔇 Unable to decode audio stream ({exc}) — skipping transcription[/yellow]")
        return []

    if language and language.lower() != "auto":
        console.print(f"   Language set to: [bold]{language}[/bold]")
    else:
        prob = info.language_probability
        if prob < 0.65:
            console.print(
                f"   [yellow]⚠ Low confidence language: '{info.language}' ({prob:.0%}). "
                f"If incorrect, pass --language (e.g. --language en)[/yellow]"
            )
        else:
            console.print(f"   Detected language: {info.language} ({prob:.0%})")

    segments: list[TranscriptSegment] = []
    try:
        for seg in segments_gen:
            words = []
            if seg.words:
                words = [
                    {
                        "word": w.word,
                        "start": w.start,
                        "end": w.end,
                        "probability": w.probability,
                    }
                    for w in seg.words
                ]
            segments.append(
                TranscriptSegment(
                    start_time=seg.start,
                    end_time=seg.end,
                    text=seg.text.strip(),
                    words=words,
                )
            )
    except (IndexError, ValueError, RuntimeError) as exc:
        console.print(f"   [yellow]⚠ Partial/empty audio decode ({exc}) — kept {len(segments)} segment(s)[/yellow]")

    return segments