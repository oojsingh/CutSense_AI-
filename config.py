"""Configuration for the edi pipeline."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

if sys.platform == "win32":
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import requests
from rich.console import Console

console = Console()


@dataclass
class Config:
    ollama_url: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_URL", "http://localhost:11434")
    )
    vision_model: str = field(
        default_factory=lambda: os.environ.get("EDI_VISION_MODEL", "qwen2.5vl:latest")
    )
    llm_model: str = field(
        default_factory=lambda: os.environ.get("EDI_LLM_MODEL", "qwen3:latest")
    )
    whisper_model: str = field(
        default_factory=lambda: os.environ.get("EDI_WHISPER_MODEL", "small")
    )
    language: str | None = field(
        default_factory=lambda: os.environ.get("EDI_LANGUAGE", None)
    )
    whisper_vad: bool = field(
        default_factory=lambda: os.environ.get("EDI_WHISPER_VAD", "1").lower() in ("1", "true", "yes")
    )
    fps: int = field(
        default_factory=lambda: int(os.environ.get("EDI_FPS", "1"))
    )
    adaptive_fps: bool = field(
        default_factory=lambda: os.environ.get("EDI_ADAPTIVE_FPS", "1").lower() in ("1", "true", "yes")
    )
    max_iterations: int = 3
    pass_threshold: int = 80
    crossfade: float = 0.3
    temp_dir: str = field(
        default_factory=lambda: os.environ.get("EDI_TEMP_DIR", "edi_temp")
    )
    frames_dir: str = field(
        default_factory=lambda: tempfile.gettempdir()
    )
    embedding_model: str = field(
        default_factory=lambda: os.environ.get("EDI_EMBEDDING_MODEL", "nomic-embed-text:latest")
    )
    use_rag: bool = field(
        default_factory=lambda: os.environ.get("EDI_USE_RAG", "1").lower() in ("1", "true", "yes")
    )
    rag_top_k: int = field(
        default_factory=lambda: int(os.environ.get("EDI_RAG_TOP_K", "5"))
    )
    rag_distance_threshold: float = field(
        default_factory=lambda: float(os.environ.get("EDI_RAG_DISTANCE_THRESHOLD", "0.40"))
    )


def find_ffmpeg() -> str | None:
    """Return path to ffmpeg binary, or None if not found."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    # Fallback: check common winget install location
    fallback = os.path.join(
        os.environ.get("LOCALAPPDATA", ""),
        "Microsoft", "WinGet", "Packages",
    )
    if os.path.isdir(fallback):
        for entry in os.listdir(fallback):
            if entry.startswith("Gyan.FFmpeg"):
                bin_dir = os.path.join(fallback, entry)
                for sub in os.listdir(bin_dir):
                    candidate = os.path.join(bin_dir, sub, "bin", "ffmpeg.exe")
                    if os.path.isfile(candidate):
                        return candidate
    return None


def check_ffmpeg() -> bool:
    """Return True if ffmpeg is available in PATH or known install locations."""
    return find_ffmpeg() is not None


def check_ollama() -> bool:
    """Return True if Ollama is reachable."""
    try:
        resp = requests.get(f"{Config().ollama_url}/api/tags", timeout=5)
        return resp.status_code == 200
    except Exception:
        return False


def ollama_models_available() -> list[str]:
    """Return list of model names available in Ollama."""
    try:
        resp = requests.get(f"{Config().ollama_url}/api/tags", timeout=5)
        if resp.status_code != 200:
            return []
        data = resp.json()
        return [m.get("name", "") for m in data.get("models", [])]
    except Exception:
        return []


def check_dependencies(verbose: bool = True) -> bool:
    """Check FFmpeg and Ollama availability. Print status."""
    ok = True
    if verbose:
        console.print("[bold]🔍 Checking dependencies...[/bold]")
    if check_ffmpeg():
        if verbose:
            console.print("   ✅ FFmpeg found")
    else:
        if verbose:
            console.print("   ❌ FFmpeg not found in PATH")
        ok = False

    if check_ollama():
        models = ollama_models_available()
        if verbose:
            console.print(f"   ✅ Ollama running ({', '.join(models) or 'no models'})")
    else:
        if verbose:
            console.print("   ❌ Ollama not running")
        ok = False
    return ok