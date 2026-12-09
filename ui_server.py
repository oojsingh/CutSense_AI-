"""CutSense AI Web Studio UI & Local Copilot API Server.

Launch with:
    python ui_server.py
    python ui_server.py --port 8000 --no-browser
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import sys
import threading
import time
import uuid
import webbrowser
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from config import Config, check_ffmpeg, check_ollama, ollama_models_available
from frame_extractor import detect_cuts_and_transitions
from main import VIDEO_EXTENSIONS, build_end_video_script, expand_video_inputs, run_pipeline
from models import AudioTrack, EditInstruction, EditPlan, VideoScene, VideoStyle
from style_analyzer import analyze_video_style
from video_editor import AUDIO_EXTENSIONS, render_video

WORKSPACE_ROOT = Path(__file__).resolve().parent
STATIC_DIR = WORKSPACE_ROOT / "ui_static"
UPLOADS_DIR = WORKSPACE_ROOT / "edi_temp" / "uploads"
STYLES_DIR = WORKSPACE_ROOT / "edi_temp" / "styles"
SCRIPTS_DIR = WORKSPACE_ROOT / "edi_temp" / "ui_scripts"
TIMELINE_PLANS_DIR = WORKSPACE_ROOT / "edi_temp" / "timeline_plans"

IGNORED_DIRS = {".git", "venv", ".venv", "__pycache__", ".kilo", "node_modules", ".pytest_cache"}


# ---------------------------------------------------------------------------
# Thread-safe stdout/stderr router for per-job live logs
# ---------------------------------------------------------------------------

class _ThreadLogRouter(io.TextIOBase):
    """Routes stdout/stderr writes from registered worker threads into job log buffers."""

    def __init__(self, original_stream: Any) -> None:
        self._original = original_stream
        self._lock = threading.Lock()
        self._thread_buffers: dict[int, list[str]] = {}
        self._partials: dict[int, str] = {}

    def register(self, tid: int, log_list: list[str]) -> None:
        with self._lock:
            self._thread_buffers[tid] = log_list
            self._partials[tid] = ""

    def unregister(self, tid: int) -> None:
        with self._lock:
            rem = self._partials.pop(tid, "")
            buf = self._thread_buffers.pop(tid, None)
            if rem and buf is not None:
                buf.append(rem)

    def write(self, s: str) -> int:
        if not s:
            return 0
        tid = threading.get_ident()
        buf = self._thread_buffers.get(tid)
        if buf is not None:
            with self._lock:
                # Strip ANSI escape sequences for clean browser display
                clean = re.sub(r"\x1b\[[0-9;]*[mGKHF]", "", s)
                text = self._partials.get(tid, "") + clean
                lines = text.splitlines(keepends=True)
                new_partial = ""
                for ln in lines:
                    if ln.endswith(("\n", "\r")):
                        stripped = ln.rstrip("\r\n")
                        if stripped:
                            buf.append(stripped)
                    else:
                        new_partial = ln
                self._partials[tid] = new_partial
        return self._original.write(s)

    def flush(self) -> None:
        self._original.flush()

    def isatty(self) -> bool:
        return False

    @property
    def encoding(self) -> str:
        return getattr(self._original, "encoding", "utf-8")


_STDOUT_ROUTER = _ThreadLogRouter(sys.stdout)
_STDERR_ROUTER = _ThreadLogRouter(sys.stderr)
_ROUTERS_INSTALLED = False
_ROUTER_LOCK = threading.Lock()


def _ensure_routers_installed() -> None:
    global _ROUTERS_INSTALLED
    with _ROUTER_LOCK:
        if not _ROUTERS_INSTALLED:
            sys.stdout = _STDOUT_ROUTER  # type: ignore[assignment]
            sys.stderr = _STDERR_ROUTER  # type: ignore[assignment]
            _ROUTERS_INSTALLED = True


# ---------------------------------------------------------------------------
# In-memory background job registry
# ---------------------------------------------------------------------------

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def _create_job(job_type: str) -> str:
    job_id = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "type": job_type,
            "status": "queued",
            "stage": "queued",
            "created_at": time.time(),
            "finished_at": None,
            "logs": [],
            "events": [],
            "auto_script": None,
            "end_script": None,
            "plan": None,
            "reviews": [],
            "output_path": None,
            "result": None,
            "error": None,
        }
    return job_id


def _update_job(job_id: str, **kwargs: Any) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job:
            job.update(kwargs)


def _append_event(job_id: str, event: str, payload: dict[str, Any]) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return
        job["events"].append({"event": event, "payload": payload, "ts": time.time()})
        if event == "stage":
            job["stage"] = payload.get("stage", job["stage"])
        elif event == "auto_script":
            job["auto_script"] = payload.get("script_text")
        elif event == "end_script":
            job["end_script"] = payload.get("end_script")
        elif event == "plan_ready":
            job["plan"] = payload.get("plan")
            if payload.get("end_script"):
                job["end_script"] = payload.get("end_script")
        elif event == "rendered":
            job["output_path"] = payload.get("output_path")
        elif event == "review_result":
            job["reviews"].append(payload)
            if payload.get("output_path"):
                job["output_path"] = payload.get("output_path")
        elif event == "done":
            if payload.get("output_path"):
                job["output_path"] = payload.get("output_path")


# ---------------------------------------------------------------------------
# Path safety helpers
# ---------------------------------------------------------------------------

def _resolve_workspace_path(raw_path: str) -> Path:
    """Resolve a relative or absolute path and verify it stays inside WORKSPACE_ROOT."""
    if not raw_path:
        raise HTTPException(status_code=400, detail="Empty path")
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = WORKSPACE_ROOT / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(WORKSPACE_ROOT)
    except ValueError:
        raise HTTPException(status_code=403, detail="Access outside workspace directory is not allowed")
    return resolved


def _rel_path(path: Path) -> str:
    return path.resolve().relative_to(WORKSPACE_ROOT).as_posix()


# ---------------------------------------------------------------------------
# Pydantic request schemas
# ---------------------------------------------------------------------------

class EditJobRequest(BaseModel):
    video_paths: list[str] = Field(..., min_length=1)
    script_text: str = ""
    auto_beat: bool = False
    target_duration: float | None = None
    vibe: str | None = None
    output_path: str = "output_ui.mp4"
    vision_model: str | None = None
    llm_model: str | None = None
    whisper_model: str | None = None
    language: str | None = None
    fps: int | None = None
    adaptive_fps: bool = True
    max_iterations: int = 3
    threshold: int = 80
    use_rag: bool = True
    on_missing: str = "blank"
    no_loop: bool = False
    dry_run: bool = False
    plan_only: bool = False
    style_video: str | None = None
    style_profile: str | None = None
    music_path: str | None = None
    music_volume: float = 0.15
    music_fade_in: float = 2.0
    music_fade_out: float = 3.0
    music_loop: bool = True
    keep_raw_audio: bool = True


class StyleAnalyzeRequest(BaseModel):
    video_path: str
    fps: float | None = None
    vision_model: str | None = None
    llm_model: str | None = None
    whisper_model: str | None = None
    no_cache: bool = False


class RagSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = 8


class TimelineRenderRequest(BaseModel):
    instructions: list[EditInstruction] = Field(..., min_length=1)
    output_path: str = "output_timeline_edit.mp4"
    script_text: str = ""
    music_path: str | None = None
    music_volume: float = 0.15
    music_fade_in: float = 2.0
    music_fade_out: float = 3.0
    music_loop: bool = True
    keep_raw_audio: bool = True


class TimelineScriptRequest(BaseModel):
    instructions: list[EditInstruction] = Field(default_factory=list)
    script_text: str = ""
    summary: str = ""


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(title="CutSense AI Studio", version="1.0.0")

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def serve_index() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        return HTMLResponse("<h1>CutSense AI Studio UI files not found.</h1>", status_code=404)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    cfg = Config()
    ffmpeg_ok = check_ffmpeg()
    ollama_ok = check_ollama()
    models = ollama_models_available() if ollama_ok else []
    return {
        "ffmpeg": ffmpeg_ok,
        "ollama": ollama_ok,
        "models": models,
        "config": {
            "vision_model": cfg.vision_model,
            "llm_model": cfg.llm_model,
            "whisper_model": cfg.whisper_model,
            "embedding_model": cfg.embedding_model,
            "fps": cfg.fps,
            "max_iterations": cfg.max_iterations,
            "pass_threshold": cfg.pass_threshold,
            "use_rag": cfg.use_rag,
        },
    }


@app.get("/api/workspace/files")
def api_workspace_files() -> dict[str, Any]:
    """Scan workspace for raw video folders/clips, scripts, audio tracks, style profiles, and outputs."""
    folders: list[dict[str, Any]] = []
    videos: list[dict[str, Any]] = []
    audio: list[dict[str, Any]] = []
    scripts: list[dict[str, Any]] = []
    style_profiles: list[dict[str, Any]] = []
    outputs: list[dict[str, Any]] = []

    for root, dirs, files in os.walk(WORKSPACE_ROOT):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
        root_path = Path(root)
        rel_dir = root_path.relative_to(WORKSPACE_ROOT).as_posix()

        # Skip deep chroma/cache internals
        if "chroma_db" in rel_dir or rel_dir.startswith("edi_temp/cache"):
            continue

        dir_video_count = 0
        for fname in sorted(files):
            fpath = root_path / fname
            rel = _rel_path(fpath)
            ext = fpath.suffix.lower()
            size_mb = round(fpath.stat().st_size / (1024 * 1024), 2)

            if ext in VIDEO_EXTENSIONS:
                dir_video_count += 1
                item = {"path": rel, "name": fname, "size_mb": size_mb}
                videos.append(item)
                # Top-level rendered outputs or output_*.mp4
                if rel_dir == "." or "output" in fname.lower() or "final" in fname.lower():
                    outputs.append(item)
            elif ext in AUDIO_EXTENSIONS:
                audio.append({"path": rel, "name": fname, "size_mb": size_mb})
            elif ext == ".txt":
                if fname == "requirements.txt" or fname.endswith("_descriptions.txt"):
                    continue
                scripts.append({"path": rel, "name": fname, "size_mb": size_mb})
            elif ext == ".json" and ("style" in fname.lower()):
                style_profiles.append({"path": rel, "name": fname, "size_mb": size_mb})

        if dir_video_count > 0 and rel_dir != ".":
            folders.append({"path": rel_dir, "name": rel_dir, "video_count": dir_video_count})

    return {
        "folders": folders,
        "videos": videos,
        "audio": audio,
        "scripts": scripts,
        "style_profiles": style_profiles,
        "outputs": outputs,
    }


@app.get("/api/file/read")
def api_file_read(path: str = Query(...)) -> dict[str, Any]:
    resolved = _resolve_workspace_path(path)
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    if resolved.stat().st_size > 2 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large to preview in editor (>2MB)")
    content = resolved.read_text(encoding="utf-8", errors="replace")
    return {"path": _rel_path(resolved), "name": resolved.name, "content": content}


@app.get("/api/media")
def api_media(path: str = Query(...)) -> FileResponse:
    resolved = _resolve_workspace_path(path)
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="Media file not found")
    return FileResponse(path=str(resolved), filename=resolved.name)


@app.post("/api/upload")
async def api_upload(
    file: UploadFile = File(...),
    kind: str = Form("video"),
) -> dict[str, Any]:
    allowed_kinds = {"video", "audio", "script", "style"}
    if kind not in allowed_kinds:
        raise HTTPException(status_code=400, detail=f"Invalid upload kind: {kind}")

    safe_name = re.sub(r"[^a-zA-Z0-9._\- ]", "_", os.path.basename(file.filename or "upload.bin")).strip()
    if not safe_name:
        safe_name = f"upload_{uuid.uuid4().hex[:6]}"

    target_dir = UPLOADS_DIR / kind
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / safe_name

    content = await file.read()
    target_path.write_bytes(content)

    resp: dict[str, Any] = {
        "path": _rel_path(target_path),
        "name": safe_name,
        "kind": kind,
        "size_mb": round(len(content) / (1024 * 1024), 2),
    }
    if kind == "script":
        resp["content"] = content.decode("utf-8", errors="replace")
    return resp


@app.post("/api/edit/start")
def api_edit_start(req: EditJobRequest) -> dict[str, Any]:
    _ensure_routers_installed()

    # Validate & resolve input video paths
    resolved_inputs: list[str] = []
    for vp in req.video_paths:
        rp = _resolve_workspace_path(vp)
        if not rp.exists():
            raise HTTPException(status_code=404, detail=f"Video path not found: {vp}")
        resolved_inputs.append(str(rp))

    expanded_videos = expand_video_inputs(resolved_inputs)
    if not expanded_videos:
        raise HTTPException(status_code=400, detail="No valid video files found in selected inputs")

    # Resolve output path inside workspace
    safe_out = _resolve_workspace_path(req.output_path)
    if safe_out.suffix.lower() != ".mp4":
        safe_out = safe_out.with_suffix(".mp4")

    # Save script text to a dedicated file if provided; otherwise run Auto-Beat scriptless mode
    job_id = _create_job("edit")
    script_arg: str | None = None
    if not req.auto_beat and req.script_text and req.script_text.strip():
        SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
        script_file = SCRIPTS_DIR / f"script_{job_id}.txt"
        script_file.write_text(req.script_text, encoding="utf-8")
        script_arg = str(script_file)

    # Optional style conditioning
    style_video_path: str | None = None
    style_profile_path: str | None = None
    if req.style_profile:
        sp = _resolve_workspace_path(req.style_profile)
        if sp.is_file():
            style_profile_path = str(sp)
    elif req.style_video:
        sv = _resolve_workspace_path(req.style_video)
        if sv.is_file():
            style_video_path = str(sv)

    # Optional audio tracks
    audio_tracks: list[AudioTrack] | None = None
    if req.music_path:
        mp = _resolve_workspace_path(req.music_path)
        if not mp.is_file():
            raise HTTPException(status_code=404, detail=f"Audio file not found: {req.music_path}")
        audio_tracks = [
            AudioTrack(
                path=str(mp),
                track_type="background",
                volume=req.music_volume,
                fade_in=req.music_fade_in,
                fade_out=req.music_fade_out,
                loop=req.music_loop,
            )
        ]

    def _worker() -> None:
        tid = threading.get_ident()
        with _JOBS_LOCK:
            log_list = _JOBS[job_id]["logs"]
        _STDOUT_ROUTER.register(tid, log_list)
        _STDERR_ROUTER.register(tid, log_list)
        _update_job(job_id, status="running", stage="starting")

        try:
            exit_code = run_pipeline(
                video_paths=expanded_videos,
                script=script_arg,
                output_path=str(safe_out),
                vision_model=req.vision_model or None,
                llm_model=req.llm_model or None,
                whisper_model=req.whisper_model or None,
                language=req.language or None,
                max_iterations=req.max_iterations,
                threshold=req.threshold,
                fps=req.fps,
                adaptive_fps=req.adaptive_fps,
                no_loop=req.no_loop,
                dry_run=req.dry_run,
                plan_only=req.plan_only,
                use_rag=req.use_rag,
                on_missing=req.on_missing,
                style_video=style_video_path,
                style_profile=style_profile_path,
                audio_tracks=audio_tracks,
                target_duration=req.target_duration,
                vibe=req.vibe,
                keep_raw_audio=req.keep_raw_audio,
                event_callback=lambda ev, pl: _append_event(job_id, ev, pl),
            )
            with _JOBS_LOCK:
                out_p = _JOBS[job_id].get("output_path")
                if out_p:
                    out_path_obj = Path(out_p) if Path(out_p).is_absolute() else (WORKSPACE_ROOT / out_p)
                    if out_path_obj.is_file():
                        rel_out = _rel_path(out_path_obj)
                        _JOBS[job_id]["output_path"] = rel_out
                        if _JOBS[job_id].get("plan"):
                            _save_output_timeline_plan(
                                rel_out,
                                _JOBS[job_id]["plan"],
                                end_script=_JOBS[job_id].get("end_script"),
                                script_text=_JOBS[job_id].get("auto_script") or req.script_text,
                                music_path=req.music_path,
                            )
            _update_job(
                job_id,
                status="completed" if exit_code == 0 else "failed",
                stage="completed" if exit_code == 0 else "failed",
                finished_at=time.time(),
            )
        except Exception as exc:
            _update_job(
                job_id,
                status="failed",
                stage="failed",
                error=str(exc),
                finished_at=time.time(),
            )
        finally:
            _STDOUT_ROUTER.unregister(tid)
            _STDERR_ROUTER.unregister(tid)

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id, "status": "queued"}


@app.post("/api/style/analyze")
def api_style_analyze(req: StyleAnalyzeRequest) -> dict[str, Any]:
    _ensure_routers_installed()
    resolved = _resolve_workspace_path(req.video_path)
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail=f"Video not found: {req.video_path}")

    STYLES_DIR.mkdir(parents=True, exist_ok=True)
    stem = resolved.stem
    out_json = STYLES_DIR / f"{stem}_style.json"
    out_report = STYLES_DIR / f"{stem}_style_dossier.md"

    job_id = _create_job("style")

    def _worker() -> None:
        tid = threading.get_ident()
        with _JOBS_LOCK:
            log_list = _JOBS[job_id]["logs"]
        _STDOUT_ROUTER.register(tid, log_list)
        _STDERR_ROUTER.register(tid, log_list)
        _update_job(job_id, status="running", stage="analyzing_style")

        try:
            style = analyze_video_style(
                video_path=str(resolved),
                fps=req.fps,
                vision_model=req.vision_model or None,
                llm_model=req.llm_model or None,
                whisper_model=req.whisper_model or None,
                output_json=str(out_json),
                output_report=str(out_report),
                no_cache=req.no_cache,
            )
            _update_job(
                job_id,
                status="completed",
                stage="completed",
                finished_at=time.time(),
                result={
                    "style": style.model_dump(),
                    "markdown_report": style.to_markdown_report(),
                    "json_path": _rel_path(out_json),
                    "report_path": _rel_path(out_report),
                },
            )
        except Exception as exc:
            _update_job(
                job_id,
                status="failed",
                stage="failed",
                error=str(exc),
                finished_at=time.time(),
            )
        finally:
            _STDOUT_ROUTER.unregister(tid)
            _STDERR_ROUTER.unregister(tid)

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/style/load")
def api_style_load(path: str = Query(...)) -> dict[str, Any]:
    resolved = _resolve_workspace_path(path)
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="Style profile not found")
    try:
        style = VideoStyle.load_json(str(resolved))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid style profile JSON: {exc}")
    return {
        "path": _rel_path(resolved),
        "style": style.model_dump(),
        "markdown_report": style.to_markdown_report(),
    }


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str, since: int = 0) -> dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        logs = job["logs"][since:]
        return {
            "job_id": job["job_id"],
            "type": job["type"],
            "status": job["status"],
            "stage": job["stage"],
            "logs": logs,
            "next_offset": since + len(logs),
            "events": job["events"],
            "auto_script": job.get("auto_script"),
            "end_script": job.get("end_script"),
            "plan": job["plan"],
            "reviews": job["reviews"],
            "output_path": job["output_path"],
            "result": job["result"],
            "error": job["error"],
        }


def _plan_file_for_output(rel_output: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", rel_output.replace("\\", "/")).strip("_") or "output"
    return TIMELINE_PLANS_DIR / f"{slug}.json"


def _normalize_plan_dict_for_ui(plan_dict: dict[str, Any]) -> dict[str, Any]:
    """Convert instruction source_file paths to workspace-relative paths for the UI."""
    norm = dict(plan_dict)
    out_instrs = []
    for instr in plan_dict.get("instructions", []):
        item = dict(instr)
        src = item.get("source_file", "")
        if src and "__BLANK__" not in src.upper():
            try:
                p = Path(src)
                if p.is_absolute():
                    item["source_file"] = _rel_path(p)
                else:
                    item["source_file"] = src.replace("\\", "/")
            except Exception:
                pass
        out_instrs.append(item)
    norm["instructions"] = out_instrs
    return norm


def _save_output_timeline_plan(
    rel_output: str,
    plan_dict: dict[str, Any],
    end_script: str | None = None,
    script_text: str = "",
    music_path: str | None = None,
) -> None:
    try:
        TIMELINE_PLANS_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "output_path": rel_output,
            "plan": _normalize_plan_dict_for_ui(plan_dict),
            "end_script": end_script,
            "script_text": script_text,
            "music_path": music_path,
            "updated_at": time.time(),
        }
        _plan_file_for_output(rel_output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


def _load_output_timeline_plan(rel_output: str) -> dict[str, Any] | None:
    pf = _plan_file_for_output(rel_output)
    if not pf.is_file():
        return None
    try:
        return json.loads(pf.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_cached_scenes() -> list[VideoScene]:
    """Load VideoScene records from edi_temp/cache/*.json without running Ollama."""
    cache_dir = WORKSPACE_ROOT / Config().temp_dir / "cache"
    if not cache_dir.is_dir():
        return []
    scenes: list[VideoScene] = []
    sid = 1
    for p in sorted(cache_dir.glob("*.json")):
        if p.name.startswith("style_"):
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            for raw_scene in data.get("scenes", []):
                sc = VideoScene(**raw_scene)
                sc.scene_id = sid
                sid += 1
                scenes.append(sc)
        except Exception:
            continue
    return scenes


@app.get("/api/footage/scenes")
def api_footage_scenes() -> dict[str, Any]:
    scenes = _load_cached_scenes()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for s in scenes:
        src = s.source_file or "unknown"
        try:
            src_rel = _rel_path(Path(src)) if Path(src).is_absolute() else src
        except Exception:
            src_rel = src
        item = s.model_dump()
        item["source_rel"] = src_rel
        grouped.setdefault(src_rel, []).append(item)

    return {
        "total_scenes": len(scenes),
        "total_clips": len(grouped),
        "clips": [{"source": k, "scenes": v} for k, v in grouped.items()],
    }


@app.post("/api/rag/search")
def api_rag_search(req: RagSearchRequest) -> dict[str, Any]:
    from vector_store import FootageVectorStore

    store = FootageVectorStore()
    indexed_count = 0
    if store.use_chroma:
        try:
            indexed_count = store.collection.count()
        except Exception:
            indexed_count = 0

    if indexed_count == 0:
        cached_scenes = _load_cached_scenes()
        if not cached_scenes:
            return {"query": req.query, "matches": [], "note": "No analyzed scenes found in cache yet."}
        store.index_scenes(cached_scenes)

    matches = store.retrieve_scenes(req.query, top_k=req.top_k)
    out = []
    for m in matches:
        d = m.model_dump()
        src = m.source_file or ""
        try:
            d["source_rel"] = _rel_path(Path(src)) if Path(src).is_absolute() else src
        except Exception:
            d["source_rel"] = src
        out.append(d)
    return {"query": req.query, "matches": out}


@app.get("/api/timeline/inspect")
def api_timeline_inspect(path: str = Query(...)) -> dict[str, Any]:
    """Inspect a video's optical cuts/transitions and return editable timeline instructions."""
    resolved = _resolve_workspace_path(path)
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="Video file not found")

    dynamics = detect_cuts_and_transitions(str(resolved))
    rel = _rel_path(resolved)
    instructions = []
    for idx, sh in enumerate(dynamics.get("shots", []), start=1):
        instructions.append({
            "order": idx,
            "source_file": rel,
            "source_start": float(sh["start_time"]),
            "source_end": float(sh["end_time"]),
            "script_section": f"Shot {idx}",
            "reason": f"{sh.get('entry_transition', 'cut')} → {sh.get('exit_transition', 'cut')} (motion {sh.get('avg_motion', 0):.2f})",
            "is_placeholder": False,
            "volume": 1.0,
            "speed": 1.0,
            "scale": 1.0,
        })
    return {
        "path": rel,
        "duration": dynamics.get("duration", 0.0),
        "transition_counts": dynamics.get("transition_counts", {}),
        "instructions": instructions,
    }


@app.get("/api/timeline/plan")
def api_timeline_plan(path: str = Query(...)) -> dict[str, Any]:
    """Load the saved editable EDL for an edited video if available, else inspect optical cuts."""
    resolved = _resolve_workspace_path(path)
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="Video file not found")

    rel = _rel_path(resolved)
    saved = _load_output_timeline_plan(rel)
    if saved and saved.get("plan"):
        norm_plan = _normalize_plan_dict_for_ui(saved["plan"])
        return {
            "source": "saved_edl",
            "path": rel,
            "plan": norm_plan,
            "instructions": norm_plan.get("instructions", []),
            "end_script": saved.get("end_script"),
            "script_text": saved.get("script_text", ""),
            "music_path": saved.get("music_path"),
        }

    inspected = api_timeline_inspect(path=rel)
    plan_obj = EditPlan(
        instructions=[EditInstruction(**i) for i in inspected.get("instructions", [])],
        summary=f"Detected optical cuts from {rel}",
    )
    end_script = build_end_video_script(plan_obj, _load_cached_scenes()) if plan_obj.instructions else ""
    return {
        "source": "optical_cuts",
        "path": rel,
        "duration": inspected.get("duration", 0.0),
        "instructions": inspected.get("instructions", []),
        "end_script": end_script,
    }


@app.post("/api/timeline/script")
def api_timeline_script(req: TimelineScriptRequest) -> dict[str, Any]:
    """Generate an updated pre-commit end-video script preview from current timeline instructions."""
    plan = EditPlan(
        instructions=req.instructions,
        summary=req.summary or f"Draft timeline ({len(req.instructions)} segments)",
    )
    end_script = build_end_video_script(plan, _load_cached_scenes(), script_text=req.script_text)
    return {"end_script": end_script, "cut_count": len(req.instructions)}


@app.post("/api/timeline/render")
def api_timeline_render(req: TimelineRenderRequest) -> dict[str, Any]:
    """Render manually edited timeline instructions (splits, trims, reorders, deletions, speed/vol/scale) to MP4."""
    _ensure_routers_installed()

    source_files: list[str] = []
    seen_sources: set[str] = set()
    cleaned_instructions: list[EditInstruction] = []

    for idx, instr in enumerate(req.instructions, start=1):
        is_blank = instr.is_placeholder or (instr.source_file or "").upper() in ("__BLANK__", "BLANK", "PLACEHOLDER")
        if is_blank:
            cleaned_instructions.append(
                EditInstruction(
                    order=idx,
                    source_file="__BLANK__",
                    source_start=float(instr.source_start),
                    source_end=max(float(instr.source_start) + 0.5, float(instr.source_end)),
                    script_section=instr.script_section or f"Blank {idx}",
                    reason=instr.reason or "Blank placeholder",
                    is_placeholder=True,
                )
            )
            continue

        resolved_src = _resolve_workspace_path(instr.source_file)
        if not resolved_src.is_file():
            raise HTTPException(status_code=404, detail=f"Source clip not found: {instr.source_file}")
        src_str = str(resolved_src)
        if src_str not in seen_sources:
            seen_sources.add(src_str)
            source_files.append(src_str)

        cleaned_instructions.append(
            EditInstruction(
                order=idx,
                source_file=src_str,
                source_start=max(0.0, float(instr.source_start)),
                source_end=max(float(instr.source_start) + 0.5, float(instr.source_end)),
                script_section=instr.script_section or f"Cut {idx}",
                reason=instr.reason or "Manual timeline edit",
                is_placeholder=False,
                volume=float(instr.volume),
                speed=float(instr.speed),
                scale=float(instr.scale),
            )
        )

    safe_out = _resolve_workspace_path(req.output_path)
    if safe_out.suffix.lower() != ".mp4":
        safe_out = safe_out.with_suffix(".mp4")

    audio_tracks: list[AudioTrack] | None = None
    if req.music_path:
        mp = _resolve_workspace_path(req.music_path)
        if not mp.is_file():
            raise HTTPException(status_code=404, detail=f"Audio file not found: {req.music_path}")
        audio_tracks = [
            AudioTrack(
                path=str(mp),
                track_type="background",
                volume=req.music_volume,
                fade_in=req.music_fade_in,
                fade_out=req.music_fade_out,
                loop=req.music_loop,
            )
        ]

    plan = EditPlan(
        instructions=cleaned_instructions,
        summary=f"Manual timeline edit ({len(cleaned_instructions)} segments)",
    )
    end_script = build_end_video_script(plan, _load_cached_scenes(), script_text=req.script_text)

    job_id = _create_job("timeline_render")
    _update_job(job_id, end_script=end_script, plan=_normalize_plan_dict_for_ui(plan.model_dump()))

    same_as_input = str(safe_out) in seen_sources
    render_target = safe_out.with_name(f"._tmp_{job_id}_{safe_out.name}") if same_as_input else safe_out

    def _worker() -> None:
        tid = threading.get_ident()
        with _JOBS_LOCK:
            log_list = _JOBS[job_id]["logs"]
        _STDOUT_ROUTER.register(tid, log_list)
        _STDERR_ROUTER.register(tid, log_list)
        _update_job(job_id, status="running", stage="rendering_timeline")

        try:
            render_video(
                source_files,
                plan,
                str(render_target),
                audio_tracks=audio_tracks,
                keep_raw_audio=req.keep_raw_audio,
            )
            if same_as_input and render_target.is_file():
                os.replace(str(render_target), str(safe_out))
            rel_out = _rel_path(safe_out)
            _save_output_timeline_plan(
                rel_out,
                plan.model_dump(),
                end_script=end_script,
                script_text=req.script_text,
                music_path=req.music_path,
            )
            _update_job(
                job_id,
                status="completed",
                stage="completed",
                output_path=rel_out,
                finished_at=time.time(),
            )
        except Exception as exc:
            if same_as_input and render_target.is_file():
                try:
                    render_target.unlink()
                except Exception:
                    pass
            _update_job(
                job_id,
                status="failed",
                stage="failed",
                error=str(exc),
                finished_at=time.time(),
            )
        finally:
            _STDOUT_ROUTER.unregister(tid)
            _STDERR_ROUTER.unregister(tid)

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id, "status": "queued", "output_path": _rel_path(safe_out)}


def main() -> None:
    parser = argparse.ArgumentParser(description="CutSense AI Studio Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port number (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"🎬 Starting CutSense AI Studio at {url}")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
