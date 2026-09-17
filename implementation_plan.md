# AI Video Editing Agent — "edi" (v4 — Fully Local / Free)

A Python CLI tool that takes a long video + a free-form script, and automatically cuts/trims/reorders the footage to match the script. **100% free, 100% local** — runs on Ollama + faster-whisper.

## Architecture — Closed-Loop Pipeline

```mermaid
flowchart TB
    A["📹 Raw Video"] --> B["🎞️ Frame Extractor\n(FFmpeg: 1 frame/sec)"]
    A --> C["🎤 Transcriber\n(faster-whisper)"]
    
    B --> D["👁️ Visual Analyzer\n(Ollama Vision: Qwen2.5-VL)"]
    
    C --> E["🧩 Scene Builder\n(merge visuals + transcript)"]
    D --> E
    
    E --> F["📋 Timestamped Scenes"]
    
    G["📝 User Script"] --> H["🤖 AI Planner\n(Ollama LLM)"]
    F --> H
    
    H --> I["✂️ Video Editor\n(MoviePy/FFmpeg)"]
    I --> J["🎥 Rendered Video"]
    
    J --> K["🔍 Reviewer\n(Ollama Vision + LLM)"]
    G --> K
    
    K -->|"✅ Score ≥ 80"| L["🎬 Final Output"]
    K -->|"❌ Feedback"| H
    
    style K fill:#ff6b6b,color:#fff
    style L fill:#51cf66,color:#fff
```

### Pipeline Steps

| Step | Module | Tool | What it does |
|------|--------|------|-------------|
| 1a | `frame_extractor.py` | FFmpeg | Extract keyframes at 1fps → timestamped images |
| 1b | `transcriber.py` | faster-whisper | Transcribe audio → timestamped text segments |
| 2 | `visual_analyzer.py` | Ollama (Qwen2.5-VL) | Describe each keyframe → visual descriptions |
| 3 | `scene_builder.py` | Python logic | Merge visual descriptions + transcript → unified scene list |
| 4 | `ai_planner.py` | Ollama (qwen3) | Script + scenes (+ feedback) → edit plan (EDL) |
| 5 | `video_editor.py` | MoviePy/FFmpeg | Execute edit plan → render video |
| 6 | `reviewer.py` | Ollama (Vision + LLM) | Watch rendered video frames vs script → score + feedback |
| → | `main.py` | — | If score < 80: loop back to step 4 with feedback |

## User Review Required

> [!IMPORTANT]
> **Ollama must be installed and running** with at least one vision model pulled:
> ```bash
> ollama pull qwen2.5vl  # vision model for frame analysis
> ollama pull qwen3      # text LLM for planning & review
> ```

> [!IMPORTANT]
> **FFmpeg** must be installed and in PATH.

> [!WARNING]
> **GPU recommended**: Vision model analysis will be slow on CPU. ~6-8GB VRAM recommended for Qwen2.5-VL (7B).

## Proposed Changes

### Project Structure

```
edi/
├── main.py              # CLI + closed-loop orchestrator
├── frame_extractor.py   # FFmpeg: video → keyframes at 1fps
├── transcriber.py       # faster-whisper: audio → timestamped transcript
├── visual_analyzer.py   # Ollama Vision: keyframes → descriptions
├── scene_builder.py     # Merge visuals + transcript → unified scenes
├── ai_planner.py        # Ollama LLM: scenes + script → edit plan
├── video_editor.py      # MoviePy: execute edit plan → render
├── reviewer.py          # Ollama: review rendered video vs script
├── models.py            # Pydantic data models
├── config.py            # Configuration
├── requirements.txt     # Dependencies
└── README.md            # Docs
```

---

### Data Models

#### [NEW] [models.py](file:///c:/Users/Ooj/OneDrive/Desktop/edi/models.py)

```python
class TranscriptSegment:
    start_time: float      # seconds
    end_time: float
    text: str

class FrameDescription:
    timestamp: float       # seconds
    description: str       # what's visually happening
    
class VideoScene:
    scene_id: int
    start_time: float
    end_time: float
    visual_description: str   # merged from frame descriptions
    dialogue: str | None      # from transcript
    mood: str | None

class EditInstruction:
    order: int
    source_start: float
    source_end: float
    script_section: str
    reason: str

class EditPlan:
    instructions: list[EditInstruction]
    warnings: list[str]
    summary: str

class ReviewIssue:
    issue_type: str        # missing_coverage | wrong_clip | bad_pacing | order_error
    severity: str          # critical | major | minor
    description: str
    affected_script_section: str
    suggestion: str

class ReviewResult:
    score: int             # 0-100
    passed: bool
    issues: list[ReviewIssue]
    feedback_summary: str
    iteration: int
```

---

### Configuration

#### [NEW] [config.py](file:///c:/Users/Ooj/OneDrive/Desktop/edi/config.py)

- Ollama base URL (default: `http://localhost:11434`)
- Vision model name (default: `qwen2.5vl`)
- Text LLM name (default: `qwen3`)
- Whisper model size (default: `small`)
- Frame extraction rate (default: 1 fps)
- `MAX_ITERATIONS = 3`
- `PASS_THRESHOLD = 80`
- Temp directory for frames and intermediate renders
- FFmpeg and Ollama availability checks

---

### Frame Extractor

#### [NEW] [frame_extractor.py](file:///c:/Users/Ooj/OneDrive/Desktop/edi/frame_extractor.py)

- Uses FFmpeg subprocess to extract frames at configurable FPS (default 1fps)
- Saves frames as `frame_0001.jpg`, `frame_0002.jpg`, etc. in a temp directory
- Returns list of `(timestamp, frame_path)` tuples
- Cleans up frames when done

```bash
# What it runs under the hood:
ffmpeg -i input.mp4 -vf fps=1 -q:v 2 temp/frame_%04d.jpg
```

---

### Transcriber

#### [NEW] [transcriber.py](file:///c:/Users/Ooj/OneDrive/Desktop/edi/transcriber.py)

- Uses `faster-whisper` with configurable model size (tiny/base/small/medium)
- Extracts audio → runs whisper → returns list of `TranscriptSegment`
- Word-level timestamps for precise alignment

---

### Visual Analyzer

#### [NEW] [visual_analyzer.py](file:///c:/Users/Ooj/OneDrive/Desktop/edi/visual_analyzer.py)

- Iterates through extracted keyframes
- Sends each frame to Ollama vision model with the prompt:
  ```
  Describe this video frame in 1-2 sentences. Focus on: 
  who/what is visible, what action is happening, the setting/location, 
  and the visual mood (lighting, colors, energy).
  ```
- Returns list of `FrameDescription` objects with timestamps
- Uses `rich` progress bar (can be slow for long videos)
- Batching: processes frames sequentially (Ollama handles one at a time)

---

### Scene Builder

#### [NEW] [scene_builder.py](file:///c:/Users/Ooj/OneDrive/Desktop/edi/scene_builder.py)

Merges visual descriptions + transcript into unified scenes:

1. **Group consecutive similar frames** into scenes (if frames 5,6,7 all describe "person at desk talking", they become one scene from t=5s to t=7s)
2. **Attach transcript** segments that overlap each scene's time range
3. **Infer mood** from visual descriptions
4. Returns list of `VideoScene` — the complete understanding of the raw footage

This is pure Python logic — uses text similarity (simple keyword overlap) to detect scene boundaries from the frame descriptions.

---

### AI Planner

#### [NEW] [ai_planner.py](file:///c:/Users/Ooj/OneDrive/Desktop/edi/ai_planner.py)

- Calls Ollama text LLM (qwen3) with:
  - Available scenes (descriptions + timecodes)
  - User's free-form script
  - Previous review feedback (if iteration > 1)
- Requests JSON output: list of `EditInstruction`
- Parses and validates the response
- Warns if script sections can't be matched to any footage

---

### Video Editor

#### [NEW] [video_editor.py](file:///c:/Users/Ooj/OneDrive/Desktop/edi/video_editor.py)

- Takes `EditPlan` + source video → rendered output
- MoviePy: `subclipped()` for each segment, `concatenate_videoclips()` to join
- 0.3s crossfade transitions between clips
- Export as MP4 (H.264 + AAC)
- Progress bar during render

---

### Reviewer (Closed Loop)

#### [NEW] [reviewer.py](file:///c:/Users/Ooj/OneDrive/Desktop/edi/reviewer.py)

1. Extract keyframes from the **rendered video** (1 fps)
2. Send frames to Ollama vision model → get descriptions of rendered output
3. Send rendered video descriptions + original script to Ollama text LLM:
   ```
   You are reviewing an edited video against a script.
   
   SCRIPT: {script}
   
   RENDERED VIDEO DESCRIPTION (frame by frame): {descriptions}
   
   Score 0-100 and list issues as JSON...
   ```
4. Parse → `ReviewResult` with score + actionable issues
5. Clean up temp frames

---

### CLI Entry Point

#### [NEW] [main.py](file:///c:/Users/Ooj/OneDrive/Desktop/edi/main.py)

```
Usage:
  python main.py <video_path> <script> [options]

Arguments:
  video_path           Path to the raw video file
  script               Script text, OR path to a .txt file

Options:
  --output, -o         Output path (default: output.mp4)
  --vision-model       Ollama vision model (default: qwen2.5vl)
  --llm-model          Ollama text model (default: qwen3)
  --whisper-model      Whisper size: tiny/base/small (default: small)
  --max-iterations     Max review loops (default: 3)
  --threshold          Min score to pass (default: 80)
  --fps                Frame extraction rate (default: 1)
  --no-loop            Skip review loop, render once
  --dry-run            Analyze + plan only, no render
  --verbose, -v        Detailed output
```

**Example run:**
```
$ python main.py footage.mp4 "Start with the intro shot, then show the interview, end with B-roll of the city"

🔍 Checking dependencies...
   ✅ FFmpeg found
   ✅ Ollama running (qwen2.5vl, qwen3 available)

🎞️ Extracting frames... (204 frames at 1fps)
🎤 Transcribing audio... (faster-whisper small)
   ━━━━━━━━━━━━━━━━━━━━ 100%

👁️ Analyzing frames with Ollama...
   ━━━━━━━━━━━━━━━━━━━━ 204/204 frames

🧩 Building scene list... 8 scenes found

🤖 Planning edit... (iteration 1/3)
   → 3 segments, ~1:24 estimated

✂️ Rendering... ━━━━━━━━━━━━━━━━━━━━ 100%

🔍 Reviewing... score: 72/100
   ❌ "interview" clip shows B-roll instead
   🔄 Refining...

🤖 Planning edit... (iteration 2/3)
   → 3 segments, ~1:30 estimated (swapped clip)

✂️ Rendering... ━━━━━━━━━━━━━━━━━━━━ 100%

🔍 Reviewing... score: 91/100 ✅

🎬 Done! Saved to output.mp4 (1:30, 2 iterations)
```

---

### Dependencies

#### [NEW] [requirements.txt](file:///c:/Users/Ooj/OneDrive/Desktop/edi/requirements.txt)

```
faster-whisper>=1.0.0     # Local audio transcription
moviepy>=2.0              # Video editing
ollama>=0.4.0             # Ollama Python client  
pydantic>=2.0             # Data models
rich>=13.0                # CLI output & progress bars
```

**System dependencies (installed separately):**
- FFmpeg
- Ollama (with `qwen2.5vl` + `qwen3` models pulled)

---

### Documentation

#### [NEW] [README.md](file:///c:/Users/Ooj/OneDrive/Desktop/edi/README.md)

Setup guide, usage examples, model recommendations, troubleshooting.

## Verification Plan

### Automated Tests
- `python main.py --help` — CLI works
- `python -c "from models import *"` — models import
- Dependency check passes (FFmpeg, Ollama, models)

### Manual Verification
- Test with a 1-3 min video + simple script
- Verify closed loop: iteration 1 gets feedback, iteration 2 improves
- Confirm output video plays and matches script
