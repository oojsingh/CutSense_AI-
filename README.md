# CutSense AI — Autonomous AI Video Editing Agent

CutSense AI (formerly `edi`) is an autonomous AI video editing agent that takes raw video footage + a free-form screenplay or script, and automatically cuts, trims, and sequences the footage to match the narrative. **100% free, 100% local** — runs entirely on your machine using Ollama and faster-whisper.

---

## Key Features

- **Autonomous Closed-Loop Editing**: The built-in AI reviewer watches the rendered output shot-by-shot against the original script. If it detects sequence errors, missing scenes, or pacing issues, it provides actionable feedback and re-renders until compliant.
- **Timestamped Visual Footage Analysis**: Automatically analyzes every keyframe and outputs comprehensive human-readable timestamped descriptions (`HH:MM:SS`) both per clip and consolidated across the entire project.
- **Fine-Grained Sub-Scene Segmentation**: Intelligently identifies distinct visual actions within clips (filtering out prompt boilerplate) to locate precise in/out cut points.
- **Multi-Clip Sequencing**: Mixes and matches multiple source video files to follow complex multi-scene scripts with smooth crossfade transitions.
- **100% Local & Private**: No cloud APIs, no subscriptions. Powered by Ollama (`qwen2.5vl` + `qwen3`) and faster-whisper.

---

## Architecture

```
Raw Video Footage
       │
       ▼
[Frame Extractor (FFmpeg)] ──► [Visual Analyzer (Ollama Vision)] ──► Timestamped Descriptions
       │                                     │
       ▼                                     ▼
[Transcriber (faster-whisper)] ──► [Scene Builder] ──► Fine-Grained Sub-Scenes
                                             │
                                             ▼
[User Script] ───────────────────► [AI Planner (Ollama LLM)]
                                             │
                                             ▼
                                   [Video Editor (MoviePy)]
                                             │
                                             ▼
                                     Rendered Video
                                             │
                                             ▼
                                [Reviewer (Ollama Vision + LLM)]
                                             │
                          ┌──────────────────┴──────────────────┐
                          ▼                                     ▼
                  Score >= 80 (Pass)                    Score < 80 (Fail)
                          │                                     │
                          ▼                                     ▼
                     Final Video                   Actionable Review Feedback
                                                                │
                                                                └──► Refine Edit Plan (Loop)
```

---

## Installation & Setup

### 1. System Dependencies

```bash
# Install FFmpeg
# Windows: winget install FFmpeg
# macOS:   brew install ffmpeg
# Linux:   sudo apt install ffmpeg

# Install Ollama and pull required local models
ollama pull qwen2.5vl   # vision model for frame analysis
ollama pull qwen3       # text LLM for edit planning & script review
```

### 2. Python Dependencies

```bash
# Clone the repository
git clone https://github.com/oojsingh/CutSense_AI-.git
cd CutSense_AI-

# Create and activate virtual environment
python -m venv venv
# Windows:
.\venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

---

## Usage

### 0. Launch Web Studio UI (Recommended)

Start the local dark-mode studio interface with video preview, interactive timeline visualization, style analyzer dashboard, and semantic footage explorer:

```bash
python ui_server.py
# Opens http://127.0.0.1:8000 automatically (use --no-browser or --port 8080 as needed)
```

### 1. Full Pipeline (Analyze, Plan, Render & Review)

```bash
# Run on a directory of footage with a script file
python main.py ./vari script.txt

# Scriptless Auto-Beat Mode: edit raw footage WITHOUT a script
python main.py ./vari --auto --vibe "energetic travel highlight" --target-duration 45

# Run with custom output path and verbose logging
python main.py ./vari script.txt -o output.mp4 --verbose
```

### 2. Generate Timestamped Visual Descriptions Only

```bash
# Analyze a single clip and write timestamped descriptions
python visual_analyzer.py path/to/clip.mp4 --output clip_descriptions.txt --fps 1
```

### 3. Analyze Video Editing & Storytelling Style

Reverse-engineer a video's cut rhythm (ASL), camera craft, and narrative storytelling:

```bash
# Analyze a reference video and generate a markdown dossier + JSON profile
python style_analyzer.py reference.mp4 --report style_dossier.md --output style.json

# Style Transfer: Edit footage conditioned on a reference video's rhythm & storytelling
python main.py ./vari script.txt --style-video reference.mp4

# Or edit using a saved style profile
python main.py ./vari script.txt --style-profile style.json
```

### 4. Mix Background Music & Audio Tracks into the Final Video

Add background music and layered voiceover or sound effects:

```bash
# Add background music at 20% volume with automatic loop & fade-in/fade-out
python main.py ./vari script.txt --music soundtrack.mp3 --music-volume 0.20

# Add background music + layered custom voiceover
python main.py ./vari script.txt --music bgm.mp3 --music-volume 0.15 --audio narration.wav:voiceover:1.0
```

### 5. Dry Run (Analyze & Plan without Rendering)

```bash
python main.py ./vari script.txt --dry-run
```

---

## CLI Options

| Option | Description | Default |
|:---|:---|:---|
| `inputs` | Path(s) to video files/folders (optionally followed by a script) | Required |
| `--script, -s` | Free-form script text or path to a `.txt` file | Optional |
| `--auto` | Auto-Beat scriptless mode: synthesize story beats from raw footage | `False` |
| `--target-duration` | Target runtime (seconds) for Auto-Beat mode | `None` |
| `--vibe` | Creative tone/direction for Auto-Beat mode | `None` |
| `--output, -o` | Output video filename | `output.mp4` |
| `--style-video` | Reference video to analyze & mirror its editing and storytelling style | `None` |
| `--style-profile` | Pre-computed JSON style profile to mirror | `None` |
| `--descriptions-file` | Path to consolidated timestamped descriptions | `video_descriptions.txt` |
| `--no-descriptions-file` | Disable consolidated descriptions output | `False` |
| `--vision-model` | Ollama vision model name | `qwen2.5vl` |
| `--llm-model` | Ollama language model name | `qwen3` |
| `--whisper-model` | Whisper model size (`tiny`, `base`, `small`) | `small` |
| `--language, -l` | Spoken language code (e.g. `en`, `hi`, `mr`) | Auto-detect (with VAD) |
| `--max-iterations` | Maximum review loops before finalizing | `3` |
| `--threshold` | Minimum score to pass closed-loop review | `80` |
| `--fps` | Keyframe extraction rate | `1` |
| `--no-cache` | Force re-analyzing clips even if cached | `False` |
| `--no-loop` | Render once without entering review loop | `False` |
| `--dry-run` | Analyze footage and plan only, skip rendering | `False` |
| `--verbose, -v` | Detailed progress and timestamps output | `False` |
| `--music` | Background music file (.mp3/.wav/.aac) to mix into the final video | `None` |
| `--music-volume` | Background music volume (0.0 silent to 1.0 full) | `0.15` |
| `--music-fade-in` | Background music fade-in duration in seconds | `2.0` |
| `--music-fade-out` | Background music fade-out duration in seconds | `3.0` |
| `--music-loop` | Loop background music to fill the full video duration | `True` |
| `--audio` | Additional audio track(s) formatted as `PATH:TYPE:VOLUME` | `[]` |

---

## Project Structure

```
CutSense_AI-/
├── ui_server.py             # FastAPI Web Studio UI & local API server
├── ui_static/               # Web Studio frontend (HTML/CSS/JS)
├── main.py                  # CLI entry point and closed-loop orchestrator
├── style_analyzer.py        # Video editing & storytelling style analyzer
├── frame_extractor.py       # FFmpeg keyframe extraction
├── transcriber.py           # faster-whisper speech-to-text with VAD
├── visual_analyzer.py       # Ollama vision analysis & timestamped description logger
├── scene_builder.py         # Sub-scene segmentation & keyword filtering
├── ai_planner.py            # AI Edit Decision List (EDL) planner (supports style conditioning)
├── vector_store.py          # Video RAG semantic search across footage scenes
├── video_editor.py          # MoviePy rendering with crossfades
├── reviewer.py              # Script compliance auditor & scoring engine
├── models.py                # Pydantic data schemas (including VideoStyle & StyleDimension)
├── config.py                # System paths and configuration
├── test_style_analyzer.py   # Unit tests for style analyzer
├── test_video_rag.py        # Unit tests for Video RAG
├── test_reviewer_safeguards.py # Unit tests for reviewer scoring safeguards
├── test_descriptions.py    # Unit tests for timestamped descriptions
├── requirements.txt         # Dependencies
├── script.txt               # Sample multi-scene script
├── vari/                    # Sample raw footage and descriptions
└── README.md                # Project documentation
```

---

## License

MIT License.