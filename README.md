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

### 1. Full Pipeline (Analyze, Plan, Render & Review)

```bash
# Run on a directory of footage with a script file
python main.py ./vari script.txt

# Run with custom output path and verbose logging
python main.py ./vari script.txt -o output.mp4 --verbose
```

### 2. Generate Timestamped Visual Descriptions Only

```bash
# Analyze a single clip and write timestamped descriptions
python visual_analyzer.py path/to/clip.mp4 --output clip_descriptions.txt --fps 1
```

### 3. Dry Run (Analyze & Plan without Rendering)

```bash
python main.py ./vari script.txt --dry-run
```

---

## CLI Options

| Option | Description | Default |
|:---|:---|:---|
| `video_paths` | Path(s) to video files or a folder of videos | Required |
| `script` | Free-form script text or path to a `.txt` file | Required |
| `--output, -o` | Output video filename | `output.mp4` |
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

---

## Project Structure

```
CutSense_AI-/
├── main.py                  # CLI entry point and closed-loop orchestrator
├── frame_extractor.py       # FFmpeg keyframe extraction
├── transcriber.py           # faster-whisper speech-to-text with VAD
├── visual_analyzer.py       # Ollama vision analysis & timestamped description logger
├── scene_builder.py         # Sub-scene segmentation & keyword filtering
├── ai_planner.py            # AI Edit Decision List (EDL) planner
├── video_editor.py          # MoviePy rendering with crossfades
├── reviewer.py              # Script compliance auditor & scoring engine
├── models.py                # Pydantic data schemas
├── config.py                # System paths and configuration
├── requirements.txt         # Dependencies
├── script.txt               # Sample multi-scene script
├── vari/                    # Sample raw footage and descriptions
└── README.md                # Project documentation
```

---

## License

MIT License.