# CutSense AI (`CutSense_AI-`) — Comprehensive Technical Documentation

**CutSense AI** (internal project codename: `edi`) is an autonomous, closed-loop AI video editing agent. It ingests raw video footage and a screenplay or script, and autonomously extracts frames, transcribes audio, segments footage into semantic sub-scenes, constructs an Edit Decision List (EDL), renders the final video, and reviews the rendered output against the original script. 

The entire stack is designed to run **100% locally and privately**, requiring no cloud APIs, keys, or subscriptions. It is powered by [Ollama](https://ollama.com/) (Qwen2.5-VL for computer vision and Qwen3 for text planning/supervision), [faster-whisper](https://github.com/SYSTRAN/faster-whisper) for speech-to-text, and [MoviePy](https://github.com/Zulko/moviepy) / [FFmpeg](https://ffmpeg.org/) for media rendering.

---

## 1. System Architecture & High-Level Workflow

The pipeline operates as a **closed-loop feedback system**:

```mermaid
flowchart TD
    RawFootage[Raw Video Footage] --> FE[Frame Extractor: FFmpeg]
    RawFootage --> TR[Transcriber: faster-whisper + VAD]
    
    FE -->|Raw JPEGs at N FPS| VA[Visual Analyzer: Ollama Qwen2.5-VL]
    VA -->|Frame Descriptions| SB[Scene Builder: Semantic Segmentation]
    TR -->|Word Timestamps & Dialogue| SB
    
    VA -.->|Outputs| VDesc[video_descriptions.txt]
    
    SB -->|Sub-Scenes & Mood Metadata| AIP[AI Planner: Ollama Qwen3]
    Script[Screenplay / User Script] --> AIP
    
    subgraph ClosedLoop [Autonomous Review Loop (Max N Iterations)]
        AIP -->|Edit Decision List / EditPlan| VE[Video Editor: MoviePy 2.x]
        VE -->|Rendered .mp4| REV[Reviewer: Vision + LLM Auditor]
        REV -->|Programmatic Penalties & Evaluation| Check{Score >= 80 & 0 Critical?}
        Check -->|No: Fail| AIP
        Check -->|Yes: Pass| Done[Final Master Video]
    end
```

---

## 2. Directory & File Structure

| File | Purpose | Key Dependencies |
|:---|:---|:---|
| [`main.py`](main.py) | CLI entry point and pipeline orchestrator. Manages caching, multi-clip batches, and the iterative feedback loop. | `argparse`, `rich` |
| [`ui_server.py`](ui_server.py) | FastAPI Web Studio backend & REST API serving `ui_static/` for interactive editing, style analysis, and RAG footage search. | `fastapi`, `uvicorn` |
| [`config.py`](config.py) | Global configuration class, system checks for FFmpeg and Ollama, and environment variable loaders. | `requests`, `rich`, `shutil` |
| [`models.py`](models.py) | Pydantic data schemas defining pipeline contracts (scenes, transcripts, review results, edit instructions). | `pydantic` |
| [`frame_extractor.py`](frame_extractor.py) | FFmpeg wrapper for extracting keyframes at fixed intervals and computing accurate durations via `ffprobe`. | `subprocess` |
| [`transcriber.py`](transcriber.py) | Speech-to-text engine with Silero Voice Activity Detection (VAD) and word-level timestamps. | `faster-whisper` |
| [`visual_analyzer.py`](visual_analyzer.py) | Vision agent sending base64 frames to Ollama; logs timestamped textual logs per clip and consolidated files. | `requests`, `rich` |
| [`scene_builder.py`](scene_builder.py) | Groups contiguous frames into semantic sub-scenes using keyword-overlap filtering, infers mood, and attaches audio dialogue. | `re` |
| [`ai_planner.py`](ai_planner.py) | Generates chronological Edit Decision Lists (EDLs) from scenes and scripts with fallback heuristics. | `requests`, `re` |
| [`vector_store.py`](vector_store.py) | Video RAG embedding and semantic search engine; indexes scenes into ChromaDB with `nomic-embed-text`. | `chromadb`, `requests`, `numpy` |
| [`video_editor.py`](video_editor.py) | MoviePy 2.x rendering engine with fuzzy filename resolution, multi-clip source cutting, and crossfades. | `moviepy` |
| [`reviewer.py`](reviewer.py) | Autonomous quality supervisor; inspects rendered frames against the script with hard programmatic scoring safeguards. | `requests`, `re` |
| [`style_analyzer.py`](style_analyzer.py) | Video editing and storytelling style analyzer; extracts ASL, cut frequency, shot composition, camera dynamics, narrative arc, and emulative rules. | `requests`, `rich`, `statistics` |
| [`requirements.txt`](requirements.txt) | Core Python dependencies (`faster-whisper`, `moviepy>=2.0`, `ollama`, `pydantic>=2.0`, `requests`, `rich`, `chromadb>=0.5.0`). | — |
| [`test_video_rag.py`](test_video_rag.py) | Unit tests verifying Video RAG dense indexing, semantic retrieval, and narrative beat mapping. | `assert` |
| [`test_reviewer_safeguards.py`](test_reviewer_safeguards.py) | Unit tests verifying that reviewer scoring safeguards enforce failure for critical issues. | `unittest` / `assert` |
| [`test_descriptions.py`](test_descriptions.py) | Unit tests validating description formatting and scene builder outputs. | `unittest` / `assert` |
| [`test_style_analyzer.py`](test_style_analyzer.py) | Unit tests verifying cinematic classifiers, editing metrics, LLM parsing, reporting, and planner style transfer. | `assert` |

---

## 3. Data Contracts & Pydantic Models (`models.py`)

Data passing between modules is strictly validated using Pydantic v2:

* **`TranscriptSegment`**: Represents a continuous speech segment with `start_time: float`, `end_time: float`, `text: str`, and optional word-level timestamp metadata `words: list[dict] | None`.
* **`FrameDescription`**: Pairs a specific video time offset (`timestamp: float`) with the vision model's natural language description (`description: str`).
* **`VideoScene`**: A unified semantic segment containing:
  * `scene_id: int`: Unique global index.
  * `source_file: str`: Path to the originating source clip.
  * `start_time: float` / `end_time: float`: Physical bounds in the source footage.
  * `visual_description: str`: Synthesized description from grouped frames.
  * `dialogue: str | None`: Overlapping transcribed spoken text.
  * `mood: str | None`: Inferred emotional tone (`"bright"`, `"tense"`, `"calm"`, `"somber"`, etc.).
* **`EditInstruction`**: An individual cut instruction:
  * `order: int`: Timeline position in the final video.
  * `source_file: str`: Which clip to cut from.
  * `source_start: float` / `source_end: float`: Cut bounds.
  * `script_section: str`: Target scene or beat name from the script.
  * `reason: str`: Editorial rationale for this cut.
* **`EditPlan`**: Holds `instructions: list[EditInstruction]`, warnings (`list[str]`), and a summary (`str`).
* **`ReviewIssue`**: Identifies a specific flaw:
  * `issue_type: str`: `missing_coverage`, `wrong_clip`, `bad_pacing`, `order_error`
  * `severity: str`: `critical`, `major`, `minor`
  * `description: str`: Detailed explanation of the compliance failure.
  * `affected_script_section: str`: Script beat or scene reference.
  * `suggestion: str`: Actionable instructions for the AI planner on the next iteration.
* **`ReviewResult`**: The final iteration evaluation:
  * `score: int`: 0–100 calculated score.
  * `passed: bool`: True only if `score >= 80` AND zero critical issues.
  * `issues: list[ReviewIssue]`: List of detected issues.
  * `feedback_summary: str`: High-level summary of script compliance.
  * `iteration: int`: Current iteration count.
* **`StyleDimension`**: A measured qualitative/quantitative facet of video style:
  * `name: str`: Dimension identifier (`editing_rhythm`, `visual_storytelling`, `camera_dynamics`, `color_lighting`, `narrative_arc`, `hook_strategy`, `emotional_tone`, `audio_pacing`).
  * `label: str`: Human-readable label.
  * `value: str`: Concise assessment string (e.g., `"Fast-cut rhythmic montage, ~2.5s ASL"`).
  * `score: float`: Normalized intensity/presence score (0.0 to 1.0).
  * `notes: str`: Detailed directorial analysis.
* **`VideoStyle`**: Holistic multi-dimensional style profile:
  * `editing_rhythm`, `visual_storytelling`, `camera_dynamics`, `color_lighting`: Visual and temporal craft dimensions.
  * `narrative_arc`, `hook_strategy`, `emotional_tone`, `audio_pacing`: Storytelling and thematic dimensions.
  * `editing_metrics: dict`: Quantitative measurements (ASL, CPM, pacing classification, speech ratio, WPM, framing distributions).
  * `editing_rules: list[str]`: Concrete actionable guidelines to reproduce this editing aesthetic.
  * `to_prompt_text() -> str`: Formats profile for AI planner prompt injection.
  * `to_markdown_report() -> str`: Generates complete executive style dossier.
  * `save_json(path)` / `load_json(path)`: Export/import methods.

---

## 4. Detailed Module Breakdown

### 4.1. Configuration & Health Check (`config.py`)

* **Class `Config`**:
  * `ollama_url`: Default `http://localhost:11434` (overridable via `OLLAMA_URL`).
  * `vision_model`: Default `qwen2.5vl:latest` (overridable via `EDI_VISION_MODEL`).
  * `llm_model`: Default `qwen3:latest` (overridable via `EDI_LLM_MODEL`).
  * `whisper_model`: Default `small` (overridable via `EDI_WHISPER_MODEL`).
  * `whisper_vad`: Boolean flag (default `True`) enabling voice activity filtering to ignore background noise.
  * `pass_threshold`: Minimum quality score to pass review (default `80`).
  * `crossfade`: Transition duration in seconds between concatenated clips (default `0.3`).
  * `temp_dir`: Temporary working directory for caches and frames (default `edi_temp`).
* **Binary Discovery (`find_ffmpeg`)**:
  * Scans system `PATH` via `shutil.which`.
  * On Windows, provides automated fallback discovery inside `%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*`.
* **Health Checking (`check_dependencies`)**:
  * Pings Ollama endpoint `/api/tags` and checks for active models.
  * Validates FFmpeg execution capability prior to running the pipeline.

---

### 4.2. Keyframe Extraction (`frame_extractor.py`)

* **Function `extract_frames(video_path, fps, out_dir)`**:
  * Calls FFmpeg via subprocess using:
    `ffmpeg -y -loglevel error -i <video> -vf fps=<fps> -q:v 2 <out_dir>/frame_%04d.jpg`
  * Obtains total video duration using `_get_duration(video_path)` via `ffprobe` format metadata:
    `ffprobe -v error -show_entries format=duration -of csv=p=0 <video>`
  * Returns an ordered list of `(timestamp: float, frame_path: str)` tuples.
* **Function `cleanup_frames(out_dir)`**: Safely unlinks temporary frame files between passes to minimize disk usage.

---

### 4.3. Speech Transcription (`transcriber.py`)

* **Function `transcribe(video_path, model_size, language, vad_filter, initial_prompt)`**:
  * Loads `faster_whisper.WhisperModel` with `device="cpu"` and `compute_type="int8"` for efficient local execution without requiring massive GPU VRAM.
  * Configures `vad_filter=True` (Silero VAD) to strip silent regions and non-vocal audio.
  * Captures word-level timestamps (`word_timestamps=True`).
  * Checks detected language confidence; if `probability < 0.65`, logs a warning suggesting manual language pinning via `--language`.

---

### 4.4. Vision Analysis & Timestamp Logger (`visual_analyzer.py`)

* **Function `analyze_frames(frames, model, output_file, video_name, verbose)`**:
  * Iterates over extracted frames, converts each image into base64, and sends it to Ollama's `/api/generate` endpoint.
  * Uses a prompt tuned for editorial metadata:
    > *"Describe this video frame in 1-2 concise sentences. Focus on: who/what is visible, specific action or motion taking place, camera framing (close-up, medium, wide/establishing shot), and the visual setting/mood."*
* **Outputs**:
  * `write_descriptions_to_file(...)`: Exports human-readable timestamp logs (`[HH:MM:SS] (X.Xs): description`) for each clip.
  * Can be run standalone as a CLI utility:
    ```bash
    python visual_analyzer.py clip.mp4 --output clip_descriptions.txt --fps 1
    ```

---

### 4.5. Semantic Scene Construction (`scene_builder.py`)

* **Boilerplate Filtering (`BOILERPLATE_WORDS` & `_content_words`)**:
  * Vision models naturally repeat words like *"frame", "shows", "captures", "shot", "camera"*. CutSense AI strips out 40+ boilerplate stop-words before computing similarity.
* **Similarity Clustering (`_similarity`)**:
  * Computes Jaccard keyword overlap of content words:
    $$\text{Overlap}(A, B) = \frac{|A \cap B|}{\max(|A|, |B|)}$$
  * Adjacent frames with overlap $\ge 0.42$ are grouped into single continuous scenes.
* **Audio Alignment & Mood Detection**:
  * Maps transcription segments to the scene's exact time span `[start_time, end_time]`.
  * Infers mood via keyword classification (`_infer_mood`): categorizes into `"bright"`, `"dark"`, `"tense"`, `"dramatic"`, `"calm"`, `"energetic"`, `"cheerful"`, `"somber"`, or `"neutral"`.

---

### 4.6. Edit Decision List (EDL) Planning (`ai_planner.py`)

* **Function `plan_edit(scenes, script, feedback, iteration, model)`**:
  * Formats the script and available scenes into a prompt for Ollama Qwen3.
  * Condenses micro-scenes using `_summarize_scenes` to fit within prompt context limits (`MAX_SCENES_FOR_PROMPT = 120`).
  * Injects previous iteration issues via the `feedback` parameter if in review loop $\gt 1$.
  * Requests structured JSON adhering to the `EditPlan` schema.
* **Resilience & Parsing (`_parse_response`)**:
  * Strips deep-thinking `<think>...</think>` tags produced by reasoning models.
  * Recovers JSON from markdown fences or bare curly braces.
  * **Regex Instruction Salvage**: If Ollama truncates mid-generation, extracts all completed `{ "order": ... }` blocks instead of crashing.
  * **Fuzzy Source Matching**: Normalizes filenames, stripping punctuation and extensions so that `"shot 1"`, `"shot_1.mp4"`, and `"vari/shot 1.mp4"` resolve to the exact physical file.
* **Keyword Fallback (`_keyword_fallback`)**:
  * If the LLM generates empty or invalid instructions, the deterministic narrative-beat engine maps known script topics to footage keywords (with vector store fallback), guaranteeing an edit plan is always produced.

---

### 4.7. Video RAG Vector Store & Semantic Retrieval (`vector_store.py`)

* **Class `FootageVectorStore`**:
  * Integrates ChromaDB with local dense vector embeddings (`nomic-embed-text:latest` via Ollama `/api/embed`).
  * **Batch Embedding (`get_embeddings_batch`)**: Emits chunked HTTP batch requests for high-speed indexing without per-scene network latency.
  * **Semantic Beat Retrieval (`retrieve_scenes`)**: Extracts narrative beats from the screenplay and retrieves the top-$K$ candidate footage scenes per beat.
  * **Early Script Coverage Audit (`audit_coverage`)**: Pre-emptively audits footage against script beats before planning or rendering. If the semantic distance exceeds `rag_distance_threshold` (0.40), flags the section as missing footage and prompts the user or generates a blank placeholder.
  * **Context-Window Scaling**: If raw footage contains hundreds of scenes (e.g., 30+ minutes or hours of video), RAG filters the scene pool down to the most relevant semantic matches, preventing prompt truncation and context overflow in the LLM.
  * **Grounding Prompts**: Injects semantic match recommendations directly into the LLM director prompt.

---

### 4.8. Video Rendering & Blank Placeholders (`video_editor.py`)

* **Function `render_video(source_videos, plan, output_path, crossfade)`**:
  * Uses `moviepy.VideoFileClip`, `moviepy.concatenate_videoclips`, and `moviepy.ColorClip`.
  * **Intentional Blank Screen Placeholders**: When an instruction has `source_file="__BLANK__"` or `is_placeholder=True`, dynamically generates a black placeholder clip matching the aspect ratio and frame rate of the existing footage (default 4.0s). This preserves the script's narrative pacing and voiceover alignment even when footage is missing.
  * Caches open `VideoFileClip` references across multiple cuts from the same source to avoid reopening files repeatedly.
  * **Duration Clamping**: Ensures cuts do not exceed the actual physical duration of the source media:
    ```python
    start_t = max(0.0, min(float(instr.source_start), max(0.0, total_dur - 0.5)))
    end_t = max(start_t + 0.5, min(float(instr.source_end), total_dur))
    ```
  * Exports standard H.264/AAC at 30 FPS (`threads=4`) with crossfades.

---

### 4.8. Autonomous Script Compliance Reviewer (`reviewer.py`)

* **Function `review_video(rendered_video, script, iteration, model, fps)`**:
  * Extracts frames from the *rendered* video at 1 FPS and passes them to the vision model.
  * Groups frames into a chronological timeline using `_format_rendered_timeline`.
  * Prompts Ollama with the original script and the rendered timeline to grade compliance.
* **Scoring Rubric & Safeguards (`_parse_response`)**:
  * **Chronological Order (35 pts)**: Critical penalty if timeline jumps backwards.
  * **Script Coverage (35 pts)**: Critical penalty if chapters or scenes from the script are absent.
  * **Visual Match (20 pts)**: Penalties for wrong or misleading footage.
  * **Pacing & Transitions (10 pts)**: Flags cuts that are too short or too long.
  * **Hard Enforcement Rules**:
    * If *any* issue is marked `critical` (`order_error`, `missing_coverage`, `wrong_clip`), **the score is capped at 65** and `passed` is forced to `False`.
    * Calculated penalties deduct 35 for critical, 15 for major, and 5 for minor issues.
    * Score must be $\ge 80$ to exit the review loop.
    * Feedback and actionable suggestions are appended to the next iteration's prompt.

---

### 4.9. Orchestration & Smart Caching (`main.py`)

* **Multi-Input Resolution (`expand_video_inputs`)**:
  * Accepts a list of individual files or whole directories (e.g. `./vari`), automatically collecting all supported video extensions (`.mp4`, `.mov`, `.avi`, `.mkv`, etc.).
* **File Modification Time (mtime) Caching**:
  * In `edi_temp/cache/`, stores JSON analysis indexed by `<clip_stem>_<fps>fps_<vision_model>.json`.
  * If the video file has not been modified since the last run, loads cached frame descriptions and skips vision re-inference.
* **Consolidated Description Output (`_write_consolidated_descriptions`)**:
  * Outputs `video_descriptions.txt`, detailing the timestamped breakdown of all clips in the project.

---

## 5. Execution Flags & CLI Reference

```bash
python main.py [video_paths...] [script] [OPTIONS]
```

### Positional Arguments
* `video_paths`: One or more paths to video files, or a folder containing video files (e.g. `./vari`).
* `script`: Either raw screenplay text in quotes or a path to a `.txt` file (e.g. `script.txt`).

### Options
| Flag | Type | Default | Description |
|:---|:---|:---|:---|
| `-o`, `--output` | `str` | `output.mp4` | Master rendered output video filename. |
| `--descriptions-file` | `str` | `video_descriptions.txt` | Path for the consolidated timestamp log. |
| `--no-descriptions-file` | `flag` | `False` | Disables writing the consolidated text description. |
| `--vision-model` | `str` | `qwen2.5vl:latest` | Ollama model tag for keyframe analysis. |
| `--llm-model` | `str` | `qwen3:latest` | Ollama model tag for EDL planning & review. |
| `--whisper-model` | `str` | `small` | faster-whisper model (`tiny`, `base`, `small`, `medium`). |
| `-l`, `--language` | `str` | `auto` | Spoken language ISO code (e.g. `en`, `hi`, `mr`). Auto-detects with VAD by default. |
| `--max-iterations` | `int` | `3` | Maximum loop attempts before finalizing. |
| `--threshold` | `int` | `80` | Minimum score required to pass review. |
| `--fps` | `int` | `1` | Keyframe extraction rate for vision analysis. |
| `--no-cache` | `flag` | `False` | Forces re-analysis even if cache file exists. |
| `--no-loop` | `flag` | `False` | Renders a single pass without entering review loop. |
| `--dry-run` | `flag` | `False` | Analyzes footage and outputs descriptions/plan without rendering video. |
| `-v`, `--verbose` | `flag` | `False` | Enables detailed frame-by-frame console logging. |

---

## 6. End-to-End Execution Walkthrough

### Typical Command
```bash
python main.py ./vari script.txt -o final_documentary.mp4 --verbose
```

### Pipeline Execution Lifecycle
1. **Dependency Verification**: Confirms FFmpeg and Ollama are reachable and healthy.
2. **Media Discovery**: Locates all video files inside `./vari/`.
3. **Clip Ingestion & Cache Check**:
   * For each clip: Extracts audio, transcribes with faster-whisper, and extracts frames at 1 FPS.
   * If cached in `edi_temp/cache/`, loads instant frame descriptions.
   * Otherwise, calls `qwen2.5vl` on each frame, creates `<clip_name>_descriptions.txt`, and caches the result.
4. **Scene Clustering**: Groups frames into scenes, links transcribed dialogue, and outputs `video_descriptions.txt`.
5. **Iteration 1**:
   * AI Planner (`qwen3`) builds an initial `EditPlan` following the script order.
   * MoviePy cuts and concatenates segments into `output.mp4`.
   * Reviewer extracts frames from `output.mp4` and grades it against `script.txt`.
6. **Refinement (if Score < 80)**:
   * Actionable feedback (missing scenes, out-of-order clips) is passed to Iteration 2.
   * Revised video is rendered to `output_iter2.mp4`.
   * Once score $\ge 80$ or max iterations is reached, processing halts and the final video is saved.

---

## 7. Testing & Quality Assurance

Unit tests are included to verify critical components:

* **Reviewer Safeguards Test** (`test_reviewer_safeguards.py`):
  ```bash
  python test_reviewer_safeguards.py
  ```
  Validates that hallucinations from the LLM (e.g., claiming a score of 85 despite a critical order error) are caught and score-capped programmatically.

* **Descriptions Test** (`test_descriptions.py`):
  ```bash
  python test_descriptions.py
  ```
  Verifies that timestamp formatting, file exports, and scene text conversions function properly without requiring a full video render.

* **Style Analyzer Test** (`test_style_analyzer.py`):
  ```bash
  python test_style_analyzer.py
  ```
  Verifies cinematic classification heuristics (shot scales, camera motion, lighting), quantitative editing metric calculation (ASL, CPM, speech density), LLM JSON response sanitization, and style profile serialization.

* **Dynamic Planner, Reviewer & Auto-Beat Test** (`test_dynamic_auto_beat.py`):
  ```bash
  python test_dynamic_auto_beat.py
  ```
  Verifies that the planner and reviewer have zero hardcoded script assumptions, and validates scriptless Auto-Beat story synthesis and timecode generation.

* **Web Studio UI Server Test** (`test_ui_server.py`):
  ```bash
  python test_ui_server.py
  ```
  Verifies FastAPI endpoints, static UI assets, path-traversal protection, style loading, media streaming, and uploads.

---

## 8. Video Editing & Storytelling Style Analyzer (`style_analyzer.py`)

### Overview
The Style Analyzer reverse-engineers the directorial identity and editing craft of any video:
1. **Quantitative Temporal Metrics**: Calculates Average Shot Length (ASL in seconds), cut density (Cuts Per Minute / CPM), median shot length, min/max cut durations, and speech coverage density.
2. **Visual & Camera Grammar**: Analyzes shot framing distributions (extreme close-up, close-up, medium shot, wide shot, extreme wide shot) and camera motion dynamics (static, handheld, pan/tilt, tracking/dolly, zoom).
3. **Narrative Architecture**: Employs the LLM to dissect narrative progression (acts, problem-solution, montage), hook strategy (first 3-5s opening dynamics), emotional trajectory, and dialogue pacing.
4. **Prescriptive Editing Rules**: Generates 3-5 concrete editorial rules for recreating the aesthetic.

### Usage
```bash
# Standalone analysis with terminal dashboard, JSON export, and Markdown dossier
python style_analyzer.py reference.mp4 --output style.json --report style_dossier.md

# Style-conditioned editing (Style Transfer)
python main.py ./raw_footage script.txt --style-video reference.mp4
# Or use pre-computed style profile
python main.py ./raw_footage script.txt --style-profile style.json
```
