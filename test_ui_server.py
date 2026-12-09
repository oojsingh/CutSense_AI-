"""Unit and integration tests for the CutSense AI Studio Web UI & API server."""

from __future__ import annotations

import os
import sys

if sys.platform == "win32":
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from fastapi.testclient import TestClient

from ui_server import app

client = TestClient(app)


def test_index_and_static_assets():
    r = client.get("/")
    assert r.status_code == 200
    assert "CutSense AI Studio" in r.text
    assert "btn-preview-plan" in r.text
    assert "end-script-textarea" in r.text
    assert "post-edit-timeline-banner" in r.text
    assert "raw-audio-modal" in r.text
    assert "edit-raw-audio-mode" in r.text
    assert "style-reference-scenes" in r.text

    r_css = client.get("/static/styles.css")
    assert r_css.status_code == 200
    assert "--vermilion" in r_css.text

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    assert "startEditPipeline" in r_js.text
    assert "loadTimelineForVideo" in r_js.text
    assert "resolveKeepRawAudioChoice" in r_js.text
    print("✓ test_index_and_static_assets passed")


def test_health_endpoint():
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert "ffmpeg" in data
    assert "ollama" in data
    assert "models" in data and isinstance(data["models"], list)
    assert "config" in data and "vision_model" in data["config"]
    print("✓ test_health_endpoint passed")


def test_workspace_and_file_security():
    r = client.get("/api/workspace/files")
    assert r.status_code == 200
    ws = r.json()
    for key in ("folders", "videos", "audio", "scripts", "style_profiles", "outputs"):
        assert key in ws and isinstance(ws[key], list)

    # Read a workspace file if script.txt exists
    if os.path.isfile("script.txt"):
        r_read = client.get("/api/file/read", params={"path": "script.txt"})
        assert r_read.status_code == 200
        assert len(r_read.json()["content"]) > 0

    # Block path traversal outside workspace
    r_bad = client.get("/api/file/read", params={"path": "../../outside_secret.txt"})
    assert r_bad.status_code == 403

    r_bad_media = client.get("/api/media", params={"path": "../../outside_secret.mp4"})
    assert r_bad_media.status_code == 403
    print("✓ test_workspace_and_file_security passed")


def test_style_load_and_footage_cache():
    if os.path.isfile("output_style.json"):
        r_style = client.get("/api/style/load", params={"path": "output_style.json"})
        assert r_style.status_code == 200
        body = r_style.json()
        assert "style" in body and "markdown_report" in body

    r_scenes = client.get("/api/footage/scenes")
    assert r_scenes.status_code == 200
    sc_data = r_scenes.json()
    assert "total_scenes" in sc_data and "clips" in sc_data

    r_missing_job = client.get("/api/jobs/does_not_exist")
    assert r_missing_job.status_code == 404

    if os.path.isfile("output.mp4"):
        r_media = client.get("/api/media", params={"path": "output.mp4"}, headers={"Range": "bytes=0-1023"})
        assert r_media.status_code in (200, 206)
        assert len(r_media.content) > 0

    print("✓ test_style_load_and_footage_cache passed")


def test_script_upload_and_cleanup():
    sample_bytes = b"Scene 1: Test Upload\nWide shot of sunrise."
    r = client.post(
        "/api/upload",
        data={"kind": "script"},
        files={"file": ("_ui_test_script.txt", sample_bytes, "text/plain")},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["kind"] == "script"
    assert "Scene 1: Test Upload" in body["content"]
    uploaded_path = body["path"]
    if os.path.isfile(uploaded_path):
        os.remove(uploaded_path)
    print("✓ test_script_upload_and_cleanup passed")


def test_timeline_inspect_and_render():
    import time

    # Path traversal block check
    r_bad = client.get("/api/timeline/inspect", params={"path": "../../secret.mp4"})
    assert r_bad.status_code == 403

    if not os.path.isfile("final_video.mp4"):
        print("⚠ Skipping timeline inspect/render test (final_video.mp4 missing)")
        return

    r_insp = client.get("/api/timeline/inspect", params={"path": "final_video.mp4"})
    assert r_insp.status_code == 200
    insp = r_insp.json()
    assert insp["duration"] > 0
    assert len(insp["instructions"]) >= 2

    # Render a short 2-cut edited sequence (including scale & speed transform + blank placeholder + muted raw audio)
    out_rel = "edi_temp/_test_timeline_out.mp4"
    payload = {
        "output_path": out_rel,
        "keep_raw_audio": False,
        "instructions": [
            {
                "order": 1,
                "source_file": "final_video.mp4",
                "source_start": 0.0,
                "source_end": 1.2,
                "script_section": "Trimmed Cut 1",
                "reason": "Test trim + scale",
                "volume": 0.8,
                "speed": 1.0,
                "scale": 1.1,
            },
            {
                "order": 2,
                "source_file": "__BLANK__",
                "source_start": 0.0,
                "source_end": 1.0,
                "script_section": "Blank Spacer",
                "reason": "Test blank",
                "is_placeholder": True,
            },
        ],
    }
    r_ren = client.post("/api/timeline/render", json=payload)
    assert r_ren.status_code == 200
    job_id = r_ren.json()["job_id"]

    status = "queued"
    for _ in range(40):
        r_job = client.get(f"/api/jobs/{job_id}")
        assert r_job.status_code == 200
        j = r_job.json()
        status = j["status"]
        if status in ("completed", "failed"):
            assert status == "completed", f"Timeline render failed: {j.get('error')}"
            break
        time.sleep(0.5)

    assert status == "completed"
    assert os.path.isfile(out_rel) and os.path.getsize(out_rel) > 1000

    # Verify raw video audio was muted when keep_raw_audio=False
    from moviepy import VideoFileClip
    c_chk = VideoFileClip(out_rel)
    assert c_chk.audio is None
    c_chk.close()

    # Verify saved non-destructive EDL & end-video script persistence after editing
    r_plan = client.get("/api/timeline/plan", params={"path": out_rel})
    assert r_plan.status_code == 200
    plan_data = r_plan.json()
    assert plan_data["source"] == "saved_edl"
    assert len(plan_data["instructions"]) == 2
    assert plan_data["end_script"] and "Trimmed Cut 1" in plan_data["end_script"]

    # Verify live script regeneration from modified timeline cuts
    r_scr = client.post(
        "/api/timeline/script",
        json={"instructions": payload["instructions"], "script_text": "Custom narrative"},
    )
    assert r_scr.status_code == 200
    assert "Trimmed Cut 1" in r_scr.json()["end_script"]
    assert "Custom narrative" in r_scr.json()["end_script"]

    os.remove(out_rel)
    from ui_server import _plan_file_for_output
    pf = _plan_file_for_output(out_rel)
    if pf.is_file():
        pf.unlink()
    print("✓ test_timeline_inspect_and_render passed")


if __name__ == "__main__":
    test_index_and_static_assets()
    test_health_endpoint()
    test_workspace_and_file_security()
    test_style_load_and_footage_cache()
    test_script_upload_and_cleanup()
    test_timeline_inspect_and_render()
    print("\n🎉 ALL UI SERVER TESTS PASSED!")
