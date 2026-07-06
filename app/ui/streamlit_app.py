"""Streamlit MVP frontend.

Talks to the FastAPI backend over HTTP (``DSP_API_URL``, default
``http://localhost:8000``).  Run with::

    streamlit run app/ui/streamlit_app.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("DSP_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Dance Shorts Pipeline", page_icon="💃", layout="wide")


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def api() -> httpx.Client:
    return httpx.Client(base_url=API_URL, timeout=600.0)


def api_get(path: str, **params: Any) -> Any:
    with api() as client:
        resp = client.get(path, params={k: v for k, v in params.items() if v is not None})
        resp.raise_for_status()
        return resp.json()


def api_post(path: str, payload: dict | None = None, **kwargs: Any) -> Any:
    with api() as client:
        resp = client.post(path, json=payload, **kwargs)
        resp.raise_for_status()
        return resp.json()


def check_backend() -> bool:
    try:
        api_get("/health")
        return True
    except Exception:
        return False


def fmt_time(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes:02d}:{secs:02d}"


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def page_upload() -> None:
    st.header("1 · Upload / Select Video")

    tab_upload, tab_local = st.tabs(["Upload a file", "Use a local path"])
    with tab_upload:
        uploaded = st.file_uploader("Long dance video", type=["mp4", "mov", "mkv", "webm", "avi"])
        if uploaded is not None and st.button("Upload & inspect", type="primary"):
            with st.spinner("Uploading and inspecting..."):
                with api() as client:
                    resp = client.post(
                        "/videos/upload",
                        files={"file": (uploaded.name, uploaded.getvalue(), "video/mp4")},
                    )
                    resp.raise_for_status()
                    video = resp.json()
            st.session_state["video_id"] = video["id"]
            st.success(f"Inspected video #{video['id']}")

    with tab_local:
        path = st.text_input("Absolute path to a video file already on this machine")
        if path and st.button("Inspect local file", type="primary"):
            with st.spinner("Inspecting..."):
                video = api_post("/videos/register", {"path": path})
            st.session_state["video_id"] = video["id"]
            st.success(f"Inspected video #{video['id']}")

    st.divider()
    videos = api_get("/videos")
    if not videos:
        st.info("No videos yet — upload one above.")
        return

    options = {f"#{v['id']} · {v['filename']} ({v['status']})": v["id"] for v in videos}
    default_idx = 0
    if st.session_state.get("video_id") in options.values():
        default_idx = list(options.values()).index(st.session_state["video_id"])
    label = st.selectbox("Active video", list(options), index=default_idx)
    video_id = options[label]
    st.session_state["video_id"] = video_id

    video = api_get(f"/videos/{video_id}")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Duration", fmt_time(video["duration"]))
    c2.metric("Resolution", f"{video['width']}x{video['height']}")
    c3.metric("FPS", f"{video['fps']:.2f}")
    c4.metric("Audio", "yes" if video["has_audio"] else "no")
    c5.metric("Status", video["status"])

    if video["status"] == "analyzing":
        st.info("Analysis running... refresh in a moment.")
        if st.button("Refresh"):
            st.rerun()
    elif st.button("Start analysis", type="primary",
                   disabled=video["status"] == "analyzing"):
        api_post(f"/videos/{video_id}/analyze")
        st.success("Analysis started — see the Suggested Segments page.")


def page_segments() -> None:
    st.header("2 · Suggested Segments")
    video_id = st.session_state.get("video_id")
    if video_id is None:
        st.info("Select a video on the Upload page first.")
        return
    video = api_get(f"/videos/{video_id}")
    st.caption(f"Video #{video_id} · {video['filename']} · status: {video['status']}")

    if video["status"] == "analyzing":
        st.info("Analysis is still running.")
        if st.button("Refresh"):
            st.rerun()
        return
    if video["status"] == "failed":
        st.error(f"Analysis failed: {video.get('error')}")
        return

    segments = api_get(f"/videos/{video_id}/segments")
    if not segments:
        st.warning("No candidates yet — start the analysis on page 1.")
        return

    col_btn, col_note = st.columns([1, 3])
    with col_btn:
        if st.button("Generate AI previews (pink hair)"):
            api_post(f"/videos/{video_id}/previews")
            st.toast("Preview generation queued — refresh in a moment.")
    with col_note:
        st.caption("Extracts each segment's key moment and edits it via Qwen Image Edit.")

    selected: list[int] = st.session_state.setdefault("selected_segments", [])
    for seg in segments:
        with st.container(border=True):
            col_thumb, col_preview, col_body, col_pick = st.columns([1, 1, 3, 1])
            with col_thumb:
                mid = (seg["start_time"] + seg["end_time"]) / 2
                st.image(f"{API_URL}/videos/{video_id}/thumbnail?t={mid:.1f}",
                         caption="thumbnail")
            with col_preview:
                if seg.get("edited_frame_path"):
                    st.image(f"{API_URL}/segments/{seg['id']}/preview?kind=edited",
                             caption="AI preview (pink hair)")
                elif seg.get("keyframe_path"):
                    st.image(f"{API_URL}/segments/{seg['id']}/preview?kind=keyframe",
                             caption="key moment (edit pending)")
                elif seg.get("preview_error"):
                    st.caption(f"preview failed: {seg['preview_error'][:120]}")
                else:
                    st.caption("no AI preview yet")
            with col_body:
                st.markdown(
                    f"**Segment {seg['id']}** · {fmt_time(seg['start_time'])} → "
                    f"{fmt_time(seg['end_time'])} · {seg['duration']:.0f}s · "
                    f"**score {seg['total_score']:.1f}**"
                )
                st.caption(seg["reason"])
                st.progress(min(1.0, seg["total_score"] / 100.0))
                comp = (
                    f"motion {seg['motion_score']:.0f} · "
                    f"audio {seg['audio_energy_score'] if seg['audio_energy_score'] is not None else '—'} · "
                    f"visibility {seg['dancer_visibility_score']:.0f} · "
                    f"framing {seg['framing_score']:.0f} · "
                    f"quality {seg['visual_quality_score']:.0f}"
                )
                st.caption(comp)
            with col_pick:
                picked = st.checkbox("Select", value=seg["id"] in selected, key=f"pick_{seg['id']}")
                if picked and seg["id"] not in selected:
                    selected.append(seg["id"])
                elif not picked and seg["id"] in selected:
                    selected.remove(seg["id"])

    st.success(f"{len(selected)} segment(s) selected — configure them on the Render Settings page.")


def page_render_settings() -> None:
    st.header("3 · Render Settings")
    video_id = st.session_state.get("video_id")
    selected: list[int] = st.session_state.get("selected_segments", [])
    if video_id is None or not selected:
        st.info("Pick at least one segment on the Suggested Segments page.")
        return
    st.caption(f"Rendering segments {selected} of video #{video_id}")

    col1, col2 = st.columns(2)
    with col1:
        crop_mode = st.radio("Crop mode", ["full_body", "upper_body", "close_up"], index=0)
        zoom_enabled = st.toggle("Smooth zoom at the best movement moment", value=False)
        subtitles_enabled = st.toggle(
            "Word-by-word captions (uses the Whisper transcript)", value=False
        )
        resolution = st.selectbox("Output resolution", ["1080x1920", "720x1280"], index=0)
    with col2:
        templates: dict[str, str] = api_get("/templates")
        text_choice = st.selectbox(
            "Text overlay", ["(none)", *templates.values(), "Custom..."]
        )
        custom = st.text_input("Custom text") if text_choice == "Custom..." else ""
        position = st.radio("Text position", ["top", "center", "bottom"], index=2, horizontal=True)

    text = custom if text_choice == "Custom..." else ("" if text_choice == "(none)" else text_choice)
    out_w, out_h = (int(x) for x in resolution.split("x"))

    if st.button(f"Queue {len(selected)} render job(s)", type="primary"):
        for seg_id in selected:
            payload: dict[str, Any] = {
                "video_id": video_id,
                "segment_id": seg_id,
                "crop_mode": crop_mode,
                "output_width": out_w,
                "output_height": out_h,
            }
            if text:
                payload["overlay"] = {"text": text, "position": position}
            if zoom_enabled:
                payload["zoom"] = {"enabled": True}
            if subtitles_enabled:
                payload["subtitles"] = {"enabled": True}
            api_post("/renders", payload)
        st.session_state["selected_segments"] = []
        st.success("Render jobs queued — watch them on the Render Queue page.")


def page_render_queue() -> None:
    st.header("4 · Render Queue")
    video_id = st.session_state.get("video_id")
    renders = api_get("/renders", video_id=video_id)
    if not renders:
        st.info("No render jobs yet.")
        return

    auto = st.toggle("Auto-refresh while jobs run", value=True)
    for r in renders:
        with st.container(border=True):
            st.markdown(
                f"**Render {r['id']}** · segment {r['segment_id']} · {r['crop_mode']} · "
                f"status **{r['status']}**"
            )
            if r["status"] == "running":
                st.progress(min(1.0, r["progress"]), text=f"{100 * r['progress']:.0f}%")
            elif r["status"] == "failed":
                st.error(r.get("error") or "Unknown error")
            elif r["status"] == "done" and r.get("output_path"):
                st.caption(f"Output: `{r['output_path']}` · took {r['render_seconds']:.1f}s")
                out = Path(r["output_path"])
                if out.is_file():
                    st.video(str(out))
                else:
                    st.warning("Output file not accessible from the UI host.")

    if auto and any(r["status"] in ("queued", "running") for r in renders):
        time.sleep(2)
        st.rerun()


# ---------------------------------------------------------------------------

def main() -> None:
    st.sidebar.title("💃 Dance Shorts")
    if not check_backend():
        st.error(
            f"Backend not reachable at {API_URL}. Start it with "
            "`python -m app.cli api` (or set DSP_API_URL)."
        )
        return
    page = st.sidebar.radio(
        "Pages",
        ["Upload / Select Video", "Suggested Segments", "Render Settings", "Render Queue"],
    )
    if page == "Upload / Select Video":
        page_upload()
    elif page == "Suggested Segments":
        page_segments()
    elif page == "Render Settings":
        page_render_settings()
    else:
        page_render_queue()


main()
