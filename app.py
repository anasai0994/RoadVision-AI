import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

st.set_page_config(
    page_title="RoadVision AI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main {background: #0b1220;}
    [data-testid="stMetric"] {
        background: #111c2e;
        border: 1px solid #26364d;
        padding: 14px;
        border-radius: 12px;
    }
    .block-container {padding-top: 1.8rem; max-width: 1450px;}
    h1, h2, h3 {letter-spacing: -0.4px;}
    .small-muted {color: #9aa9bd; font-size: 0.9rem;}
</style>
""", unsafe_allow_html=True)

st.title("🚗 RoadVision AI")
st.caption("Vehicle detection, multi-object tracking and road-lane visualization")

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

def detect_lanes(frame):
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    mask = np.zeros_like(edges)
    polygon = np.array([[
        (int(width * 0.08), height - 1),
        (int(width * 0.42), int(height * 0.58)),
        (int(width * 0.58), int(height * 0.58)),
        (int(width * 0.92), height - 1)
    ]], dtype=np.int32)
    cv2.fillPoly(mask, polygon, 255)
    roi = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        roi, rho=1, theta=np.pi / 180, threshold=30,
        minLineLength=max(25, width // 35), maxLineGap=max(50, width // 12)
    )

    left_points, right_points = [], []
    if lines is not None:
        for line in lines:
            coords = np.asarray(line).reshape(-1)
            if len(coords) < 4:
                continue
            x1, y1, x2, y2 = map(float, coords[:4])
            if abs(x2 - x1) < 1:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if abs(slope) < 0.4:
                continue
            if slope < 0:
                left_points.extend([(x1, y1), (x2, y2)])
            else:
                right_points.extend([(x1, y1), (x2, y2)])

    overlay = frame.copy()

    def draw_lane(points):
        if len(points) < 2:
            return False
        pts = np.asarray(points, dtype=np.float32)
        fit = np.polyfit(pts[:, 1], pts[:, 0], 1)
        y_bottom, y_top = height - 1, int(height * 0.58)
        x_bottom = int(np.clip(np.polyval(fit, y_bottom), 0, width - 1))
        x_top = int(np.clip(np.polyval(fit, y_top), 0, width - 1))
        cv2.line(overlay, (x_bottom, y_bottom), (x_top, y_top),
                 (0, 255, 255), max(3, width // 160))
        return True

    left_found = draw_lane(left_points)
    right_found = draw_lane(right_points)
    return overlay, int(left_found) + int(right_found)

def process_video(input_path, output_path, confidence, imgsz, max_width, progress_callback=None):
    model = load_model()
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open the uploaded video. Try another MP4/AVI/MOV file.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    source_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if source_w <= 0 or source_h <= 0:
        cap.release()
        raise RuntimeError("The uploaded video has invalid dimensions.")

    scale = min(1.0, max_width / source_w)
    out_w = max(2, int(source_w * scale) // 2 * 2)
    out_h = max(2, int(source_h * scale) // 2 * 2)

    temp_avi = str(Path(output_path).with_suffix(".avi"))
    writer = cv2.VideoWriter(
        temp_avi, cv2.VideoWriter_fourcc(*"MJPG"), fps, (out_w, out_h)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create the intermediate video file.")

    tracked = {}
    max_lanes = 0
    processed = 0
    start = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            lane_frame, lane_count = detect_lanes(frame)

            results = model.track(
                source=frame,
                persist=True,
                classes=[2, 3, 5, 7],
                conf=confidence,
                imgsz=imgsz,
                tracker="bytetrack.yaml",
                verbose=False,
            )
            result = results[0]
            vehicle_frame = result.plot()
            annotated = cv2.addWeighted(vehicle_frame, 0.78, lane_frame, 0.22, 0)

            max_lanes = max(max_lanes, lane_count)
            if result.boxes is not None and result.boxes.id is not None:
                ids = result.boxes.id.cpu().numpy().astype(int)
                classes = result.boxes.cls.cpu().numpy().astype(int)
                for track_id, class_id in zip(ids, classes):
                    tracked[int(track_id)] = int(class_id)

            writer.write(annotated)
            processed += 1
            if progress_callback and (processed % 5 == 0 or processed == total_frames):
                progress_callback(processed, total_frames)

    finally:
        cap.release()
        writer.release()

    # Re-encode to browser-compatible MP4. Requires ffmpeg in the runtime.
    import subprocess
    import imageio_ffmpeg
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y", "-i", temp_avi, "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-an", output_path
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    try:
        os.remove(temp_avi)
    except OSError:
        pass
    if proc.returncode != 0 or not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        raise RuntimeError("MP4 conversion failed: " + proc.stderr[-1800:])

    class_names = {2: "Cars", 3: "Motorcycles", 5: "Buses", 7: "Trucks"}
    counts = {name: sum(1 for c in tracked.values() if c == cid)
              for cid, name in class_names.items()}
    stats = {
        "unique_vehicles": len(tracked),
        "vehicle_counts": counts,
        "max_lane_lines": max_lanes,
        "frames_processed": processed,
        "processing_seconds": round(time.time() - start, 2),
        "fps": round(float(fps), 2),
        "resolution": f"{out_w} × {out_h}",
    }
    return stats

with st.sidebar:
    st.header("⚙️ Analysis settings")
    confidence = st.slider("Detection confidence", 0.10, 0.90, 0.35, 0.05)
    imgsz = st.select_slider("YOLO image size", options=[320, 416, 512, 640], value=640)
    max_width = st.select_slider("Processing width", options=[640, 854, 1280, 1920], value=1280)
    st.divider()
    st.caption("Tip: smaller image size and processing width can make CPU processing faster.")

uploaded = st.file_uploader(
    "Upload a road video",
    type=["mp4", "mov", "avi", "mkv"],
    help="A front-facing road/dashcam video with visible lane markings works best."
)

if uploaded is None:
    st.info("Upload a video to begin. The app detects cars, motorcycles, buses and trucks, and overlays estimated lane markings.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Vehicle classes", "4")
    c2.metric("Lane method", "Canny + Hough")
    c3.metric("Detection model", "YOLOv8n")
else:
    st.video(uploaded)
    run = st.button("▶ Analyze video", type="primary", use_container_width=True)

    if run:
        suffix = Path(uploaded.name).suffix or ".mp4"
        with tempfile.TemporaryDirectory() as workdir:
            input_path = os.path.join(workdir, "input" + suffix)
            output_path = os.path.join(workdir, "RoadVision_Processed.mp4")
            with open(input_path, "wb") as f:
                f.write(uploaded.getbuffer())

            progress = st.progress(0, text="Preparing video...")
            status = st.empty()

            def update_progress(done, total):
                if total > 0:
                    progress.progress(min(done / total, 1.0),
                                      text=f"Processing frame {done} of {total}")
                status.write(f"Processed {done}/{total} frames")

            try:
                with st.spinner("Running YOLO vehicle tracking and lane detection..."):
                    stats = process_video(
                        input_path, output_path, confidence, imgsz, max_width,
                        progress_callback=update_progress
                    )

                st.success("Analysis completed.")
                st.subheader("📊 Analysis summary")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Unique vehicles", stats["unique_vehicles"])
                m2.metric("Max lane lines / frame", stats["max_lane_lines"])
                m3.metric("Frames processed", stats["frames_processed"])
                m4.metric("Processing time", f'{stats["processing_seconds"]} s')

                st.subheader("🚘 Vehicle breakdown")
                cols = st.columns(4)
                for col, (label, count) in zip(cols, stats["vehicle_counts"].items()):
                    col.metric(label, count)

                with open(output_path, "rb") as f:
                    st.session_state["roadvision_video_bytes"] = f.read()
                st.session_state["roadvision_stats"] = stats

            except Exception as e:
                st.error(f"Processing failed: {e}")
                st.exception(e)

if st.session_state.get("roadvision_video_bytes"):
    stats = st.session_state.get("roadvision_stats", {})
    st.subheader("🎬 Processed video")
    st.video(st.session_state["roadvision_video_bytes"])
    st.download_button(
        "⬇ Download processed video",
        data=st.session_state["roadvision_video_bytes"],
        file_name="RoadVision_Processed.mp4",
        mime="video/mp4",
        use_container_width=True
    )
    if stats:
        st.caption(f'Output: {stats.get("resolution", "—")} · Source FPS: {stats.get("fps", "—")}')
