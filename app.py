import math
import os
import subprocess
import tempfile
import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="SMARTLIB Desk Auditing System", layout="wide")

# 1. SMARTLIB target classes (COCO IDs)
SMARTLIB_CLASSES = {
    0: "person",
    24: "backpack",
    63: "laptop",
    73: "book",
}

# 2. Item-weighted exponential decay rates lambda (per minute)
ITEM_LAMBDA = {
    "laptop": 0.035,    # High return commitment (~28.4 min threshold)
    "backpack": 0.055,  # Moderate commitment (~18.1 min threshold)
    "book": 0.075,      # Lower commitment (~13.3 min threshold)
    "none": 0.110,      # Low-value placeholder (~9.0 min threshold)
}

STATE_COLORS = {
    "S0: Vacant": (180, 180, 180),         # Gray
    "S1: Occupied": (46, 204, 113),        # Green
    "S2: Temporarily Away": (0, 191, 255), # Amber
    "S3: Ghost-Reserved": (60, 76, 231),   # Red
}

DESK_PRESETS = {
    "Single Workstation (Portrait / Demo Clip)": {
        "DESK_1": [(0.12, 0.08), (0.80, 0.08), (0.96, 0.80), (0.12, 0.80)],
    },
    "Two Study Desks (Side-by-Side Library View)": {
        "DESK_1": [(0.03, 0.12), (0.48, 0.12), (0.48, 0.92), (0.03, 0.92)],
        "DESK_2": [(0.52, 0.12), (0.97, 0.12), (0.97, 0.92), (0.52, 0.92)],
    },
}


@st.cache_resource
def load_yolo_model():
    return YOLO("yolov8n.pt")


def blur_privacy_regions(frame: np.ndarray, detections: list) -> np.ndarray:
    """Irreversible Gaussian blurring of head/face regions in RAM."""
    safe = frame.copy()
    h, w = safe.shape[:2]
    for d in detections:
        if d["label"] == "person":
            x1, y1, x2, y2 = map(int, d["bbox"])
            hy2 = min(h, y1 + max(1, int((y2 - y1) * 0.32)))
            roi = safe[max(0, y1):hy2, max(0, x1):min(w, x2)]
            if roi.size > 0:
                safe[max(0, y1):hy2, max(0, x1):min(w, x2)] = cv2.GaussianBlur(roi, (41, 41), 30)
    return safe


def compute_ioa(bbox: tuple, poly: np.ndarray, shape: tuple) -> float:
    """Intersection-over-Area: Area(Box ∩ DeskPolygon) / Area(Box)."""
    h, w = shape[:2]
    x1, y1, x2, y2 = max(0, int(bbox[0])), max(0, int(bbox[1])), min(w, int(bbox[2])), min(h, int(bbox[3]))
    area = max(0, x2 - x1) * max(0, y2 - y1)
    if area == 0:
        return 0.0
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 1)
    return int(mask[y1:y2, x1:x2].sum()) / area


def evaluate_markov(labels: list, away_minutes: float, threshold: float = 0.37):
    has_person = "person" in labels
    items = [lbl for lbl in labels if lbl != "person"]
    if has_person:
        return "S1: Occupied", 0.0, 1.0, items
    if items:
        lam = min(ITEM_LAMBDA.get(i, 0.11) for i in items)
        p_ret = math.exp(-lam * away_minutes)
        state = "S3: Ghost-Reserved" if p_ret < threshold else "S2: Temporarily Away"
        return state, round(away_minutes, 1), round(p_ret, 3), items
    return "S0: Vacant", 0.0, 0.0, []


# --- UI Header & Sidebar ---
st.title("SMARTLIB: Smart Library Desk Auditing System")
st.caption("Real-Time Ghost-Booking Detection & Fair Seat Allocation via YOLOv8 + Item-Weighted Markov Modeling")

with st.sidebar:
    st.header("Calibration Settings")
    zone_choice = st.selectbox("Desk ROI Layout", list(DESK_PRESETS.keys()))
    conf_thresh = st.slider("YOLOv8 Confidence Threshold", 0.15, 0.75, 0.35, 0.05)
    evict_thresh = st.slider("Markov Eviction Threshold (τ)", 0.10, 0.70, 0.37, 0.02)

model = load_yolo_model()
active_zones = DESK_PRESETS[zone_choice]

tab_img, tab_vid = st.tabs(["Image Desk Audit", "Video Desk Audit"])

# --- TAB 1: IMAGE AUDIT ---
with tab_img:
    uploaded_img = st.file_uploader("Upload a study desk photo (.jpg, .png)", type=["jpg", "jpeg", "png"])
    sim_away = st.slider("Simulated Unattended Duration (Minutes)", 0.0, 35.0, 15.0, 0.5)

    if uploaded_img is not None:
        file_bytes = np.asarray(bytearray(uploaded_img.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        h, w = frame.shape[:2]

        results = model.predict(frame, conf=conf_thresh, classes=list(SMARTLIB_CLASSES.keys()), verbose=False)[0]
        dets = [
            {
                "label": SMARTLIB_CLASSES[int(b.cls[0])],
                "conf": float(b.conf[0]),
                "bbox": tuple(b.xyxy[0].tolist()),
            }
            for b in results.boxes
        ]

        annotated = blur_privacy_regions(frame, dets)
        telemetry_out = {}

        for d in dets:
            x1, y1, x2, y2 = map(int, d["bbox"])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 255, 255), 2)
            cv2.putText(annotated, f"{d['label']} {d['conf']:.2f}", (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        for d_id, norm_poly in active_zones.items():
            poly = np.array([[int(x * w), int(y * h)] for x, y in norm_poly], dtype=np.int32)
            assigned = [d["label"] for d in dets if compute_ioa(d["bbox"], poly, frame.shape) >= 0.50]
            state, away_m, p_ret, items = evaluate_markov(assigned, sim_away, evict_thresh)
            color = STATE_COLORS[state]

            cv2.polylines(annotated, [poly], True, color, 4)
            tx, ty = poly[0][0] + 10, poly[0][1] + 30
            cv2.putText(annotated, f"{d_id}: {state}", (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
            cv2.putText(annotated, f"Away: {away_m}m | P(ret): {p_ret}", (tx, ty + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            telemetry_out[d_id] = {
                "state": state,
                "simulated_away_minutes": away_m,
                "return_probability": p_ret,
                "detected_items": items,
            }

        col1, col2 = st.columns([3, 2])
        with col1:
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="SMARTLIB Audited Frame", use_container_width=True)
        with col2:
            st.subheader("Live Markov Telemetry")
            st.json(telemetry_out)

# --- TAB 2: VIDEO AUDIT ---
with tab_vid:
    uploaded_vid = st.file_uploader("Upload a desk video clip (.mp4, .mov)", type=["mp4", "mov", "avi"])
    time_scale = st.slider("Time Acceleration (Simulated Minutes per Video Second)", 1.0, 10.0, 4.0, 0.5)

    if uploaded_vid is not None and st.button("Run SMARTLIB Video Audit", type="primary"):
        with st.spinner("Running YOLOv8 detection, RAM privacy blurring, and Markov state tracking..."):
            t_in = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_vid.name)[1])
            t_in.write(uploaded_vid.read())
            t_in.close()

            cap = cv2.VideoCapture(t_in.name)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            raw_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
            final_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
            writer = cv2.VideoWriter(raw_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

            primary_id = next(iter(active_zones))
            poly = np.array([[int(x * w), int(y * h)] for x, y in active_zones[primary_id]], dtype=np.int32)

            away_min = 0.0
            dt_min = (1.0 / fps) * time_scale
            logs = []
            last_state = None
            idx = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                results = model.predict(frame, conf=conf_thresh, classes=list(SMARTLIB_CLASSES.keys()), verbose=False)[0]
                dets = [
                    {
                        "label": SMARTLIB_CLASSES[int(b.cls[0])],
                        "conf": float(b.conf[0]),
                        "bbox": tuple(b.xyxy[0].tolist()),
                    }
                    for b in results.boxes
                ]

                annotated = blur_privacy_regions(frame, dets)
                assigned = [d["label"] for d in dets if compute_ioa(d["bbox"], poly, frame.shape) >= 0.50]

                if "person" in assigned:
                    away_min = 0.0
                elif assigned:
                    away_min += dt_min
                else:
                    away_min = 0.0

                state, away_m, p_ret, items = evaluate_markov(assigned, away_min, evict_thresh)
                color = STATE_COLORS[state]

                for d in dets:
                    x1, y1, x2, y2 = map(int, d["bbox"])
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 255, 255), 2)

                cv2.polylines(annotated, [poly], True, color, 4)
                cv2.rectangle(annotated, (15, 15), (w - 15, 115), (20, 20, 20), -1)
                cv2.putText(annotated, f"{primary_id} | {state}", (30, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(annotated, f"Sim Away: {away_m:.1f}m | P(ret): {p_ret:.2f}", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2)

                if state != last_state:
                    logs.append(f"[{idx / fps:4.1f}s] {state} (Sim Away: {away_m:.1f}m, P_ret={p_ret:.2f})")
                    last_state = state

                writer.write(annotated)
                idx += 1

            cap.release()
            writer.release()

            subprocess.run(
                ["ffmpeg", "-y", "-i", raw_out, "-vcodec", "libx264", "-pix_fmt", "yuv420p", final_out],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            with open(final_out, "rb") as f:
                video_bytes = f.read()

            col_v, col_l = st.columns([3, 2])
            with col_v:
                st.video(video_bytes)
                st.download_button("Download Audited Video (.mp4)", video_bytes, file_name="smartlib_audited.mp4", mime="video/mp4")
            with col_l:
                st.subheader("Markov State Transitions")
                st.code("\n".join(logs) if logs else "No transitions logged.")
