
from pathlib import Path
from io import BytesIO

import hashlib
import time

import streamlit as st
import pandas as pd
import numpy as np

from PIL import Image, ImageOps
from ultralytics import YOLO


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "yolov8n.pt"

DATA = (
    ROOT / "data" / "kitti_raw"
    / "2011_09_26"
    / "2011_09_26_drive_0005_sync"
    / "image_02" / "data"
)

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 25000000


# ==========================================
# CACHE YOLO MODEL
# ==========================================

@st.cache_resource(show_spinner=False)
def load_detector():

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(MODEL_PATH)

    return YOLO(str(MODEL_PATH))


# ==========================================
# LOAD IMAGE SAFELY
# ==========================================

def decode_image(raw_bytes):

    if len(raw_bytes) > MAX_IMAGE_BYTES:

        raise ValueError(
            "Image exceeds the 20 MB limit."
        )

    with Image.open(BytesIO(raw_bytes)) as source:

        if source.width * source.height > MAX_IMAGE_PIXELS:

            raise ValueError(
                "Image resolution exceeds the supported limit."
            )

        image = ImageOps.exif_transpose(source)

        return image.convert("RGB")


# ==========================================
# YOLO INFERENCE
# ==========================================

def run_detection(image, confidence, nms_iou):

    model = load_detector()

    start = time.perf_counter()

    result = model.predict(
        source=image,
        conf=confidence,
        iou=nms_iou,
        imgsz=640,
        device="cpu",
        verbose=False
    )[0]

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    records = []

    if result.boxes is not None:

        boxes = result.boxes.xyxy.cpu().numpy()

        scores = result.boxes.conf.cpu().numpy()

        classes = (
            result.boxes.cls
            .cpu()
            .numpy()
            .astype(int)
        )

        for index, (box, score, cls) in enumerate(
            zip(boxes, scores, classes),
            start=1
        ):

            x1, y1, x2, y2 = [
                float(value) for value in box
            ]

            records.append({
                "Detection ID": index,
                "Object": model.names[cls],
                "Class ID": cls,
                "Confidence (%)": round(
                    float(score) * 100, 2
                ),
                "X1": round(x1, 2),
                "Y1": round(y1, 2),
                "X2": round(x2, 2),
                "Y2": round(y2, 2),
                "Width (px)": round(x2 - x1, 2),
                "Height (px)": round(y2 - y1, 2)
            })

    columns = [
        "Detection ID",
        "Object",
        "Class ID",
        "Confidence (%)",
        "X1",
        "Y1",
        "X2",
        "Y2",
        "Width (px)",
        "Height (px)"
    ]

    df = pd.DataFrame(
        records,
        columns=columns
    )

    # YOLO plot returns a BGR image.
    # Convert it to RGB for Streamlit.

    annotated_bgr = result.plot()

    annotated_rgb = np.ascontiguousarray(
        annotated_bgr[:, :, ::-1]
    )

    output_image = Image.fromarray(
        annotated_rgb
    )

    buffer = BytesIO()

    output_image.save(
        buffer,
        format="JPEG",
        quality=95
    )

    return {
        "detections": df,
        "annotated_image": output_image,
        "image_bytes": buffer.getvalue(),
        "inference_ms": elapsed_ms
    }


# ==========================================
# CAMERA DASHBOARD
# ==========================================

def render_camera_dashboard():

    st.subheader(
        "Interactive YOLOv8n Object Detection"
    )

    st.caption(
        "Run on-demand object detection using "
        "KITTI camera frames or uploaded images."
    )

    if not MODEL_PATH.exists():

        st.error(
            "YOLOv8n model file is missing."
        )

        return

    settings, source_panel = st.columns([1, 2])

    with settings:

        source = st.radio(
            "Image source",
            [
                "KITTI Dataset",
                "Upload Image"
            ],
            key="rv_camera_source"
        )

        confidence = st.slider(
            "Confidence threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
            key="rv_camera_conf"
        )

        nms_iou = st.slider(
            "NMS IoU threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.45,
            step=0.05,
            key="rv_camera_iou"
        )

        st.caption(
            "Model: YOLOv8n | Device: CPU"
        )

    raw_bytes = None
    source_name = None

    with source_panel:

        if source == "KITTI Dataset":

            if not DATA.is_dir():

                st.warning(
                    "KITTI camera folder not found."
                )

                return

            files = sorted(
                p for p in DATA.iterdir()
                if p.suffix.lower() in {
                    ".png", ".jpg", ".jpeg"
                }
            )

            if not files:

                st.warning(
                    "No camera frames found."
                )

                return

            selected = st.selectbox(
                "Select KITTI frame",
                files,
                format_func=lambda p: p.name,
                key="rv_camera_frame"
            )

            try:

                raw_bytes = selected.read_bytes()

                source_name = selected.name

            except OSError as error:

                st.error(str(error))
                return

            st.caption(
                f"{len(files)} camera frames available"
            )

        else:

            uploaded = st.file_uploader(
                "Upload a road or traffic image",
                type=[
                    "png",
                    "jpg",
                    "jpeg",
                    "webp"
                ],
                key="rv_camera_upload"
            )

            if uploaded is not None:

                raw_bytes = uploaded.getvalue()

                source_name = uploaded.name

    if raw_bytes is None:

        st.info(
            "Select or upload an image to begin."
        )

        return

    try:

        image = decode_image(raw_bytes)

    except Exception as error:

        st.error(
            f"Unable to open image: {error}"
        )

        return

    image_signature = hashlib.sha256(
        raw_bytes
    ).hexdigest()

    current_key = (
        image_signature,
        float(confidence),
        float(nms_iou)
    )

    # Keep the result available when Streamlit reruns.
    # Clear stale results when input or settings change.

    if st.session_state.get(
        "rv_camera_result_key"
    ) != current_key:

        st.session_state.pop(
            "rv_camera_result",
            None
        )

    st.divider()

    if st.button(
        "Run Object Detection",
        type="primary",
        key="rv_run_detection"
    ):

        try:

            with st.spinner(
                "Running YOLOv8n detection..."
            ):

                output = run_detection(
                    image,
                    confidence,
                    nms_iou
                )

                st.session_state[
                    "rv_camera_result"
                ] = output

                st.session_state[
                    "rv_camera_result_key"
                ] = current_key

        except Exception as error:

            st.error(
                f"Detection failed: {error}"
            )

    result = st.session_state.get(
        "rv_camera_result"
    )

    left, right = st.columns(2)

    with left:

        st.markdown("**Original camera image**")

        st.image(
            image,
            caption=source_name
        )

    with right:

        st.markdown("**YOLO detection output**")

        if result is None:

            st.info(
                "Click Run Object Detection."
            )

        else:

            st.image(
                result["annotated_image"]
            )

    if result is None:

        return

    # ======================================
    # DETECTION METRICS
    # ======================================

    df = result["detections"]

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Detected objects",
        len(df)
    )

    col2.metric(
        "Unique classes",
        df["Object"].nunique()
    )

    mean_confidence = (
        f'{df["Confidence (%)"].mean():.2f}%'
        if not df.empty
        else "N/A"
    )

    col3.metric(
        "Mean confidence",
        mean_confidence
    )

    col4.metric(
        "Prediction time",
        f'{result["inference_ms"]:.1f} ms'
    )

    # ======================================
    # OBJECT ANALYTICS
    # ======================================

    if not df.empty:

        summary = (
            df.groupby("Object")
            .agg(
                Count=("Object", "size"),
                Mean_confidence=(
                    "Confidence (%)", "mean"
                )
            )
            .reset_index()
        )

        summary["Mean_confidence"] = (
            summary["Mean_confidence"].round(2)
        )

        st.subheader(
            "Object Class Distribution"
        )

        chart_col, table_col = st.columns(2)

        with chart_col:

            st.bar_chart(
                summary.set_index("Object")["Count"]
            )

        with table_col:

            st.dataframe(
                summary,
                hide_index=True
            )

    else:

        st.warning(
            "No objects detected at the selected threshold."
        )

    st.subheader(
        "Detailed Detection Results"
    )

    st.dataframe(
        df,
        hide_index=True
    )

    # ======================================
    # DOWNLOAD OUTPUTS
    # ======================================

    stem = Path(source_name).stem

    download_col1, download_col2 = st.columns(2)

    with download_col1:

        st.download_button(
            label="Download Detected Image",
            data=result["image_bytes"],
            file_name=f"{stem}_detected.jpg",
            mime="image/jpeg",
            key="rv_camera_download_image"
        )

    with download_col2:

        st.download_button(
            label="Download Detection CSV",
            data=df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name=f"{stem}_detections.csv",
            mime="text/csv",
            key="rv_camera_download_csv"
        )

    st.success(
        "Object detection completed successfully."
    )

    st.caption(
        "Detection confidence is a model score, "
        "not measured accuracy. "
        "Research demonstration only."
    )
