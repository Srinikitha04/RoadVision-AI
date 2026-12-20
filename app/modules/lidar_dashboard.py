
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

SEQUENCE = (
    ROOT / "data" / "kitti_raw"
    / "2011_09_26"
    / "2011_09_26_drive_0005_sync"
)

LIDAR_DIR = (
    SEQUENCE / "velodyne_points" / "data"
)

CAMERA_DIR = (
    SEQUENCE / "image_02" / "data"
)


# ==========================================
# READ KITTI LIDAR POINT CLOUD
# ==========================================

def load_point_cloud(path):

    if not path.is_file():

        raise FileNotFoundError(path)

    raw = np.fromfile(
        path,
        dtype="<f4"
    )

    if raw.size == 0:

        raise ValueError(
            "Empty LiDAR file."
        )

    if raw.size % 4 != 0:

        raise ValueError(
            "Invalid KITTI point cloud format."
        )

    points = raw.reshape(-1, 4)

    valid = np.isfinite(
        points
    ).all(axis=1)

    return points[valid]


# ==========================================
# FILTER POINT CLOUD
# ==========================================

def filter_points(points, max_range, front_only):

    distance = np.hypot(
        points[:, 0],
        points[:, 1]
    )

    mask = distance <= max_range

    if front_only:

        mask &= points[:, 0] >= 0

    return points[mask]


# ==========================================
# REPRODUCIBLE SAMPLING
# ==========================================

def sample_points(points, max_points):

    if len(points) <= max_points:

        return points

    rng = np.random.default_rng(42)

    indices = rng.choice(
        len(points),
        size=max_points,
        replace=False
    )

    return points[indices]


# ==========================================
# POINT COLOR MODES
# ==========================================

def get_colors(points, color_mode):

    if color_mode == "Height":

        colors = points[:, 2]

        label = "Height (m)"

    elif color_mode == "Distance":

        colors = np.hypot(
            points[:, 0],
            points[:, 1]
        )

        label = "Planar range (m)"

    else:

        colors = points[:, 3]

        label = "Reflectance"

    return colors, label


# ==========================================
# 3D POINT CLOUD
# ==========================================

def create_3d_chart(points, colors, label):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter3d(
            x=points[:, 0],
            y=points[:, 1],
            z=points[:, 2],

            mode="markers",

            marker=dict(
                size=2,
                color=colors,
                colorscale="Viridis",
                opacity=0.85,

                colorbar=dict(
                    title=label
                )
            ),

            hovertemplate=(
                "Forward: %{x:.2f} m"
                "<br>Lateral: %{y:.2f} m"
                "<br>Height: %{z:.2f} m"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(

        template="plotly_dark",

        paper_bgcolor="#0F172A",

        height=580,

        margin=dict(
            l=0, r=0, t=30, b=0
        ),

        scene=dict(

            xaxis_title="Forward (m)",

            yaxis_title="Lateral (m)",

            zaxis_title="Height (m)",

            aspectmode="data",

            bgcolor="#111827",

            camera=dict(
                eye=dict(
                    x=1.4,
                    y=-1.7,
                    z=1.1
                )
            )
        )
    )

    return fig


# ==========================================
# BIRD'S-EYE VIEW CHART
# ==========================================

def create_bev_chart(points, colors, label):

    fig = go.Figure()

    fig.add_trace(
        go.Scattergl(

            x=points[:, 1],

            y=points[:, 0],

            mode="markers",

            marker=dict(
                size=3,
                color=colors,
                colorscale="Viridis",
                opacity=0.8,

                colorbar=dict(
                    title=label
                )
            ),

            hovertemplate=(
                "Lateral: %{x:.2f} m"
                "<br>Forward: %{y:.2f} m"
                "<extra></extra>"
            )
        )
    )

    # Sensor origin

    fig.add_trace(
        go.Scatter(
            x=[0],
            y=[0],
            mode="markers",
            marker=dict(
                size=12,
                color="#EF4444",
                symbol="x"
            ),
            name="LiDAR origin"
        )
    )

    fig.update_layout(

        template="plotly_dark",

        height=580,

        paper_bgcolor="#0F172A",

        plot_bgcolor="#111827",

        xaxis_title="Lateral position (m)",

        yaxis_title="Forward position (m)",

        margin=dict(
            l=40, r=20, t=30, b=40
        )
    )

    fig.update_yaxes(
        scaleanchor="x",
        scaleratio=1
    )

    return fig


# ==========================================
# INTERACTIVE LIDAR DASHBOARD
# ==========================================

def render_lidar_dashboard():

    st.subheader(
        "Interactive 3D LiDAR Explorer"
    )

    st.caption(
        "Raw KITTI Velodyne point cloud visualization"
    )

    if not LIDAR_DIR.is_dir():

        st.error(
            f"LiDAR folder not found: {LIDAR_DIR}"
        )

        return

    files = sorted(
        LIDAR_DIR.glob("*.bin")
    )

    if not files:

        st.warning(
            "No LiDAR .bin files found."
        )

        return

    # ======================================
    # USER CONTROLS
    # ======================================

    col1, col2, col3 = st.columns(3)

    with col1:

        selected = st.selectbox(
            "Select LiDAR frame",
            files,

            format_func=lambda path: path.name,

            key="rv_lidar_frame"
        )

        color_mode = st.selectbox(
            "Point color",
            [
                "Height",
                "Distance",
                "Reflectance"
            ],
            key="rv_lidar_color"
        )

    with col2:

        max_range = st.slider(
            "Maximum planar range (m)",
            min_value=10,
            max_value=100,
            value=60,
            step=5,
            key="rv_lidar_range"
        )

        front_only = st.checkbox(
            "Front region only",
            value=False,
            key="rv_lidar_front"
        )

    with col3:

        max_points = st.slider(
            "Maximum displayed points",
            min_value=5000,
            max_value=30000,
            value=15000,
            step=5000,
            key="rv_lidar_density"
        )

        st.caption(
            "Display sampling reduces browser load."
        )

    # ======================================
    # LOAD AND PREPARE POINTS
    # ======================================

    try:

        points = load_point_cloud(selected)

        filtered = filter_points(
            points,
            max_range,
            front_only
        )

        sampled = sample_points(
            filtered,
            max_points
        )

    except Exception as error:

        st.error(
            f"LiDAR processing failed: {error}"
        )

        return

    if len(sampled) == 0:

        st.warning(
            "No points match the selected filters."
        )

        return

    colors, color_label = get_colors(
        sampled,
        color_mode
    )

    # ======================================
    # LIDAR METRICS
    # ======================================

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Available LiDAR frames",
        len(files)
    )

    col2.metric(
        "Valid source points",
        f"{len(points):,}"
    )

    col3.metric(
        "Filtered points",
        f"{len(filtered):,}"
    )

    col4.metric(
        "Displayed points",
        f"{len(sampled):,}"
    )

    st.divider()

    # ======================================
    # SYNCHRONIZED CAMERA FRAME
    # ======================================

    st.subheader(
        "Corresponding Camera Frame"
    )

    camera_path = None

    for extension in [
        ".png", ".jpg", ".jpeg"
    ]:

        candidate = (
            CAMERA_DIR
            / f"{selected.stem}{extension}"
        )

        if candidate.is_file():

            camera_path = candidate

            break

    if camera_path is not None:

        st.image(
            str(camera_path),

            caption=(
                f"Camera frame: {camera_path.name}"
            )
        )

        st.caption(
            "Camera and LiDAR paired by KITTI frame ID."
        )

    else:

        st.info(
            "Matching camera frame unavailable."
        )

    st.divider()

    # ======================================
    # INTERACTIVE VISUALIZATIONS
    # ======================================

    left, right = st.columns(2)

    with left:

        st.subheader("3D Point Cloud")

        fig3d = create_3d_chart(
            sampled,
            colors,
            color_label
        )

        st.plotly_chart(
            fig3d,
            key="rv_lidar_3d"
        )

        st.caption(
            "Drag to rotate. Scroll to zoom."
        )

    with right:

        st.subheader("Bird's-Eye View")

        bev = create_bev_chart(
            sampled,
            colors,
            color_label
        )

        st.plotly_chart(
            bev,
            key="rv_lidar_bev"
        )

        st.caption(
            "Top-down view in LiDAR coordinates."
        )

    # ======================================
    # STATISTICAL ANALYSIS
    # ======================================

    st.subheader(
        "Filtered Point Cloud Statistics"
    )

    ranges = np.hypot(
        filtered[:, 0],
        filtered[:, 1]
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Mean planar range",
        f"{ranges.mean():.2f} m"
    )

    col2.metric(
        "Maximum planar range",
        f"{ranges.max():.2f} m"
    )

    col3.metric(
        "Mean reflectance",
        f"{filtered[:, 3].mean():.3f}"
    )

    # ======================================
    # DATA TABLE AND EXPORT
    # ======================================

    df = pd.DataFrame(
        sampled,
        columns=[
            "Forward_X_m",
            "Lateral_Y_m",
            "Height_Z_m",
            "Reflectance"
        ]
    )

    df["Planar_Range_m"] = np.hypot(
        df["Forward_X_m"],
        df["Lateral_Y_m"]
    )

    st.subheader(
        "Point Cloud Data Preview"
    )

    st.dataframe(
        df.head(200).round(4),
        hide_index=True
    )

    st.download_button(

        label="Download Displayed Points CSV",

        data=df.round(5).to_csv(
            index=False
        ).encode("utf-8"),

        file_name=(
            f"{selected.stem}_lidar_sample.csv"
        ),

        mime="text/csv",

        key="rv_lidar_download"
    )

    st.success(
        "LiDAR visualization generated successfully."
    )

    st.caption(
        "Visualization uses sampled sensor-relative "
        "points. It is not an obstacle-clearance "
        "or driving-safety assessment."
    )


# ==========================================
# INTEGRATED LIDAR PAGE
# ==========================================

def render_lidar_page(module_explorer, folders):

    st.title(
        "LiDAR & Sensor Fusion"
    )

    live_tab, saved_tab = st.tabs([
        "Interactive 3D LiDAR",
        "Saved Fusion & BEV Outputs"
    ])

    with live_tab:

        render_lidar_dashboard()

    with saved_tab:

        module_explorer(
            "Saved LiDAR, Fusion & BEV Outputs",

            list(folders) + ["birds_eye_view"]
        )
