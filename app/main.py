
import json

import streamlit as st
import pandas as pd
import plotly.express as px

from PIL import Image

from data_loader import (
    ROOT,
    OUTPUTS,
    MODULE_GROUPS,
    available_folders,
    list_artifacts,
    read_json,
    read_csv_preview,
    model_status,
    project_inventory,
    friendly_name,
    file_size_mb
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RoadVision AI",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🚘 RoadVision AI")

st.sidebar.caption(
    "Autonomous Driving Research Platform"
)

pages = [
    "Overview",
    *MODULE_GROUPS.keys(),
    "Reports & Data Explorer"
]

page = st.sidebar.radio(
    "Navigation",
    pages
)

st.sidebar.divider()

st.sidebar.subheader("System Status")

for name, status in model_status().items():

    if status:

        st.sidebar.success(
            f"{name}: Available"
        )

    else:

        st.sidebar.warning(
            f"{name}: Missing"
        )

st.sidebar.caption(
    "Research prototype — not a driving safety system."
)


# ==========================================
# SAFE IMAGE PREVIEW
# ==========================================

def show_image(path, caption=None):

    if not path.is_file():

        st.info(
            f"Image unavailable: {path.name}"
        )

        return

    try:

        with Image.open(path) as source:

            image = source.convert("RGB")

            image.thumbnail((2000, 1600))

            st.image(
                image,
                caption=caption or path.name
            )

    except Exception as error:

        st.warning(
            f"Unable to preview image: {error}"
        )


# ==========================================
# ARTIFACT PREVIEW
# ==========================================

def preview_artifact(path):

    try:

        suffix = path.suffix.lower()

        size = file_size_mb(path)

        st.caption(
            f"File: {path.name} | {size:.2f} MB"
        )

        if suffix in {
            ".png", ".jpg",
            ".jpeg", ".webp"
        }:

            show_image(path)

        elif suffix == ".csv":

            df = read_csv_preview(path)

            st.dataframe(
                df,
                hide_index=True
            )

            st.caption(
                "Preview limited to the first 200 rows."
            )

        elif suffix == ".json":

            if size <= 10:

                with path.open(
                    "r",
                    encoding="utf-8"
                ) as file:

                    st.json(json.load(file))

            else:

                st.info(
                    "JSON file is too large for preview."
                )

        elif suffix == ".txt":

            with path.open(
                "r",
                encoding="utf-8",
                errors="replace"
            ) as file:

                st.text(file.read(50000))

        elif suffix == ".mp4":

            if size <= 100:

                st.video(str(path))

                st.caption(
                    "Playback depends on browser codec support."
                )

            else:

                st.info(
                    "Video exceeds the preview size limit."
                )

        else:

            st.info(
                "Download this artifact to view it."
            )

        if size <= 25:

            st.download_button(
                label=f"Download {path.name}",
                data=path.read_bytes(),
                file_name=path.name,
                mime="application/octet-stream",
                key=f"download_{path}"
            )

        else:

            st.info(
                "Large artifact: open the original file "
                "from the local outputs folder."
            )

    except Exception as error:

        st.warning(
            f"Preview unavailable: {error}"
        )


# ==========================================
# GENERIC MODULE EXPLORER
# ==========================================

def module_explorer(title, folders):

    st.header(title)

    existing = set(
        available_folders()
    )

    valid_folders = [
        folder for folder in folders
        if folder in existing
    ]

    if not valid_folders:

        st.warning(
            "No completed output folders found."
        )

        return

    folder = st.selectbox(
        "Select module",
        valid_folders,
        format_func=friendly_name
    )

    files = list_artifacts(folder)

    col1, col2 = st.columns(2)

    col1.metric(
        "Available artifacts",
        len(files)
    )

    col2.metric(
        "Output status",
        "Available"
    )

    if not files:

        st.info(
            "No supported artifacts found."
        )

        return

    file_types = sorted({
        path.suffix.lower()
        for path in files
    })

    selected_type = st.selectbox(
        "Filter by file type",
        ["All"] + file_types
    )

    if selected_type != "All":

        files = [
            path for path in files
            if path.suffix.lower() == selected_type
        ]

    search = st.text_input(
        "Search output files"
    ).strip().lower()

    if search:

        files = [
            path for path in files
            if search in str(
                path.relative_to(
                    OUTPUTS / folder
                )
            ).lower()
        ]

    if not files:

        st.info(
            "No files match your search."
        )

        return

    files.sort(
        key=lambda path: (
            "dashboard" not in path.stem.lower(),
            "summary" not in path.stem.lower(),
            str(path)
        )
    )

    selected = st.selectbox(
        "Select output artifact",
        files,
        format_func=lambda path: str(
            path.relative_to(
                OUTPUTS / folder
            )
        )
    )

    st.divider()

    preview_artifact(selected)


# ==========================================
# OVERVIEW DASHBOARD
# ==========================================

def overview():

    st.title("RoadVision AI")

    st.subheader(
        "Intelligent Driving Perception & Analytics"
    )

    st.caption(
        "Camera perception | LiDAR | Sensor fusion | "
        "GIS | ADAS | Machine learning | Explainable AI"
    )

    robustness = read_json(
        "detection_robustness/robustness_summary.json"
    )

    adaptive = read_json(
        "adaptive_perception/adaptive_summary.json"
    )

    xai = read_json(
        "explainable_ai/xai_final_summary.json"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Source frames",
        robustness.get(
            "processed_frames", "N/A"
        )
    )

    col2.metric(
        "Environmental conditions",
        robustness.get(
            "conditions_tested", "N/A"
        )
    )

    col3.metric(
        "Net additional matches",
        adaptive.get(
            "net_additional_matches", "N/A"
        )
    )

    col4.metric(
        "SHAP explained samples",
        xai.get(
            "explained_samples", "N/A"
        )
    )

    inventory = project_inventory()

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Output modules",
        len(inventory)
    )

    col2.metric(
        "Available artifacts",
        int(
            inventory[
                "Available artifacts"
            ].sum()
        )
    )

    statuses = model_status()

    col3.metric(
        "Model artifacts available",
        f"{sum(statuses.values())}/{len(statuses)}"
    )

    st.divider()

    left, right = st.columns([3, 2])

    # ======================================
    # ADAPTIVE PERCEPTION CHART
    # ======================================

    with left:

        st.subheader(
            "Adaptive Perception Performance"
        )

        csv_path = (
            OUTPUTS
            / "adaptive_perception"
            / "adaptive_condition_summary.csv"
        )

        if csv_path.is_file():

            try:

                df = pd.read_csv(csv_path)

                required = {
                    "actual_condition",
                    "before_retention_pct",
                    "after_retention_pct"
                }

                if required.issubset(df.columns):

                    df["Condition"] = (
                        df["actual_condition"]
                        .map(friendly_name)
                    )

                    chart_data = df.rename(
                        columns={
                            "before_retention_pct":
                                "Before",

                            "after_retention_pct":
                                "Adaptive"
                        }
                    )

                    fig = px.bar(
                        chart_data,
                        x="Condition",
                        y=["Before", "Adaptive"],
                        barmode="group",

                        labels={
                            "value": "Retention (%)",
                            "variable": "Pipeline"
                        },

                        color_discrete_sequence=[
                            "#64748B",
                            "#38BDF8"
                        ]
                    )

                    fig.update_layout(
                        template="plotly_dark",
                        yaxis_range=[0, 105],
                        paper_bgcolor="#0F172A",
                        plot_bgcolor="#1E293B",
                        legend_title_text="",
                        xaxis_title=""
                    )

                    st.plotly_chart(fig)

                else:

                    st.warning(
                        "Required chart columns are missing."
                    )

            except Exception as error:

                st.warning(
                    f"Chart unavailable: {error}"
                )

        else:

            st.info(
                "Adaptive perception results unavailable."
            )

        st.caption(
            "Retention measures agreement with baseline "
            "detections, not ground-truth recall."
        )

    # ======================================
    # EXPLAINABLE AI SUMMARY
    # ======================================

    with right:

        st.subheader("Explainable AI")

        if xai:

            st.metric(
                "Explained objects",
                xai.get(
                    "explained_objects", "N/A"
                )
            )

            st.metric(
                "Occlusion records",
                xai.get(
                    "explanation_records", "N/A"
                )
            )

            if xai.get(
                "shap_additivity_verified"
            ):

                st.success(
                    "SHAP additivity verified"
                )

            if xai.get(
                "dashboard_verification_passed"
            ):

                st.success(
                    "XAI dashboard checks passed"
                )

        show_image(
            OUTPUTS
            / "explainable_ai"
            / "shap_global_importance.png",

            "Global SHAP feature importance"
        )

    st.divider()

    st.subheader(
        "Integrated Adaptive Perception Dashboard"
    )

    show_image(
        OUTPUTS
        / "adaptive_perception"
        / "adaptive_dashboard.png"
    )

    st.subheader(
        "Project Output Inventory"
    )

    st.dataframe(
        inventory,
        hide_index=True
    )

    st.warning(
        "Research limitations: synthetic conditions, "
        "no independent real-weather validation, "
        "and no driving-safety certification."
    )


# ==========================================
# CAMERA PERCEPTION PAGE - STEP 73
# ==========================================

def camera_page():

    from modules.camera_perception import (
        render_camera_dashboard
    )

    st.title(
        "Camera & Road Perception"
    )

    live_tab, saved_tab = st.tabs([
        "Interactive Object Detection",
        "Saved Research Outputs"
    ])

    with live_tab:

        render_camera_dashboard()

    with saved_tab:

        module_explorer(
            "Saved Camera & Road Outputs",

            MODULE_GROUPS[
                "Camera & Road Perception"
            ]
        )


# ==========================================
# REPORTS PAGE
# ==========================================

def reports():

    st.title("Reports & Data Explorer")

    inventory = project_inventory()

    st.dataframe(
        inventory,
        hide_index=True
    )

    st.download_button(
        label="Download Project Inventory CSV",

        data=inventory.to_csv(
            index=False
        ).encode("utf-8"),

        file_name=(
            "roadvision_project_inventory.csv"
        ),

        mime="text/csv",

        key="inventory_download"
    )

    st.divider()

    module_explorer(
        "Browse All Project Outputs",
        available_folders()
    )


# ==========================================
# APPLICATION ROUTER
# ==========================================

if page == "Overview":

    overview()

elif page == "Camera & Road Perception":

    camera_page()

elif page == 'LiDAR & Sensor Fusion':

    from modules.lidar_dashboard import render_lidar_page
    render_lidar_page(module_explorer, MODULE_GROUPS[page])

elif page == 'GIS & Cartography':

    from modules.research_analytics import render_gis_page
    render_gis_page(module_explorer, MODULE_GROUPS[page])

elif page == 'Object Tracking':

    from modules.research_analytics import render_tracking_page
    render_tracking_page(module_explorer, MODULE_GROUPS[page])

elif page == 'Annotation Quality':

    from modules.research_analytics import render_qa_page
    render_qa_page(module_explorer, MODULE_GROUPS[page])

elif page == 'ADAS Intelligence':

    from modules.research_analytics import render_adas_page
    render_adas_page(module_explorer, MODULE_GROUPS[page])

elif page == "Reports & Data Explorer":

    from modules.report_generator import render_reporting_page
    render_reporting_page(reports)

else:

    module_explorer(
        page,
        MODULE_GROUPS[page]
    )


# ==========================================
# FOOTER
# ==========================================

st.sidebar.divider()

st.sidebar.caption(
    "Developed by Sri Nikhitha"
)
