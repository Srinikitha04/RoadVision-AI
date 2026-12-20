
from io import BytesIO
from datetime import datetime

import json
import math

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from PIL import Image
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages

from data_loader import (
    OUTPUTS,
    project_inventory,
    model_status,
    friendly_name
)


# ==========================================
# SOURCE FILES
# ==========================================

SOURCES = {

    "robustness":
        "detection_robustness/robustness_summary.json",

    "robustness_table":
        "detection_robustness/robustness_condition_summary.csv",

    "recovery":
        "detection_recovery/recovery_condition_summary.csv",

    "adaptive":
        "adaptive_perception/adaptive_summary.json",

    "adaptive_table":
        "adaptive_perception/adaptive_condition_summary.csv",

    "xai":
        "explainable_ai/xai_final_summary.json",

    "gis":
        "gis_mapping/gis_frame_metrics.csv",

    "qa":
        "final_annotation_qa/qa_frame_review_queue.csv",

    "adas":
        "integrated_adas_research/integrated_adas_frame_metrics.csv",

    "tracks":
        "movement_trajectory_analysis/trajectory_tracks.csv",

    "motion":
        "movement_trajectory_analysis/motion_observations.csv"
}


DASHBOARDS = {

    "Adaptive Perception":
        "adaptive_perception/adaptive_dashboard.png",

    "Detection Robustness":
        "detection_robustness/robustness_dashboard.png",

    "Detection Recovery":
        "detection_recovery/recovery_dashboard.png",

    "Integrated Explainable AI":
        "explainable_ai/integrated_xai_dashboard.png",

    "GIS & Cartography":
        "gis_mapping/gis_dashboard.png",

    "Annotation Quality":
        "final_annotation_qa/final_annotation_qa_dashboard.png",

    "Integrated ADAS":
        "integrated_adas_research/integrated_adas_dashboard.png"
}


# ==========================================
# SAFE DATA LOADING
# ==========================================

def load_sources():

    data = {}
    status = []

    for key, relative in SOURCES.items():

        path = OUTPUTS / relative

        try:

            if path.suffix == ".json":

                with path.open(
                    "r",
                    encoding="utf-8"
                ) as file:

                    data[key] = json.load(file)

                if not isinstance(data[key], dict):

                    raise ValueError(
                        "Expected a JSON object."
                    )

            else:

                data[key] = pd.read_csv(
                    path,
                    dtype={
                        "frame_id": str,
                        "unique_id": str
                    }
                )

            status.append({
                "Source": relative,
                "Status": "Loaded"
            })

        except Exception as error:

            data[key] = (
                {}
                if path.suffix == ".json"
                else pd.DataFrame()
            )

            status.append({
                "Source": relative,
                "Status": f"Unavailable: {error}"
            })

    return data, status


def clean_value(value):

    if isinstance(value, np.generic):

        value = value.item()

    if isinstance(value, float):

        if not math.isfinite(value):

            return None

    return value


def safe_total(df, column):

    if column not in df.columns:

        return None

    values = pd.to_numeric(
        df[column],
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if values.empty:

        return None

    return int(values.sum())


def safe_unique(df, column):

    if column not in df.columns:

        return None

    return int(df[column].nunique())


def format_value(value):

    if value is None:

        return "N/A"

    if isinstance(value, (int, np.integer)):

        return f"{value:,}"

    if isinstance(value, (float, np.floating)):

        if not np.isfinite(value):

            return "N/A"

        if value.is_integer():

            return f"{int(value):,}"

        return f"{value:,.2f}"

    return str(value)


# ==========================================
# BUILD PROJECT METRICS
# ==========================================

def collect_metrics(data):

    inventory = project_inventory()

    robustness = data["robustness"]
    recovery = data["recovery"]
    adaptive = data["adaptive"]
    xai = data["xai"]
    gis = data["gis"]
    qa = data["qa"]
    adas = data["adas"]
    tracks = data["tracks"]
    motion = data["motion"]

    metrics = []

    def add(area, metric, value, source):

        metrics.append({
            "Area": area,
            "Metric": metric,
            "Value": clean_value(value),
            "Source": source
        })

    add(
        "Project",
        "Output folders",
        len(inventory),
        "Output inventory"
    )

    add(
        "Project",
        "Available artifacts",
        int(
            inventory[
                "Available artifacts"
            ].sum()
        ),
        "Output inventory"
    )

    add(
        "Project",
        "Model files available",
        sum(model_status().values()),
        "Model inventory"
    )

    add(
        "Robustness",
        "Source camera frames",
        robustness.get("processed_frames"),
        SOURCES["robustness"]
    )

    add(
        "Robustness",
        "Environmental conditions",
        robustness.get("conditions_tested"),
        SOURCES["robustness"]
    )

    add(
        "Robustness",
        "Inference runs",
        robustness.get("total_inference_runs"),
        SOURCES["robustness"]
    )

    add(
        "Recovery",
        "Recovered baseline matches",
        safe_total(recovery, "recovered"),
        SOURCES["recovery"]
    )

    add(
        "Recovery",
        "Lost baseline matches",
        safe_total(recovery, "lost"),
        SOURCES["recovery"]
    )

    add(
        "Recovery",
        "Net additional matches",
        safe_total(recovery, "net_gain"),
        SOURCES["recovery"]
    )

    add(
        "Adaptive",
        "Held-out classifier frames",
        adaptive.get("evaluated_frames"),
        SOURCES["adaptive"]
    )

    add(
        "Adaptive",
        "Synthetic classifier accuracy (%)",
        adaptive.get("classifier_accuracy_pct"),
        SOURCES["adaptive"]
    )

    add(
        "Adaptive",
        "Net additional matches",
        adaptive.get("net_additional_matches"),
        SOURCES["adaptive"]
    )

    add(
        "Adaptive",
        "Mean pipeline latency (ms)",
        adaptive.get("mean_pipeline_ms"),
        SOURCES["adaptive"]
    )

    add(
        "Tracking",
        "Distinct track IDs",
        safe_unique(tracks, "unique_id"),
        SOURCES["tracks"]
    )

    add(
        "Tracking",
        "Motion observations",
        len(motion) if not motion.empty else None,
        SOURCES["motion"]
    )

    add(
        "GIS",
        "Mapping frames",
        safe_unique(gis, "frame_id"),
        SOURCES["gis"]
    )

    add(
        "GIS",
        "Local feature records",
        safe_total(gis, "local_features"),
        SOURCES["gis"]
    )

    add(
        "GIS",
        "Geographic feature records",
        safe_total(gis, "geographic_features"),
        SOURCES["gis"]
    )

    add(
        "Annotation QA",
        "Integrity flags",
        safe_total(qa, "integrity_flags"),
        SOURCES["qa"]
    )

    add(
        "Annotation QA",
        "Review flags",
        safe_total(qa, "review_flags"),
        SOURCES["qa"]
    )

    add(
        "ADAS",
        "Integrated observations",
        safe_total(adas, "observations"),
        SOURCES["adas"]
    )

    add(
        "ADAS",
        "Supported near observations",
        safe_total(adas, "supported_near"),
        SOURCES["adas"]
    )

    add(
        "ADAS",
        "Supported closing observations",
        safe_total(adas, "supported_closing"),
        SOURCES["adas"]
    )

    add(
        "ADAS",
        "Available range proxies",
        safe_total(adas, "available_proxies"),
        SOURCES["adas"]
    )

    add(
        "Explainable AI",
        "SHAP explained samples",
        xai.get("explained_samples"),
        SOURCES["xai"]
    )

    add(
        "Explainable AI",
        "Explained objects",
        xai.get("explained_objects"),
        SOURCES["xai"]
    )

    add(
        "Explainable AI",
        "Occlusion records",
        xai.get("explanation_records"),
        SOURCES["xai"]
    )

    return metrics


# ==========================================
# PDF REPORT GENERATION
# ==========================================

def generate_pdf(metrics, data, status, selected):

    buffer = BytesIO()

    generated = datetime.now().strftime(
        "%Y-%m-%d %H:%M"
    )

    page_number = 0

    def new_page(title):

        nonlocal page_number

        page_number += 1

        fig = Figure(
            figsize=(11.69, 8.27),
            facecolor="#FFFFFF"
        )

        fig.text(
            0.05, 0.95,
            "ROADVISION AI",
            fontsize=13,
            fontweight="bold",
            color="#0369A1"
        )

        fig.text(
            0.05, 0.89,
            title,
            fontsize=23,
            fontweight="bold",
            color="#0F172A"
        )

        fig.text(
            0.05, 0.035,
            "Sri Nikhitha | Research prototype",
            fontsize=9,
            color="#64748B"
        )

        fig.text(
            0.95, 0.035,
            str(page_number),
            ha="right",
            fontsize=9,
            color="#64748B"
        )

        return fig

    def add_chart(pdf, df, title, condition_col, columns):

        fig = new_page(title)

        ax = fig.add_axes([
            0.23, 0.19, 0.70, 0.61
        ])

        required = {
            condition_col,
            *columns.keys()
        }

        if (
            df.empty
            or not required.issubset(df.columns)
        ):

            ax.axis("off")

            ax.text(
                0.5, 0.5,
                "Required source data unavailable.",
                ha="center"
            )

        else:

            labels = [

                friendly_name(value)

                for value in df[
                    condition_col
                ].astype(str)
            ]

            y = np.arange(len(labels))

            width = 0.65 / len(columns)

            colors = [
                "#64748B",
                "#0891B2",
                "#16A34A"
            ]

            for i, (column, name) in enumerate(
                columns.items()
            ):

                values = pd.to_numeric(
                    df[column],
                    errors="coerce"
                ).to_numpy(dtype=float)

                offset = (
                    i - (len(columns) - 1) / 2
                ) * width

                ax.barh(

                    y + offset,

                    values,

                    height=width,

                    color=colors[i % len(colors)],

                    label=name
                )

            ax.set_yticks(y)
            ax.set_yticklabels(labels)
            ax.invert_yaxis()
            ax.set_xlim(0, 105)
            ax.set_xlabel("Baseline retention (%)")

            ax.grid(
                axis="x",
                alpha=0.2
            )

            ax.legend(
                loc="lower right"
            )

        fig.text(
            0.05, 0.10,
            "Baseline consistency on synthetic perturbations; "
            "not ground-truth detection recall.",
            fontsize=10,
            color="#475569"
        )

        pdf.savefig(fig)

    with PdfPages(buffer) as pdf:

        # ==================================
        # PAGE 1 - PROJECT SUMMARY
        # ==================================

        fig = new_page(
            "Integrated Technical Summary"
        )

        fig.text(
            0.05, 0.84,
            "KITTI recorded-data research | "
            "Sequence 2011_09_26_drive_0005_sync",
            fontsize=11,
            color="#475569"
        )

        fig.text(
            0.05, 0.80,
            f"Generated: {generated}",
            fontsize=10,
            color="#64748B"
        )

        half = math.ceil(len(metrics) / 2)

        for index, item in enumerate(metrics):

            col = index // half
            row = index % half

            x = 0.05 + col * 0.49
            y = 0.75 - row * 0.044

            label = item["Metric"]

            if item["Area"] in [
                "Recovery",
                "Adaptive"
            ] and label == "Net additional matches":

                label = f"{item['Area']}: {label}"

            fig.text(
                x,
                y,
                label,
                fontsize=10,
                color="#334155"
            )

            fig.text(
                x + 0.43,
                y,
                format_value(item["Value"]),
                ha="right",
                fontsize=12,
                fontweight="bold",
                color="#0369A1"
            )

        fig.text(
            0.05, 0.10,
            "Metrics are collected from saved research outputs. "
            "Observation counts may include repeated objects.",
            fontsize=9,
            color="#475569"
        )

        pdf.savefig(fig)

        # ==================================
        # PAGES 2-4 - MODEL PERFORMANCE
        # ==================================

        add_chart(

            pdf,

            data["robustness_table"],

            "Environmental Detection Robustness",

            "condition",

            {
                "retention_pct": "Baseline retention"
            }
        )

        add_chart(

            pdf,

            data["recovery"],

            "Detection Recovery Performance",

            "condition",

            {
                "before_retention_pct": "Before",
                "after_retention_pct": "Enhanced"
            }
        )

        add_chart(

            pdf,

            data["adaptive_table"],

            "Adaptive Perception Performance",

            "actual_condition",

            {
                "before_retention_pct": "Before",
                "after_retention_pct": "Adaptive"
            }
        )

        # ==================================
        # OPTIONAL VISUAL EVIDENCE PAGES
        # ==================================

        for name in selected:

            path = OUTPUTS / DASHBOARDS[name]

            if not path.is_file():

                continue

            fig = new_page(name)

            ax = fig.add_axes([
                0.05, 0.10, 0.90, 0.73
            ])

            ax.axis("off")

            try:

                with Image.open(path) as source:

                    image = source.convert("RGB")

                    image.thumbnail((2000, 1600))

                    ax.imshow(image)

            except Exception as error:

                ax.text(
                    0.5, 0.5,
                    f"Preview unavailable: {error}",
                    ha="center"
                )

            pdf.savefig(fig)

        # ==================================
        # FINAL RESEARCH LIMITATIONS PAGE
        # ==================================

        fig = new_page(
            "Validation & Research Limitations"
        )

        limitations = [

            "Object detection robustness measures consistency "
            "against original predictions, not annotated ground truth.",

            "Environmental classification uses synthetic image "
            "conditions from one recorded KITTI sequence.",

            "Adaptive preprocessing policy has not undergone "
            "independent real-weather validation.",

            "Object track ranges and time-to-zero-range proxies "
            "do not establish collision probability or driving safety.",

            "GIS feature records may represent repeated observations, "
            "rather than unique HD-map objects.",

            "Annotation review flags require investigation; "
            "zero integrity flags do not imply perfect annotation accuracy.",

            "SHAP and occlusion sensitivity explain model output "
            "behavior but do not prove causal reasoning.",

            "This software is intended for offline research "
            "and portfolio demonstration."
        ]

        for i, line in enumerate(limitations):

            fig.text(
                0.05,
                0.79 - i * 0.071,
                f"• {line}",
                fontsize=10,
                color="#334155",
                wrap=True
            )

        loaded = sum(
            item["Status"] == "Loaded"
            for item in status
        )

        fig.text(
            0.05, 0.15,
            f"Research sources loaded: {loaded}/{len(status)}",
            fontsize=12,
            fontweight="bold",
            color="#0369A1"
        )

        fig.text(
            0.05, 0.09,
            "Detailed source paths are included in the companion CSV and JSON reports.",
            fontsize=10,
            color="#64748B"
        )

        pdf.savefig(fig)

    return buffer.getvalue()


# ==========================================
# REPORT DASHBOARD UI
# ==========================================

def report_dashboard():

    st.subheader(
        "Integrated Project Analytics"
    )

    data, status = load_sources()

    metrics = collect_metrics(data)

    table = pd.DataFrame(metrics)

    loaded = sum(
        item["Status"] == "Loaded"
        for item in status
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Research metrics",
        len(metrics)
    )

    c2.metric(
        "Sources loaded",
        f"{loaded}/{len(status)}"
    )

    c3.metric(
        "Report formats",
        3
    )

    if loaded != len(status):

        st.warning(
            "Some sources could not be loaded. "
            "Unavailable metrics will be reported as N/A."
        )

    with st.expander(
        "Source verification"
    ):

        st.dataframe(
            pd.DataFrame(status),
            hide_index=True
        )

    display = table.copy()

    display["Value"] = display[
        "Value"
    ].map(format_value)

    st.dataframe(
        display,
        hide_index=True
    )

    # ======================================
    # INTERACTIVE PERFORMANCE CHART
    # ======================================

    st.subheader(
        "Combined Detection Performance"
    )

    selection = st.selectbox(

        "Select an evaluation",

        [
            "Environmental Robustness",
            "Detection Recovery",
            "Adaptive Perception"
        ],

        key="rv_report_evaluation"
    )

    configs = {

        "Environmental Robustness": (
            "robustness_table",
            "condition",
            {
                "retention_pct": "Retention"
            }
        ),

        "Detection Recovery": (
            "recovery",
            "condition",
            {
                "before_retention_pct": "Before",
                "after_retention_pct": "Enhanced"
            }
        ),

        "Adaptive Perception": (
            "adaptive_table",
            "actual_condition",
            {
                "before_retention_pct": "Before",
                "after_retention_pct": "Adaptive"
            }
        )
    }

    key, condition, columns = configs[selection]

    df = data[key]

    required = {
        condition,
        *columns.keys()
    }

    if not df.empty and required.issubset(df.columns):

        chart = df[
            [condition] + list(columns)
        ].copy()

        chart[condition] = chart[condition].map(
            friendly_name
        )

        chart = chart.rename(columns=columns)

        for name in columns.values():

            chart[name] = pd.to_numeric(
                chart[name],
                errors="coerce"
            )

        fig = px.bar(

            chart,

            x=condition,

            y=list(columns.values()),

            barmode="group",

            template="plotly_dark",

            labels={
                condition: "Condition",
                "value": "Baseline retention (%)"
            },

            color_discrete_sequence=[
                "#64748B",
                "#38BDF8"
            ]
        )

        fig.update_yaxes(range=[0, 105])

        st.plotly_chart(
            fig,
            key="rv_report_chart"
        )

    else:

        st.info(
            "Evaluation data unavailable."
        )

    # ======================================
    # REPORT CONFIGURATION
    # ======================================

    st.divider()

    st.subheader(
        "Automated Technical Report"
    )

    available = [

        name for name, relative in DASHBOARDS.items()

        if (OUTPUTS / relative).is_file()
    ]

    selected = st.multiselect(

        "Include visual evidence pages",

        available,

        default=available[:3],

        key="rv_report_visuals"
    )

    if st.button(

        "Generate Technical PDF Report",

        type="primary",

        key="rv_generate_pdf"
    ):

        try:

            with st.spinner(
                "Generating RoadVision AI technical report..."
            ):

                st.session_state[
                    "rv_pdf_report"
                ] = generate_pdf(
                    metrics,
                    data,
                    status,
                    selected
                )

                st.session_state[
                    "rv_pdf_selection"
                ] = tuple(selected)

        except Exception as error:

            st.session_state.pop(
                "rv_pdf_report",
                None
            )

            st.error(
                f"Report generation failed: {error}"
            )

    # Clear outdated PDF if selected evidence changes.

    if st.session_state.get(
        "rv_pdf_selection"
    ) != tuple(selected):

        st.session_state.pop(
            "rv_pdf_report",
            None
        )

    c1, c2, c3 = st.columns(3)

    with c1:

        if "rv_pdf_report" in st.session_state:

            st.download_button(

                "Download PDF Report",

                data=st.session_state[
                    "rv_pdf_report"
                ],

                file_name=(
                    "RoadVision_AI_Technical_Report.pdf"
                ),

                mime="application/pdf",

                key="rv_download_pdf"
            )

            st.success("PDF ready")

    with c2:

        st.download_button(

            "Download Metrics CSV",

            data=table.to_csv(
                index=False
            ).encode("utf-8"),

            file_name=(
                "RoadVision_AI_Project_Metrics.csv"
            ),

            mime="text/csv",

            key="rv_download_metrics"
        )

    with c3:

        report = {

            "project": "RoadVision AI",

            "developer": "Sri Nikhitha",

            "metrics": metrics,

            "source_status": status,

            "ground_truth_validation": False,

            "real_weather_validation": False,

            "safety_validation": False
        }

        st.download_button(

            "Download Summary JSON",

            data=json.dumps(
                report,
                indent=4,
                allow_nan=False
            ),

            file_name=(
                "RoadVision_AI_Project_Summary.json"
            ),

            mime="application/json",

            key="rv_download_summary"
        )

    st.caption(
        "Report generation uses saved research results. "
        "It does not retrain models or modify the original data."
    )


# ==========================================
# APPLICATION PAGE
# ==========================================

def render_reporting_page(saved_reports):

    st.title("Reports & Data Explorer")

    report_tab, artifacts_tab = st.tabs([

        "Technical Report Generator",

        "Project Artifacts"
    ])

    with report_tab:

        report_dashboard()

    with artifacts_tab:

        saved_reports()
