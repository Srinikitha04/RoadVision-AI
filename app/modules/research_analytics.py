
import json

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from data_loader import OUTPUTS, friendly_name


# ==========================================
# COMMON DATA UTILITIES
# ==========================================

def read_table(relative_path, required=()):

    path = OUTPUTS / relative_path

    if not path.is_file():

        st.warning(f"Missing file: {path.name}")
        return None

    try:

        df = pd.read_csv(
            path,
            dtype={
                "frame_id": str,
                "unique_id": str
            }
        )

        missing = set(required) - set(df.columns)

        if missing:

            st.warning(
                f"Missing columns: {sorted(missing)}"
            )

            return None

        return df

    except Exception as error:

        st.error(f"Unable to load data: {error}")
        return None


def numeric(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )


def total(df, column):

    if column not in df.columns:

        return 0

    return int(
        numeric(df[column]).fillna(0).sum()
    )


def options_for(df, column):

    return sorted(
        df[column].dropna().astype(str).unique()
    )


def download_table(df, filename, key):

    st.download_button(

        label="Download Filtered CSV",

        data=df.to_csv(
            index=False
        ).encode("utf-8"),

        file_name=filename,

        mime="text/csv",

        key=key
    )


def plot_numeric_line(df, x, y, title, key):

    if x not in df.columns or y not in df.columns:

        return

    data = df[[x, y]].copy()

    data[x] = numeric(data[x])
    data[y] = numeric(data[y])

    data = data.dropna().sort_values(x)

    if data.empty:

        st.info(f"No valid values for {title}")
        return

    fig = px.line(
        data,
        x=x,
        y=y,
        markers=True,
        title=title,
        template="plotly_dark"
    )

    fig.update_traces(
        connectgaps=False
    )

    st.plotly_chart(fig, key=key)


# ==========================================
# GEOJSON GEOMETRY EXTRACTION
# ==========================================

def extract_geometry(geometry, lines, points):

    if not isinstance(geometry, dict):

        return

    kind = geometry.get("type")

    coords = geometry.get("coordinates") or []

    def valid_pair(pair):

        try:

            x = float(pair[0])
            y = float(pair[1])

            if np.isfinite(x) and np.isfinite(y):

                return x, y

        except (
            IndexError,
            TypeError,
            ValueError
        ):

            pass

        return None

    def add_line(sequence):

        clean = []

        for pair in sequence:

            point = valid_pair(pair)

            if point is not None:

                clean.append(point)

        if len(clean) >= 2:

            lines.append(clean)

    if kind == "Point":

        point = valid_pair(coords)

        if point is not None:

            points.append(point)

    elif kind == "MultiPoint":

        for pair in coords:

            point = valid_pair(pair)

            if point is not None:

                points.append(point)

    elif kind == "LineString":

        add_line(coords)

    elif kind in {
        "MultiLineString",
        "Polygon"
    }:

        for sequence in coords:

            add_line(sequence)

    elif kind == "MultiPolygon":

        for polygon in coords:

            for ring in polygon:

                add_line(ring)

    elif kind == "GeometryCollection":

        for child in geometry.get(
            "geometries", []
        ):

            extract_geometry(
                child,
                lines,
                points
            )


# ==========================================
# GIS & CARTOGRAPHY
# ==========================================

def gis_analytics():

    st.subheader(
        "Interactive Road Feature Explorer"
    )

    folder = OUTPUTS / "gis_mapping"

    layers = {
        "Road Segments": "road_segments.geojson",

        "Centerlines": "centerlines.geojson",

        "Lane Boundaries":
            "lane_boundary_lines.geojson",

        "Road Markings": "road_markings.geojson",

        "Surface Outlines":
            "surface_outlines.geojson",

        "Sensor Positions":
            "sensor_positions.geojson"
    }

    palette = [
        "#38BDF8",
        "#22C55E",
        "#F59E0B",
        "#F472B6",
        "#A78BFA",
        "#F8FAFC"
    ]

    chosen = st.multiselect(

        "Select road feature layers",

        list(layers),

        default=[
            "Centerlines",
            "Lane Boundaries",
            "Sensor Positions"
        ],

        key="rv_gis_layers"
    )

    fig = go.Figure()

    feature_counts = []

    for name in chosen:

        path = folder / layers[name]

        if not path.is_file():

            st.warning(
                f"Missing layer: {name}"
            )

            continue

        try:

            with path.open(
                "r",
                encoding="utf-8"
            ) as file:

                geojson = json.load(file)

            kind = geojson.get("type")

            if kind == "FeatureCollection":

                features = geojson.get(
                    "features", []
                )

            elif kind == "Feature":

                features = [geojson]

            else:

                features = [{
                    "geometry": geojson
                }]

            lines = []
            points = []

            for feature in features:

                if isinstance(feature, dict):

                    extract_geometry(
                        feature.get("geometry"),
                        lines,
                        points
                    )

            color = palette[
                list(layers).index(name)
            ]

            if lines:

                xs = []
                ys = []

                for line in lines:

                    xs.extend(
                        [p[0] for p in line] + [None]
                    )

                    ys.extend(
                        [p[1] for p in line] + [None]
                    )

                fig.add_trace(
                    go.Scattergl(

                        x=xs,
                        y=ys,

                        mode="lines",

                        name=name,

                        line=dict(
                            color=color,
                            width=2
                        )
                    )
                )

            if points:

                fig.add_trace(
                    go.Scattergl(

                        x=[p[0] for p in points],

                        y=[p[1] for p in points],

                        mode="markers",

                        name=f"{name} Points",

                        marker=dict(
                            color=color,
                            size=5
                        )
                    )
                )

            feature_counts.append({
                "Layer": name,
                "GeoJSON features": len(features),
                "Drawable lines": len(lines),
                "Points": len(points)
            })

        except Exception as error:

            st.warning(
                f"Unable to render {name}: {error}"
            )

    if len(fig.data) > 0:

        fig.update_layout(

            template="plotly_dark",

            height=650,

            paper_bgcolor="#0F172A",

            plot_bgcolor="#111827",

            xaxis_title="Longitude (degrees)",

            yaxis_title="Latitude (degrees)",

            legend_title_text="Road Features"
        )

        st.plotly_chart(
            fig,
            key="rv_gis_map"
        )

        st.caption(
            "Geographic coordinate visualization of "
            "exported GeoJSON layers. "
            "No external basemap or metric-distance analysis."
        )

    else:

        st.info(
            "Select an available road-feature layer."
        )

    if feature_counts:

        counts = pd.DataFrame(feature_counts)

        st.dataframe(
            counts,
            hide_index=True
        )

    # ======================================
    # GIS FRAME METRICS
    # ======================================

    df = read_table(

        "gis_mapping/gis_frame_metrics.csv",

        required=[
            "frame_id",
            "local_features",
            "geographic_features",
            "road_segments",
            "centerlines",
            "road_markings"
        ]
    )

    if df is None or df.empty:

        return

    st.divider()

    st.subheader(
        "Frame-wise Mapping Statistics"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Mapping frames",
        df["frame_id"].nunique()
    )

    c2.metric(
        "Local feature records",
        f'{total(df, "local_features"):,}'
    )

    c3.metric(
        "Geographic feature records",
        f'{total(df, "geographic_features"):,}'
    )

    metric = st.selectbox(

        "Select mapping metric",

        [
            "local_features",
            "geographic_features",
            "road_segments",
            "centerlines",
            "road_markings"
        ],

        format_func=friendly_name,

        key="rv_gis_metric"
    )

    plot_numeric_line(
        df,
        "frame_id",
        metric,
        friendly_name(metric),
        "rv_gis_frame_chart"
    )

    st.dataframe(
        df,
        hide_index=True
    )

    download_table(
        df,
        "gis_frame_metrics.csv",
        "rv_gis_download"
    )


# ==========================================
# OBJECT TRACKING ANALYTICS
# ==========================================

def tracking_analytics():

    st.subheader(
        "Individual Object Track Explorer"
    )

    tracks = read_table(

        "movement_trajectory_analysis/trajectory_tracks.csv",

        required=[
            "unique_id",
            "dominant_class",
            "observations"
        ]
    )

    motion = read_table(

        "movement_trajectory_analysis/motion_observations.csv",

        required=[
            "unique_id",
            "frame_id",
            "center_u",
            "center_v",
            "range_m",
            "time_s"
        ]
    )

    if tracks is None or motion is None:

        return

    if tracks.empty or motion.empty:

        st.info("No tracking records available.")
        return

    c1, c2 = st.columns(2)

    c1.metric(
        "Distinct track IDs",
        tracks["unique_id"].nunique()
    )

    c2.metric(
        "Motion observations",
        len(motion)
    )

    chosen_class = st.selectbox(

        "Object class",

        ["All"] + options_for(
            tracks,
            "dominant_class"
        ),

        key="rv_track_class"
    )

    subset = tracks.copy()

    if chosen_class != "All":

        subset = subset[
            subset["dominant_class"].astype(str)
            == chosen_class
        ]

    ids = options_for(
        subset,
        "unique_id"
    )

    if not ids:

        st.info("No tracks match this filter.")
        return

    track_id = st.selectbox(
        "Select track ID",
        ids,
        key="rv_track_id"
    )

    selected = motion[
        motion["unique_id"] == track_id
    ].copy()

    if selected.empty:

        st.info(
            "No motion observations for this track."
        )

        return

    selected["_frame_order"] = numeric(
        selected["frame_id"]
    )

    selected = selected.sort_values(
        "_frame_order"
    ).drop(columns="_frame_order")

    st.metric(
        "Selected track observations",
        len(selected)
    )

    image_path = selected.copy()

    image_path["center_u"] = numeric(
        image_path["center_u"]
    )

    image_path["center_v"] = numeric(
        image_path["center_v"]
    )

    image_path = image_path.dropna(
        subset=["center_u", "center_v"]
    )

    left, right = st.columns(2)

    with left:

        if not image_path.empty:

            fig = px.line(

                image_path,

                x="center_u",
                y="center_v",

                markers=True,

                title="Image-plane Track Path",

                template="plotly_dark",

                hover_data=["frame_id"],

                labels={
                    "center_u": "Horizontal pixel",
                    "center_v": "Vertical pixel"
                }
            )

            fig.update_yaxes(
                autorange="reversed"
            )

            st.plotly_chart(
                fig,
                key="rv_track_path"
            )

    with right:

        plot_numeric_line(
            selected,
            "time_s",
            "range_m",
            "Recorded Sensor Range",
            "rv_track_range"
        )

    st.caption(
        "Image-plane movement and sensor-relative "
        "range are not global vehicle trajectories."
    )

    st.dataframe(
        selected,
        hide_index=True
    )

    download_table(
        selected,
        f"track_{track_id}.csv",
        "rv_track_download"
    )


# ==========================================
# ANNOTATION QUALITY ANALYTICS
# ==========================================

def annotation_analytics():

    st.subheader(
        "Annotation Quality Review Dashboard"
    )

    modules = read_table(

        "final_annotation_qa/qa_module_results.csv",

        required=[
            "module",
            "integrity_flags",
            "review_flags",
            "status"
        ]
    )

    queue = read_table(

        "final_annotation_qa/qa_frame_review_queue.csv",

        required=[
            "frame_id",
            "integrity_flags",
            "review_flags",
            "priority"
        ]
    )

    issues = read_table(

        "final_annotation_qa/consolidated_annotation_issues.csv",

        required=[
            "frame_id",
            "source",
            "severity",
            "issue_code",
            "priority",
            "occurrences"
        ]
    )

    if modules is None or queue is None or issues is None:

        return

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "QA modules",
        len(modules)
    )

    c2.metric(
        "Reviewed frame records",
        len(queue)
    )

    c3.metric(
        "Integrity flags",
        total(queue, "integrity_flags")
    )

    c4.metric(
        "Review flags",
        total(queue, "review_flags")
    )

    st.subheader(
        "QA Module Results"
    )

    st.dataframe(
        modules,
        hide_index=True
    )

    if not modules.empty:

        chart = modules[
            ["module", "integrity_flags", "review_flags"]
        ].copy()

        for column in [
            "integrity_flags",
            "review_flags"
        ]:

            chart[column] = numeric(
                chart[column]
            ).fillna(0)

        fig = px.bar(

            chart,

            x="module",

            y=[
                "integrity_flags",
                "review_flags"
            ],

            barmode="group",

            template="plotly_dark",

            title="Validation Flags by Module"
        )

        st.plotly_chart(
            fig,
            key="rv_qa_chart"
        )

    st.divider()

    st.subheader(
        "Frame Review Queue"
    )

    priority = st.selectbox(

        "Frame review priority",

        ["All"] + options_for(
            queue,
            "priority"
        ),

        key="rv_qa_priority"
    )

    filtered_queue = queue.copy()

    if priority != "All":

        filtered_queue = filtered_queue[
            filtered_queue["priority"].astype(str)
            == priority
        ]

    st.dataframe(
        filtered_queue,
        hide_index=True
    )

    download_table(
        filtered_queue,
        "filtered_qa_review_queue.csv",
        "rv_qa_queue_download"
    )

    st.subheader(
        "Detailed Annotation Issues"
    )

    severity = st.selectbox(

        "Issue severity",

        ["All"] + options_for(
            issues,
            "severity"
        ),

        key="rv_qa_severity"
    )

    source = st.selectbox(

        "Issue source",

        ["All"] + options_for(
            issues,
            "source"
        ),

        key="rv_qa_source"
    )

    filtered = issues.copy()

    if severity != "All":

        filtered = filtered[
            filtered["severity"].astype(str)
            == severity
        ]

    if source != "All":

        filtered = filtered[
            filtered["source"].astype(str)
            == source
        ]

    c1, c2 = st.columns(2)

    c1.metric(
        "Matching issue rows",
        len(filtered)
    )

    c2.metric(
        "Issue occurrences",
        total(filtered, "occurrences")
    )

    st.dataframe(
        filtered,
        hide_index=True
    )

    download_table(
        filtered,
        "filtered_annotation_issues.csv",
        "rv_qa_issue_download"
    )

    st.caption(
        "Structural validation flags and review "
        "priorities do not establish annotation accuracy."
    )


# ==========================================
# INTEGRATED ADAS ANALYTICS
# ==========================================

def adas_analytics():

    st.subheader(
        "Recorded-data ADAS Research Analytics"
    )

    frames = read_table(

        "integrated_adas_research/integrated_adas_frame_metrics.csv",

        required=[
            "frame_id",
            "observations",
            "supported_near",
            "supported_closing",
            "available_proxies"
        ]
    )

    obs = read_table(

        "integrated_adas_research/integrated_adas_observations.csv",

        required=[
            "frame_id",
            "unique_id",
            "class",
            "range_m",
            "range_status",
            "time_s",
            "closing_rate_mps",
            "closing_category",
            "proxy_available",
            "time_to_zero_range_proxy_s",
            "proxy_category",
            "context_category"
        ]
    )

    if frames is None or obs is None:

        return

    if frames.empty or obs.empty:

        st.info(
            "No integrated ADAS records available."
        )

        return

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Frame observations",
        total(frames, "observations")
    )

    c2.metric(
        "Supported near observations",
        total(frames, "supported_near")
    )

    c3.metric(
        "Supported closing observations",
        total(frames, "supported_closing")
    )

    c4.metric(
        "Available range proxies",
        total(frames, "available_proxies")
    )

    st.caption(
        "Counts represent recorded observations, "
        "not necessarily unique road users."
    )

    metric = st.selectbox(

        "Frame-wise analysis",

        [
            "observations",
            "supported_near",
            "supported_closing",
            "available_proxies"
        ],

        format_func=friendly_name,

        key="rv_adas_metric"
    )

    plot_numeric_line(
        frames,
        "frame_id",
        metric,
        friendly_name(metric),
        "rv_adas_frame_chart"
    )

    st.divider()

    st.subheader(
        "Recorded Object Observation Explorer"
    )

    c1, c2 = st.columns(2)

    with c1:

        chosen_class = st.selectbox(

            "Object class",

            ["All"] + options_for(
                obs, "class"
            ),

            key="rv_adas_class"
        )

    with c2:

        status = st.selectbox(

            "Range evidence status",

            ["All"] + options_for(
                obs, "range_status"
            ),

            key="rv_adas_status"
        )

    filtered = obs.copy()

    if chosen_class != "All":

        filtered = filtered[
            filtered["class"].astype(str)
            == chosen_class
        ]

    if status != "All":

        filtered = filtered[
            filtered["range_status"].astype(str)
            == status
        ]

    st.metric(
        "Matching observations",
        len(filtered)
    )

    if filtered.empty:

        st.info("No matching observations.")
        return

    range_data = filtered.copy()

    range_data["range_m"] = numeric(
        range_data["range_m"]
    )

    range_data["frame_number"] = numeric(
        range_data["frame_id"]
    )

    range_data = range_data.dropna(
        subset=[
            "range_m", "frame_number"
        ]
    )

    if not range_data.empty:

        fig = px.scatter(

            range_data,

            x="frame_number",

            y="range_m",

            color="class",

            hover_data=[
                "unique_id",
                "range_status"
            ],

            template="plotly_dark",

            title="Recorded Object Ranges",

            labels={
                "frame_number": "Frame",
                "range_m": "Sensor range (m)"
            }
        )

        st.plotly_chart(
            fig,
            key="rv_adas_range"
        )

    # ======================================
    # INDIVIDUAL TRACK ANALYSIS
    # ======================================

    track_ids = options_for(
        filtered,
        "unique_id"
    )

    if track_ids:

        tid = st.selectbox(
            "Select an individual track",
            track_ids,
            key="rv_adas_track"
        )

        track = filtered[
            filtered["unique_id"] == tid
        ].copy()

        left, right = st.columns(2)

        with left:

            plot_numeric_line(

                track,

                "time_s",

                "closing_rate_mps",

                "Recorded Closing Rate (m/s)",

                "rv_adas_closing"
            )

        with right:

            proxy_mask = (
                track["proxy_available"]
                .astype(str)
                .str.strip()
                .str.lower()
                .isin(["true", "1", "1.0", "yes"])
            )

            available = track[
                proxy_mask
            ].copy()

            if available.empty:

                st.info(
                    "No available range proxy for this track."
                )

            else:

                plot_numeric_line(

                    available,

                    "time_s",

                    "time_to_zero_range_proxy_s",

                    "Time-to-zero-range Proxy (s)",

                    "rv_adas_proxy"
                )

    st.subheader(
        "Filtered ADAS Observations"
    )

    display_columns = [

        "frame_id",
        "unique_id",
        "class",
        "range_m",
        "range_status",
        "closing_rate_mps",
        "closing_category",
        "proxy_available",
        "time_to_zero_range_proxy_s",
        "proxy_category",
        "context_category"
    ]

    st.dataframe(

        filtered[display_columns],

        hide_index=True
    )

    download_table(
        filtered,
        "filtered_adas_observations.csv",
        "rv_adas_download"
    )

    st.warning(
        "Offline research only. Range, closing rate "
        "and time-to-zero-range proxies are not "
        "collision predictions, clearance estimates "
        "or driving-safety warnings."
    )


# ==========================================
# INTEGRATED PAGE ROUTERS
# ==========================================

def render_gis_page(module_explorer, folders):

    st.title("GIS & Cartography")

    tab1, tab2 = st.tabs([
        "Interactive GIS",
        "Saved Road Mapping Outputs"
    ])

    with tab1:

        gis_analytics()

    with tab2:

        module_explorer(
            "Saved GIS Outputs",
            folders
        )


def render_tracking_page(module_explorer, folders):

    st.title("Object Tracking")

    tab1, tab2 = st.tabs([
        "Track Analytics",
        "Saved Tracking Outputs"
    ])

    with tab1:

        tracking_analytics()

    with tab2:

        module_explorer(
            "Saved Tracking Outputs",
            folders
        )


def render_qa_page(module_explorer, folders):

    st.title("Annotation Quality")

    tab1, tab2 = st.tabs([
        "Interactive Annotation QA",
        "Saved Validation Outputs"
    ])

    with tab1:

        annotation_analytics()

    with tab2:

        module_explorer(
            "Saved QA Outputs",
            folders
        )


def render_adas_page(module_explorer, folders):

    st.title("ADAS Intelligence")

    tab1, tab2 = st.tabs([
        "Interactive ADAS Analytics",
        "Saved ADAS Outputs"
    ])

    with tab1:

        adas_analytics()

    with tab2:

        module_explorer(
            "Saved ADAS Outputs",
            folders
        )
