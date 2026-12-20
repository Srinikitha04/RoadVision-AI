from pathlib import Path
import csv
import json
import os
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

# ==========================================
# ROADVISION AI
# STEP 46 - INTEGRATED SENSOR FUSION DASHBOARD
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "outputs"

MULTI = OUT / "multiframe_sensor_fusion"

TRANSFORM = OUT / "coordinate_transformation"

PROJECTION = OUT / "advanced_lidar_projection"

ASSOCIATION = OUT / "yolo_lidar_association"

DISTANCE = OUT / "object_distance_estimation"

OUTPUT = OUT / "integrated_fusion_dashboard"

OUTPUT.mkdir(parents=True, exist_ok=True)

# ==========================================
# 1. LOAD PREVIOUS REPORTS
# ==========================================

def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


multi = read_json(
    MULTI / "summary.json"
)

transform = read_json(
    TRANSFORM / "transformation_report.json"
)

projection = read_json(
    PROJECTION / "projection_report.json"
)

association = read_json(
    ASSOCIATION / "association_report.json"
)

distance = read_json(
    DISTANCE / "distance_report.json"
)

frame_id = projection["frame_id"]

records = distance["objects"]

by_id = {
    row["object_id"]: row
    for row in records
}

# ==========================================
# 2. LOAD IMAGES AND POINT DATA
# ==========================================

def read_image(path):

    img = cv2.imread(str(path))

    if img is None:
        raise FileNotFoundError(str(path))

    return img


original = read_image(
    PROJECTION / "original_camera.png"
)

depth_overlay = read_image(
    PROJECTION / "depth_overlay.png"
)

colored_depth = read_image(
    PROJECTION / "colored_depth_map.png"
)

intensity_overlay = read_image(
    PROJECTION / "intensity_overlay.png"
)

yolo_image = read_image(
    ASSOCIATION / "yolo_detections.png"
)

fusion_image = read_image(
    ASSOCIATION / "yolo_lidar_fusion.png"
)

distance_image = read_image(
    DISTANCE / "distance_overlay.png"
)

depth_map = np.load(
    PROJECTION / "depth_map_meters.npy"
)

with np.load(
    PROJECTION / "projected_points.npz"
) as data:

    projected_xyz = data["lidar_xyz"]

    projected_frame = str(
        data["frame_id"].item()
    )

with np.load(
    DISTANCE / "distance_points.npz"
) as data:

    distance_xyz = data["lidar_xyz"]

    distance_ids = data["object_ids"]

    distance_frame = str(
        data["frame_id"].item()
    )

with (
    ASSOCIATION / "object_associations.csv"
).open(
    encoding="utf-8",
    newline=""
) as file:

    detection_rows = list(
        csv.DictReader(file)
    )

boxes_by_id = {
    int(row["object_id"]): row
    for row in detection_rows
}

# ==========================================
# 3. INTEGRATION VALIDATION
# ==========================================

checks = {
    "transformation_validation": bool(
        transform["validation_passed"]
    ),

    "same_frame": (
        Path(transform["frame"]).stem ==
        frame_id ==
        association["frame_id"] ==
        distance["frame_id"] ==
        projected_frame ==
        distance_frame
    ),

    "depth_map_shape": (
        depth_map.shape ==
        original.shape[:2]
    ),

    "projection_count": (
        np.count_nonzero(depth_map) ==
        len(projected_xyz) ==
        projection["final_projected_points"]
    ),

    "object_count": (
        len(records) ==
        len(detection_rows) ==
        association["detected_objects"] ==
        distance["total_detections"]
    ),

    "object_ids_consistent": (
        set(by_id) == set(boxes_by_id)
    ),

    "video_available": (
        MULTI / "fusion_video.mp4"
    ).is_file(),

    "previous_video_verified": bool(
        multi["video_verified"]
    ),

    "distance_points_count": (
        len(distance_xyz) ==
        len(distance_ids) ==
        sum(
            row["retained_points"]
            for row in records
        )
    ),

    "image_dimensions_consistent": all(
        img.shape == original.shape
        for img in [
            depth_overlay,
            colored_depth,
            intensity_overlay,
            yolo_image,
            fusion_image,
            distance_image
        ]
    )
}

print("\n========== INTEGRATION VALIDATION ==========")

for name, passed in checks.items():

    print(
        f"{name}: "
        f"{'PASSED' if passed else 'FAILED'}"
    )

if not all(checks.values()):

    raise RuntimeError(
        "Integration validation failed"
    )

# ==========================================
# 4. COMMON DASHBOARD SETTINGS
# ==========================================

plt.style.use("dark_background")

BACKGROUND = "#0b111a"
PANEL = "#111c29"

COLORS = {
    "supported_estimate": "#50ffa0",
    "provisional_estimate": "#ffa94d",
    "unavailable": "#aaaaaa"
}

STATUS_NAMES = {
    "supported_estimate": "Supported",
    "provisional_estimate": "Provisional",
    "unavailable": "Unavailable"
}


def show_image(ax, image, title):

    ax.imshow(
        cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )
    )

    ax.set_title(
        title,
        fontsize=12
    )

    ax.axis("off")


# ==========================================
# 5. CORRECT STEP 43 COLORBAR LAYOUT
# ==========================================

fig = plt.figure(
    figsize=(16, 8),
    facecolor=BACKGROUND,
    layout="constrained"
)

grid = fig.add_gridspec(
    2,
    3,
    width_ratios=[1, 1, 0.035]
)

ax1 = fig.add_subplot(grid[0, 0])
ax2 = fig.add_subplot(grid[0, 1])
ax3 = fig.add_subplot(grid[1, 0])
ax4 = fig.add_subplot(grid[1, 1])

# Dedicated colorbar area
# No overlap with camera image

cax = fig.add_subplot(grid[:, 2])

show_image(
    ax1,
    original,
    "Original Camera"
)

show_image(
    ax2,
    depth_overlay,
    "Camera Depth Projection"
)

show_image(
    ax3,
    colored_depth,
    "Sparse Depth Map"
)

show_image(
    ax4,
    intensity_overlay,
    "LiDAR Intensity"
)

scalar = plt.cm.ScalarMappable(
    cmap="turbo_r",
    norm=plt.Normalize(0, 60)
)

scalar.set_array([])

bar = fig.colorbar(
    scalar,
    cax=cax
)

bar.set_label(
    "Depth panels only: camera depth (m)"
)

fig.suptitle(
    "RoadVision AI | Clean Projection Dashboard",
    fontsize=19,
    fontweight="bold"
)

fig.savefig(
    OUTPUT / "clean_projection_dashboard.png",
    dpi=170,
    facecolor=BACKGROUND
)

plt.close(fig)

# ==========================================
# 6. CLEAN BIRD'S-EYE VIEW
# ==========================================

def draw_bev(ax):

    ax.set_facecolor(PANEL)

    x, y, z = projected_xyz.T

    mask = (
        (x > 0) &
        (x <= 45) &
        (np.abs(y) <= 20)
    )

    ax.scatter(
        -y[mask],
        x[mask],
        c="#617182",
        s=1,
        alpha=0.35
    )

    used_status = set()

    for row in records:

        object_id = row["object_id"]

        status = row["distance_status"]

        points = distance_xyz[
            distance_ids == object_id
        ]

        if not len(points):
            continue

        label = (
            STATUS_NAMES[status]
            if status not in used_status
            else None
        )

        ax.scatter(
            -points[:, 1],
            points[:, 0],
            s=6,
            color=COLORS[status],
            label=label
        )

        used_status.add(status)

    ax.scatter(
        0, 0,
        marker="+",
        c="white",
        s=70,
        label="LiDAR sensor"
    )

    ax.set_xlim(-20, 20)
    ax.set_ylim(0, 45)

    ax.set_aspect("equal")

    ax.set_xlabel("Lateral position (m)")
    ax.set_ylabel("Forward distance (m)")

    ax.set_title(
        "Bird's-eye View | Front 45 m",
        fontsize=12
    )

    ax.grid(alpha=0.12)

    ax.legend(
        loc="upper right",
        fontsize=8
    )


fig, ax = plt.subplots(
    figsize=(8, 8),
    facecolor=BACKGROUND,
    layout="constrained"
)

draw_bev(ax)

fig.savefig(
    OUTPUT / "clean_bev.png",
    dpi=170,
    facecolor=BACKGROUND
)

plt.close(fig)

# ==========================================
# 7. OBJECT RANGE CHART
# ==========================================

def draw_range_chart(ax):

    ax.set_facecolor(PANEL)

    estimated = sorted(
        [
            row for row in records
            if row["distance_m"] is not None
        ],
        key=lambda row: row["distance_m"]
    )[:15]

    if not estimated:

        ax.text(
            0.5, 0.5,
            "No usable range estimates",
            ha="center",
            va="center",
            transform=ax.transAxes
        )

        ax.set_axis_off()

        return

    labels = [
        f"ID{row['object_id']:02d} {row['class']}"
        for row in estimated
    ]

    values = [
        row["distance_m"]
        for row in estimated
    ]

    colors = [
        COLORS[row["distance_status"]]
        for row in estimated
    ]

    bars = ax.barh(
        labels,
        values,
        color=colors
    )

    maximum = max(values)

    for bar, value in zip(
        bars,
        values
    ):

        ax.text(
            value + maximum * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}m",
            va="center",
            fontsize=8
        )

    ax.set_xlim(
        0, maximum * 1.20
    )

    ax.invert_yaxis()

    ax.set_title(
        "Object Range Estimates",
        fontsize=12
    )

    ax.set_xlabel(
        "Median LiDAR range (m)"
    )

    ax.tick_params(labelsize=8)

    ax.grid(
        axis="x",
        alpha=0.15
    )


# ==========================================
# 8. INTEGRATED PROFESSIONAL DASHBOARD
# ==========================================

fig = plt.figure(
    figsize=(19, 11),
    facecolor=BACKGROUND,
    layout="constrained"
)

grid = fig.add_gridspec(
    3,
    3,
    height_ratios=[1.2, 0.85, 1.5]
)

fig.suptitle(
    "RoadVision AI | Integrated Perception Dashboard",
    fontsize=22,
    fontweight="bold"
)

ax_main = fig.add_subplot(
    grid[0, :2]
)

ax_metrics = fig.add_subplot(
    grid[0, 2]
)

ax_original = fig.add_subplot(grid[1, 0])
ax_depth = fig.add_subplot(grid[1, 1])
ax_fusion = fig.add_subplot(grid[1, 2])

ax_bev = fig.add_subplot(grid[2, 0])

ax_ranges = fig.add_subplot(
    grid[2, 1:]
)

show_image(
    ax_main,
    distance_image,
    f"Object Distance Estimation | Frame {frame_id}"
)

show_image(
    ax_original,
    original,
    "Original Camera"
)

show_image(
    ax_depth,
    depth_overlay,
    "Camera-LiDAR Depth"
)

show_image(
    ax_fusion,
    fusion_image,
    "AI Object Association"
)

draw_bev(ax_bev)

draw_range_chart(ax_ranges)

# Performance information

ax_metrics.axis("off")

nearest = distance[
    "nearest_supported_range_m"
]

nearest_text = (
    f"{nearest:.2f} m"
    if nearest is not None
    else "Unavailable"
)

metrics_text = (
    f"FRAME {frame_id}\n\n"
    f"Projected points: "
    f"{projection['final_projected_points']:,}\n"

    f"YOLO detections: "
    f"{association['detected_objects']}\n"

    f"Supported ranges: "
    f"{distance['supported_estimates']}\n"

    f"Provisional ranges: "
    f"{distance['provisional_estimates']}\n"

    f"Unavailable ranges: "
    f"{distance['unavailable_estimates']}\n"

    f"Nearest supported: {nearest_text}\n\n"

    f"YOLO inference: "
    f"{association['inference_ms']:.1f} ms\n"

    f"Integration checks: PASSED"
)

ax_metrics.text(
    0.04,
    0.95,
    metrics_text,
    transform=ax_metrics.transAxes,
    va="top",
    fontsize=11,
    linespacing=1.3,
    color="#e4edf5"
)

fig.supxlabel(
    "Green: Supported | Orange: Provisional | Gray: Unavailable\n"
    "Recorded-data research prototype - Not validated for driving decisions",
    fontsize=11
)

fig.savefig(
    OUTPUT / "integrated_dashboard.png",
    dpi=170,
    facecolor=BACKGROUND
)

plt.close(fig)

# ==========================================
# 9. SAVE INTEGRATION REPORT
# ==========================================

summary = {
    "project": "RoadVision AI",
    "step": 46,
    "frame_id": frame_id,
    "integration_validated": True,
    "validation_checks": checks,
    "projected_points": projection[
        "final_projected_points"
    ],
    "detected_objects": association[
        "detected_objects"
    ],
    "supported_estimates": distance[
        "supported_estimates"
    ],
    "provisional_estimates": distance[
        "provisional_estimates"
    ],
    "unavailable_estimates": distance[
        "unavailable_estimates"
    ],
    "nearest_supported_range_m": nearest,
    "previous_video_frames": multi[
        "successful_frames"
    ],
    "previous_video_playback_fps": multi[
        "nominal_video_fps"
    ],
    "previous_video_compute_fps": multi[
        "average_compute_fps"
    ],
    "purpose": "Research prototype",
    "ground_truth_accuracy_validated": False
}

(OUTPUT / "integration_report.json").write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

fields = [
    "object_id",
    "class",
    "yolo_confidence",
    "distance_m",
    "retained_points",
    "distance_status"
]

with (
    OUTPUT / "integrated_objects.csv"
).open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fields,
        extrasaction="ignore"
    )

    writer.writeheader()

    writer.writerows(records)

# ==========================================
# 10. INTERACTIVE DASHBOARD
# ==========================================

class FusionDashboard:

    def __init__(self, root):

        self.root = root
        self.source = None
        self.selected_id = None

        root.title(
            "RoadVision AI - Integrated Sensor Fusion"
        )

        width = min(
            1450,
            root.winfo_screenwidth() - 70
        )

        height = min(
            850,
            root.winfo_screenheight() - 100
        )

        root.geometry(
            f"{width}x{height}"
        )

        root.configure(bg=BACKGROUND)

        style = ttk.Style()

        style.theme_use("clam")

        style.configure(
            "Treeview",
            background=PANEL,
            fieldbackground=PANEL,
            foreground="white",
            rowheight=30
        )

        style.configure(
            "Treeview.Heading",
            background="#263546",
            foreground="white"
        )

        style.map(
            "Treeview",
            background=[
                ("selected", "#334f68")
            ],
            foreground=[
                ("selected", "white")
            ]
        )

        title = tk.Label(
            root,
            text="RoadVision AI | Integrated Sensor Fusion",
            font=("Segoe UI", 20, "bold"),
            bg=BACKGROUND,
            fg="white"
        )

        title.pack(pady=10)

        toolbar = tk.Frame(
            root,
            bg=BACKGROUND
        )

        toolbar.pack(
            fill="x",
            padx=12,
            pady=5
        )

        self.paths = {
            "Integrated dashboard":
                OUTPUT / "integrated_dashboard.png",

            "Clean projection dashboard":
                OUTPUT / "clean_projection_dashboard.png",

            "Original camera":
                PROJECTION / "original_camera.png",

            "LiDAR depth overlay":
                PROJECTION / "depth_overlay.png",

            "YOLO detection":
                ASSOCIATION / "yolo_detections.png",

            "LiDAR association":
                ASSOCIATION / "yolo_lidar_fusion.png",

            "Distance estimation":
                DISTANCE / "distance_overlay.png",

            "Bird's-eye view":
                OUTPUT / "clean_bev.png"
        }

        self.mode = tk.StringVar(
            value="Integrated dashboard"
        )

        selector = ttk.Combobox(
            toolbar,
            textvariable=self.mode,
            values=list(self.paths) + [
                "Selected object"
            ],
            state="readonly",
            width=30
        )

        selector.pack(
            side="left",
            padx=5
        )

        selector.bind(
            "<<ComboboxSelected>>",
            self.change_view
        )

        ttk.Button(
            toolbar,
            text="Open fusion video",
            command=lambda: self.open_path(
                MULTI / "fusion_video.mp4"
            )
        ).pack(side="left", padx=5)

        ttk.Button(
            toolbar,
            text="Open outputs",
            command=lambda: self.open_path(
                OUTPUT
            )
        ).pack(side="left", padx=5)

        ttk.Button(
            toolbar,
            text="Close",
            command=root.destroy
        ).pack(side="right", padx=5)

        body = tk.Frame(
            root,
            bg=BACKGROUND
        )

        body.pack(
            fill="both",
            expand=True,
            padx=12,
            pady=8
        )

        # Right object inspection panel

        right = tk.Frame(
            body,
            bg=PANEL
        )

        right.pack(
            side="right",
            fill="y",
            padx=(8, 0)
        )

        tk.Label(
            right,
            text="Detected Objects",
            font=("Segoe UI", 14, "bold"),
            bg=PANEL,
            fg="white"
        ).pack(pady=10)

        table_frame = tk.Frame(
            right,
            bg=PANEL
        )

        table_frame.pack(
            fill="both",
            expand=True,
            padx=6
        )

        self.tree = ttk.Treeview(
            table_frame,
            columns=(
                "id",
                "class",
                "range",
                "status"
            ),
            show="headings",
            height=12,
            selectmode="browse"
        )

        columns = [
            ("id", "ID", 42),
            ("class", "Class", 100),
            ("range", "Range", 80),
            ("status", "Status", 95)
        ]

        for key, heading, size in columns:

            self.tree.heading(
                key,
                text=heading
            )

            self.tree.column(
                key,
                width=size,
                minwidth=size,
                stretch=False,
                anchor="center"
            )

        scroll = ttk.Scrollbar(
            table_frame,
            orient="vertical",
            command=self.tree.yview
        )

        self.tree.configure(
            yscrollcommand=scroll.set
        )

        scroll.pack(
            side="right",
            fill="y"
        )

        self.tree.pack(
            side="left",
            fill="both",
            expand=True
        )

        for status, color in COLORS.items():

            self.tree.tag_configure(
                status,
                foreground=color
            )

        for row in records:

            object_id = row["object_id"]

            range_text = (
                f"{row['distance_m']:.1f} m"
                if row["distance_m"] is not None
                else "N/A"
            )

            self.tree.insert(
                "",
                "end",
                iid=str(object_id),
                values=(
                    f"{object_id:02d}",
                    row["class"],
                    range_text,
                    STATUS_NAMES[
                        row["distance_status"]
                    ]
                ),
                tags=(
                    row["distance_status"],
                )
            )

        self.details = tk.Label(
            right,
            text="Select an object to inspect it.",
            bg=PANEL,
            fg="#d8e8f5",
            justify="left",
            wraplength=310,
            font=("Segoe UI", 11)
        )

        self.details.pack(
            fill="x",
            padx=10,
            pady=15
        )

        self.tree.bind(
            "<<TreeviewSelect>>",
            self.select_object
        )

        # Left visualization area

        self.canvas = tk.Canvas(
            body,
            bg=PANEL,
            highlightthickness=0
        )

        self.canvas.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.image_item = self.canvas.create_image(
            0,
            0,
            anchor="center"
        )

        self.canvas.bind(
            "<Configure>",
            lambda event: self.render()
        )

        footer = tk.Label(
            root,
            text=(
                "Integration checks: PASSED | "
                "Recorded frame analysis | "
                "Research prototype"
            ),
            bg=BACKGROUND,
            fg="#70ffb0",
            font=("Segoe UI", 10)
        )

        footer.pack(pady=8)

        root.bind(
            "<Escape>",
            lambda event: root.destroy()
        )

        root.update_idletasks()

        self.change_view()

    # ======================================
    # OPEN VIDEO OR OUTPUT FOLDER
    # ======================================

    def open_path(self, path):

        try:

            os.startfile(str(path))

        except OSError as error:

            messagebox.showerror(
                "Unable to open",
                str(error)
            )

    # ======================================
    # CHANGE DISPLAYED VIEW
    # ======================================

    def change_view(self, event=None):

        mode = self.mode.get()

        if mode == "Selected object":

            self.show_selected_object()

            return

        path = self.paths[mode]

        with Image.open(path) as image:

            self.source = image.copy()

        self.render()

    # ======================================
    # SELECT OBJECT FROM TABLE
    # ======================================

    def select_object(self, event=None):

        selection = self.tree.selection()

        if not selection:
            return

        self.selected_id = int(
            selection[0]
        )

        row = by_id[self.selected_id]

        range_text = (
            f"{row['distance_m']:.2f} m"
            if row["distance_m"] is not None
            else "Unavailable"
        )

        self.details.config(
            text=(
                f"Object ID: {row['object_id']:02d}\n"
                f"Class: {row['class']}\n"
                f"YOLO confidence: "
                f"{row['yolo_confidence']:.1%}\n"
                f"LiDAR points: "
                f"{row['retained_points']}\n"
                f"Estimated range: {range_text}\n"
                f"Status: "
                f"{STATUS_NAMES[row['distance_status']]}"
            )
        )

        self.mode.set(
            "Selected object"
        )

        self.show_selected_object()

    # ======================================
    # SINGLE OBJECT INSPECTION
    # ======================================

    def show_selected_object(self):

        selected_image = original.copy()

        if self.selected_id is not None:

            row = by_id[self.selected_id]

            box = boxes_by_id[
                self.selected_id
            ]

            x1 = int(box["x1"])
            y1 = int(box["y1"])
            x2 = int(box["x2"])
            y2 = int(box["y2"])

            color_map = {
                "supported_estimate": (80, 255, 160),
                "provisional_estimate": (0, 165, 255),
                "unavailable": (180, 180, 180)
            }

            color = color_map[
                row["distance_status"]
            ]

            cv2.rectangle(
                selected_image,
                (x1, y1),
                (x2, y2),
                color,
                3
            )

            text = (
                f"ID{row['object_id']:02d} "
                f"{row['class']}"
            )

            cv2.putText(
                selected_image,
                text,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA
            )

        rgb = cv2.cvtColor(
            selected_image,
            cv2.COLOR_BGR2RGB
        )

        self.source = Image.fromarray(rgb)

        self.render()

    # ======================================
    # RESPONSIVE IMAGE DISPLAY
    # ======================================

    def render(self):

        if self.source is None:
            return

        w = max(
            self.canvas.winfo_width(),
            10
        )

        h = max(
            self.canvas.winfo_height(),
            10
        )

        image = self.source.copy()

        image.thumbnail(
            (w - 4, h - 4),
            Image.Resampling.LANCZOS
        )

        self.photo = ImageTk.PhotoImage(
            image
        )

        self.canvas.itemconfigure(
            self.image_item,
            image=self.photo
        )

        self.canvas.coords(
            self.image_item,
            w // 2,
            h // 2
        )


# ==========================================
# 11. LAUNCH DASHBOARD
# ==========================================

print("\nAll integration checks PASSED")

print("Output folder:", OUTPUT)

print("\nOpening Integrated Sensor Fusion Dashboard")

root = tk.Tk()

app = FusionDashboard(root)

root.mainloop()

print("\nStep 46 execution finished.")