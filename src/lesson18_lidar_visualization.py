"""
ROADVISION AI
Lesson 18 - Step 34
Advanced Interactive LiDAR Intelligence Dashboard

Features:
- Synchronized KITTI camera and LiDAR frames
- Full 360-degree LiDAR scan
- Front region Bird's Eye View
- Elevation profile
- Interactive frame navigation
- Independent Open3D viewer
- Frame-wise output export
- Error handling and status messages
"""

import sys
import subprocess
import traceback
from pathlib import Path
from time import perf_counter

import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np
import open3d as o3d

from matplotlib.figure import Figure
from matplotlib.colors import Normalize
from matplotlib import colormaps
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg,
    NavigationToolbar2Tk
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = ROOT / "data" / "kitti_raw"

OUTPUT_ROOT = ROOT / "outputs" / "lidar"

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

BG = "#0B1220"
PANEL = "#111C2E"
BLUE = "#38BDF8"
WHITE = "#F1F5F9"
MUTED = "#94A3B8"
GREEN = "#22C55E"

HEIGHT_MIN = -3
HEIGHT_MAX = 5


# ==================================================
# 2. FIND KITTI DATASET
# ==================================================

def find_dataset():

    for lidar_dir in sorted(
        DATA_ROOT.rglob("velodyne_points")
    ):

        drive_dir = lidar_dir.parent

        lidar_path = lidar_dir / "data"

        camera_path = (
            drive_dir / "image_02" / "data"
        )

        if not lidar_path.exists():
            continue

        if not camera_path.exists():
            continue

        lidar_files = {
            p.stem: p
            for p in lidar_path.glob("*.bin")
        }

        camera_files = {
            p.stem: p
            for p in camera_path.glob("*.png")
        }

        frame_ids = sorted(
            set(lidar_files) & set(camera_files)
        )

        if frame_ids:

            return (
                drive_dir,
                lidar_files,
                camera_files,
                frame_ids
            )

    raise FileNotFoundError(
        "KITTI dataset not found inside:\n"
        + str(DATA_ROOT)
    )


# ==================================================
# 3. READ LIDAR POINTS
# ==================================================

def read_lidar(file_path):

    raw = np.fromfile(
        file_path,
        dtype=np.float32
    )

    if raw.size % 4 != 0:
        raise ValueError(
            "Invalid LiDAR binary file."
        )

    points = raw.reshape(-1, 4)

    points = points[
        np.isfinite(points).all(axis=1)
    ]

    if len(points) == 0:
        raise ValueError(
            "No valid LiDAR points."
        )

    return points


# ==================================================
# 4. FRONT REGION EXTRACTION
# ==================================================

def extract_front_region(points):

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    mask = (
        (x > 0)
        & (x <= 45)
        & (np.abs(y) <= 15)
        & (z >= -3)
        & (z <= 8)
    )

    return points[mask]


# ==================================================
# 5. CREATE COLORED POINT CLOUD
# ==================================================

def create_cloud(points):

    cloud = o3d.geometry.PointCloud()

    cloud.points = (
        o3d.utility.Vector3dVector(
            points[:, :3].astype(
                np.float64
            )
        )
    )

    norm = Normalize(
        vmin=HEIGHT_MIN,
        vmax=HEIGHT_MAX,
        clip=True
    )

    colors = colormaps["turbo"](
        norm(points[:, 2])
    )[:, :3]

    cloud.colors = (
        o3d.utility.Vector3dVector(
            colors.astype(np.float64)
        )
    )

    return cloud


# ==================================================
# 6. INDEPENDENT 3D VIEWER
# ==================================================

def run_3d_viewer(file_path, mode):

    points = read_lidar(file_path)

    if mode == "front":
        points = extract_front_region(
            points
        )

    if len(points) == 0:
        raise ValueError(
            "Selected region is empty."
        )

    cloud = create_cloud(points)

    coordinate_frame = (
        o3d.geometry.TriangleMesh
        .create_coordinate_frame(size=3)
    )

    viewer = (
        o3d.visualization
        .VisualizerWithKeyCallback()
    )

    created = viewer.create_window(
        window_name=(
            "RoadVision AI | "
            + mode.upper()
            + " 3D LiDAR Viewer"
        ),
        width=1400,
        height=850
    )

    if not created:
        raise RuntimeError(
            "Unable to open Open3D window."
        )

    try:

        viewer.add_geometry(cloud)

        viewer.add_geometry(
            coordinate_frame
        )

        options = viewer.get_render_option()

        options.background_color = (
            np.array([0.015, 0.025, 0.045])
        )

        options.point_size = 3.0

        control = viewer.get_view_control()

        def perspective(vis):

            control.set_lookat(
                [10, 0, 0]
                if mode == "front"
                else [0, 0, 0]
            )

            control.set_front(
                [-0.65, -0.45, 0.60]
            )

            control.set_up([0, 0, 1])

            control.set_zoom(0.70)

            return False

        def top_view(vis):

            control.set_lookat(
                [15, 0, 0]
                if mode == "front"
                else [0, 0, 0]
            )

            control.set_front([0, 0, 1])

            control.set_up([1, 0, 0])

            control.set_zoom(0.70)

            return False

        def increase_size(vis):

            options.point_size = min(
                options.point_size + 1,
                10
            )

            return False

        def decrease_size(vis):

            options.point_size = max(
                options.point_size - 1,
                1
            )

            return False

        viewer.register_key_callback(
            ord("1"),
            perspective
        )

        viewer.register_key_callback(
            ord("2"),
            top_view
        )

        viewer.register_key_callback(
            ord("P"),
            increase_size
        )

        viewer.register_key_callback(
            ord("M"),
            decrease_size
        )
                # Keyboard zoom controls

        def zoom_in(vis):
            control.scale(1)
            vis.update_renderer()
            return False

        def zoom_out(vis):
            control.scale(-1)
            vis.update_renderer()
            return False

        viewer.register_key_callback(
            ord("Z"), zoom_in
        )

        viewer.register_key_callback(
            ord("X"), zoom_out
        )

        perspective(viewer)

        print("\n3D VIEWER CONTROLS")
        print("Mouse drag : Rotate")
        print("Mouse wheel: Zoom")
        print("1          : Perspective")
        print("2          : Top view")
        print("P          : Larger points")
        print("M          : Smaller points")
        print("Q          : Close viewer")

        viewer.run()

    finally:

        viewer.destroy_window()


# ==================================================
# 7. MAIN DASHBOARD
# ==================================================

class RoadVisionDashboard:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "RoadVision AI - LiDAR Intelligence"
        )

        self.root.geometry("1450x900")

        self.root.minsize(950, 700)

        self.root.configure(bg=BG)

        try:
            self.root.state("zoomed")
        except tk.TclError:
            pass

        (
            self.drive_dir,
            self.lidar_files,
            self.camera_files,
            self.frame_ids
        ) = find_dataset()

        self.total_frames = len(
            self.frame_ids
        )

        self.index = 0

        self.points = None
        self.front = None
        self.image = None
        self.stats = {}

        self.slider_job = None
        self.updating_slider = False

        self.viewer_processes = []

        self.frame_var = tk.DoubleVar(
            value=0
        )

        self.frame_label = tk.StringVar()

        self.status_var = tk.StringVar(
            value="Initializing dashboard..."
        )

        self.metric_vars = {}

        self.build_interface()

        self.load_frame(0)

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close_application
        )

        print("=" * 60)
        print("ROADVISION AI")
        print("Dataset:", self.drive_dir)
        print(
            "Synchronized frames:",
            self.total_frames
        )
        print("=" * 60)


    # ==============================================
    # 8. DASHBOARD INTERFACE
    # ==============================================

    def build_interface(self):

        style = ttk.Style()

        style.theme_use("clam")

        style.configure(
            "Road.Horizontal.TScale",
            background=PANEL,
            troughcolor="#334155"
        )

        # Header

        header = tk.Frame(
            self.root,
            bg=BG
        )

        header.pack(
            fill="x",
            padx=15,
            pady=(10, 5)
        )

        tk.Label(
            header,
            text="ROADVISION AI",
            font=("Segoe UI", 24, "bold"),
            fg=BLUE,
            bg=BG
        ).pack()

        tk.Label(
            header,
            text=(
                "Advanced LiDAR Intelligence"
                " | Lesson 18 - Step 34"
            ),
            font=("Segoe UI", 11),
            fg=MUTED,
            bg=BG
        ).pack()

        # Metric cards

        metrics = tk.Frame(
            self.root,
            bg=BG
        )

        metrics.pack(
            fill="x",
            padx=12,
            pady=5
        )

        metric_names = [
            ("frame", "FRAME"),
            ("points", "TOTAL POINTS"),
            ("front", "FRONT ROI"),
            ("range", "MAX RANGE"),
            ("intensity", "INTENSITY"),
            ("time", "PREP TIME")
        ]

        for column, (key, label) in enumerate(
            metric_names
        ):

            metrics.grid_columnconfigure(
                column,
                weight=1
            )

            card = tk.Frame(
                metrics,
                bg=PANEL
            )

            card.grid(
                row=0,
                column=column,
                sticky="nsew",
                padx=3
            )

            tk.Label(
                card,
                text=label,
                font=("Segoe UI", 9),
                fg=MUTED,
                bg=PANEL
            ).pack(pady=(5, 0))

            variable = tk.StringVar(
                value="--"
            )

            self.metric_vars[key] = variable

            tk.Label(
                card,
                textvariable=variable,
                font=("Segoe UI", 15, "bold"),
                fg=WHITE,
                bg=PANEL
            ).pack(pady=(0, 5))

        # Bottom controls are packed before plots
        # so they retain their own space.

        controls = tk.Frame(
            self.root,
            bg=PANEL
        )

        controls.pack(
            side="bottom",
            fill="x",
            padx=12,
            pady=(5, 8)
        )

        slider_row = tk.Frame(
            controls,
            bg=PANEL
        )

        slider_row.pack(
            fill="x",
            padx=12,
            pady=(8, 4)
        )

        tk.Label(
            slider_row,
            text="Frame selection",
            fg=WHITE,
            bg=PANEL,
            font=("Segoe UI", 10)
        ).pack(side="left")

        self.slider = ttk.Scale(
            slider_row,
            from_=0,
            to=max(1, self.total_frames - 1),
            variable=self.frame_var,
            orient="horizontal",
            command=self.slider_changed,
            style="Road.Horizontal.TScale"
        )

        self.slider.pack(
            side="left",
            fill="x",
            expand=True,
            padx=15
        )

        tk.Label(
            slider_row,
            textvariable=self.frame_label,
            fg=BLUE,
            bg=PANEL,
            font=("Segoe UI", 10, "bold"),
            width=12
        ).pack(side="right")

        button_row = tk.Frame(
            controls,
            bg=PANEL
        )

        button_row.pack(
            fill="x",
            padx=8,
            pady=5
        )

        button_specs = [
            ("Previous", self.previous_frame),
            ("Next", self.next_frame),
            ("Full 3D View", self.open_full_3d),
            ("Front 3D View", self.open_front_3d),
            ("Save Outputs", self.save_outputs),
            ("Reset View", self.reset_view)
        ]

        self.buttons = {}

        for col, (label, command) in enumerate(
            button_specs
        ):

            button_row.grid_columnconfigure(
                col,
                weight=1
            )

            button = tk.Button(
                button_row,
                text=label,
                command=command,
                bg=(
                    "#166534"
                    if label == "Save Outputs"
                    else "#1E3A5F"
                ),
                fg=WHITE,
                activebackground="#0369A1",
                activeforeground=WHITE,
                font=("Segoe UI", 10, "bold"),
                relief="flat",
                cursor="hand2",
                pady=8
            )

            button.grid(
                row=0,
                column=col,
                sticky="ew",
                padx=3
            )

            self.buttons[label] = button

        tk.Label(
            controls,
            textvariable=self.status_var,
            font=("Segoe UI", 10),
            fg=GREEN,
            bg=PANEL,
            anchor="w",
            wraplength=1100
        ).pack(
            fill="x",
            padx=12,
            pady=(2, 6)
        )

        # Plot container

        plot_frame = tk.Frame(
            self.root,
            bg=BG
        )

        plot_frame.pack(
            fill="both",
            expand=True,
            padx=12,
            pady=3
        )

        self.fig = Figure(
            figsize=(13, 6),
            dpi=100,
            facecolor=BG,
            layout="constrained"
        )

        self.axes = self.fig.subplots(
            2, 2
        )

        self.canvas = FigureCanvasTkAgg(
            self.fig,
            master=plot_frame
        )

        self.toolbar = NavigationToolbar2Tk(
            self.canvas,
            plot_frame,
            pack_toolbar=False
        )

        self.toolbar.update()

        self.toolbar.pack(
            side="bottom",
            fill="x"
        )

        self.canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )

        self.root.bind(
            "<Left>",
            lambda event: self.previous_frame()
        )

        self.root.bind(
            "<Right>",
            lambda event: self.next_frame()
        )


    # ==============================================
    # 9. LOAD SELECTED FRAME
    # ==============================================

    def load_frame(self, index):

        index = max(
            0,
            min(
                int(index),
                self.total_frames - 1
            )
        )

        self.status_var.set(
            f"Loading frame {index + 1}..."
        )

        self.root.update_idletasks()

        try:

            start = perf_counter()

            frame_id = self.frame_ids[index]

            points = read_lidar(
                self.lidar_files[frame_id]
            )

            front = extract_front_region(
                points
            )

            image = cv2.imread(
                str(
                    self.camera_files[frame_id]
                )
            )

            if image is None:
                raise ValueError(
                    "Camera image could not be loaded."
                )

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            distances = np.linalg.norm(
                points[:, :3],
                axis=1
            )

            preparation_ms = (
                perf_counter() - start
            ) * 1000

            self.index = index
            self.points = points
            self.front = front
            self.image = image

            self.stats = {
                "frame_id": frame_id,
                "frame_number": index + 1,
                "total_frames": self.total_frames,
                "total_points": len(points),
                "front_points": len(front),
                "max_distance_m": float(
                    distances.max()
                ),
                "average_intensity": float(
                    points[:, 3].mean()
                ),
                "preparation_ms": preparation_ms
            }

            self.update_metrics()

            self.draw_plots()

            self.updating_slider = True

            try:
                self.frame_var.set(index)
            finally:
                self.updating_slider = False

            self.frame_label.set(
                f"{index + 1}/{self.total_frames}"
            )

            self.buttons["Previous"].configure(
                state=(
                    "normal"
                    if index > 0
                    else "disabled"
                )
            )

            self.buttons["Next"].configure(
                state=(
                    "normal"
                    if index < self.total_frames - 1
                    else "disabled"
                )
            )

            self.status_var.set(
                f"Frame {index + 1} loaded | "
                f"ID: {frame_id} | "
                "Colors represent height, not object classes."
            )

            print(
                f"Loaded frame {index + 1}: "
                f"{len(points):,} points"
            )

        except Exception as error:

            self.show_error(
                "Frame loading failed",
                error
            )


    # ==============================================
    # 10. UPDATE METRICS
    # ==============================================

    def update_metrics(self):

        s = self.stats

        self.metric_vars["frame"].set(
            f"{self.index + 1}/{self.total_frames}"
        )

        self.metric_vars["points"].set(
            f"{s['total_points']:,}"
        )

        self.metric_vars["front"].set(
            f"{s['front_points']:,}"
        )

        self.metric_vars["range"].set(
            f"{s['max_distance_m']:.2f} m"
        )

        self.metric_vars["intensity"].set(
            f"{s['average_intensity']:.3f}"
        )

        self.metric_vars["time"].set(
            f"{s['preparation_ms']:.1f} ms"
        )


    # ==============================================
    # 11. PLOT STYLING
    # ==============================================

    def style_axis(
        self,
        ax,
        title,
        xlabel=None,
        ylabel=None
    ):

        ax.set_facecolor(PANEL)

        ax.set_title(
            title,
            color=BLUE,
            fontsize=11,
            fontweight="bold",
            pad=8
        )

        ax.tick_params(
            colors=MUTED,
            labelsize=8
        )

        for spine in ax.spines.values():
            spine.set_color("#475569")

        if xlabel:
            ax.set_xlabel(
                xlabel,
                color=WHITE,
                fontsize=9
            )

        if ylabel:
            ax.set_ylabel(
                ylabel,
                color=WHITE,
                fontsize=9
            )

        ax.grid(
            color="#64748B",
            alpha=0.18
        )


    # ==============================================
    # 12. DRAW ALL VISUALIZATIONS
    # ==============================================

    def draw_plots(self):

        points = self.points
        front = self.front

        for ax in self.axes.flat:
            ax.clear()

        # Camera image

        ax = self.axes[0, 0]

        ax.imshow(self.image)

        self.style_axis(
            ax,
            "01 | Synchronized Camera"
        )

        ax.axis("off")

        # Full LiDAR scan

        ax = self.axes[0, 1]

        ax.scatter(
            -points[:, 1],
            points[:, 0],
            c=points[:, 2],
            cmap="turbo",
            vmin=HEIGHT_MIN,
            vmax=HEIGHT_MAX,
            s=0.6,
            linewidths=0
        )

        ax.scatter(
            0, 0,
            c="white",
            marker="^",
            s=35
        )

        ax.set_aspect(
            "equal",
            adjustable="box"
        )

        self.style_axis(
            ax,
            "02 | Full 360° LiDAR Scan",
            "Lateral distance (m)",
            "Forward distance (m)"
        )

        # Front BEV

        ax = self.axes[1, 0]

        ax.scatter(
            -front[:, 1],
            front[:, 0],
            c=front[:, 2],
            cmap="turbo",
            vmin=HEIGHT_MIN,
            vmax=HEIGHT_MAX,
            s=1.1,
            linewidths=0
        )

        ax.scatter(
            0, 0,
            c="white",
            marker="^",
            s=30
        )

        ax.set_xlim(-15, 15)
        ax.set_ylim(0, 45)

        ax.set_aspect(
            "equal",
            adjustable="box"
        )

        self.style_axis(
            ax,
            "03 | Front Region - Bird's Eye View",
            "Lateral distance (m)",
            "Forward distance (m)"
        )

        # Elevation profile

        ax = self.axes[1, 1]

        ax.scatter(
            front[:, 0],
            front[:, 2],
            c=front[:, 2],
            cmap="turbo",
            vmin=HEIGHT_MIN,
            vmax=HEIGHT_MAX,
            s=0.9,
            linewidths=0
        )

        ax.set_xlim(0, 45)
        ax.set_ylim(-3, 8)

        self.style_axis(
            ax,
            "04 | Elevation Profile",
            "Forward distance (m)",
            "Height (m)"
        )

        self.canvas.draw_idle()


    # ==============================================
    # 13. FRAME NAVIGATION
    # ==============================================

    def cancel_pending_slider(self):

        if self.slider_job is not None:

            self.root.after_cancel(
                self.slider_job
            )

            self.slider_job = None

    def previous_frame(self):

        self.cancel_pending_slider()

        if self.index > 0:
            self.load_frame(self.index - 1)

    def next_frame(self):

        self.cancel_pending_slider()

        if self.index < self.total_frames - 1:
            self.load_frame(self.index + 1)

    def slider_changed(self, value):

        if self.updating_slider:
            return

        index = max(
            0,
            min(
                round(float(value)),
                self.total_frames - 1
            )
        )

        self.frame_label.set(
            f"{index + 1}/{self.total_frames}"
        )

        self.cancel_pending_slider()

        self.slider_job = self.root.after(
            150,
            lambda: self.apply_slider(index)
        )

    def apply_slider(self, index):

        self.slider_job = None

        if index != self.index:
            self.load_frame(index)


    # ==============================================
    # 14. OPEN INDEPENDENT 3D WINDOW
    # ==============================================

    def open_full_3d(self):

        self.open_3d("full")

    def open_front_3d(self):

        self.open_3d("front")

    def open_3d(self, mode):

        if self.points is None:
            return

        try:

            frame_id = self.frame_ids[
                self.index
            ]

            file_path = self.lidar_files[
                frame_id
            ]

            process = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--viewer",
                    str(file_path),
                    mode
                ],
                cwd=str(ROOT)
            )

            self.viewer_processes = [
                p for p in self.viewer_processes
                if p.poll() is None
            ]

            self.viewer_processes.append(
                process
            )

            self.status_var.set(
                f"Starting {mode} 3D viewer | "
                "Dashboard remains interactive."
            )

            self.root.after(
                500,
                lambda: self.monitor_viewer(
                    process
                )
            )

        except Exception as error:

            self.show_error(
                "3D viewer failed",
                error
            )

    def monitor_viewer(self, process):

        result = process.poll()

        if result is None:

            self.root.after(
                1000,
                lambda: self.monitor_viewer(
                    process
                )
            )

        elif result != 0:

            self.status_var.set(
                "3D viewer error. Check Anaconda Prompt."
            )


    # ==============================================
    # 15. RESET PLOT VIEW
    # ==============================================

    def reset_view(self):

        if self.points is not None:

            self.draw_plots()

            self.toolbar.update()

            self.status_var.set(
                "Visualization reset successfully."
            )


    # ==============================================
    # 16. SAVE OUTPUTS
    # ==============================================

    def save_outputs(self):

        if self.points is None:
            return

        self.status_var.set(
            "Saving current frame outputs..."
        )

        self.root.update_idletasks()

        try:

            frame_id = self.stats["frame_id"]

            folder = OUTPUT_ROOT / frame_id

            folder.mkdir(
                parents=True,
                exist_ok=True
            )

            full_saved = o3d.io.write_point_cloud(
                str(
                    folder / "full_point_cloud.ply"
                ),
                create_cloud(self.points)
            )

            if not full_saved:
                raise IOError(
                    "Full point cloud save failed."
                )

            if len(self.front) > 0:

                front_saved = (
                    o3d.io.write_point_cloud(
                        str(
                            folder
                            / "front_point_cloud.ply"
                        ),
                        create_cloud(self.front)
                    )
                )

                if not front_saved:
                    raise IOError(
                        "Front point cloud save failed."
                    )

            np.save(
                folder / "lidar_points.npy",
                self.points
            )

            camera_saved = cv2.imwrite(
                str(folder / "camera_image.png"),
                cv2.cvtColor(
                    self.image,
                    cv2.COLOR_RGB2BGR
                )
            )

            if not camera_saved:
                raise IOError(
                    "Camera image save failed."
                )

            self.fig.savefig(
                folder / "lidar_dashboard.png",
                dpi=180,
                facecolor=BG,
                bbox_inches="tight"
            )

            report = [
                "ROADVISION AI",
                "LIDAR FRAME ANALYSIS",
                "=" * 40
            ]

            for key, value in self.stats.items():

                if isinstance(value, float):
                    value = f"{value:.4f}"

                report.append(
                    f"{key}: {value}"
                )

            report.extend([
                "",
                "Coloring: height-based",
                "Coordinate system: KITTI Velodyne",
                "X: forward",
                "Y: left",
                "Z: upward",
                "Preparation time excludes rendering.",
                "No object classification performed."
            ])

            (
                folder / "lidar_report.txt"
            ).write_text(
                "\n".join(report),
                encoding="utf-8"
            )

            self.status_var.set(
                f"SUCCESS | Outputs saved: {folder}"
            )

            print("\nOUTPUTS SAVED")
            print(folder)

            messagebox.showinfo(
                "RoadVision AI",
                "Outputs saved successfully!\n\n"
                + str(folder)
            )

        except Exception as error:

            self.show_error(
                "Save failed",
                error
            )


    # ==============================================
    # 17. ERROR HANDLING
    # ==============================================

    def show_error(self, title, error):

        self.status_var.set(
            f"ERROR | {error}"
        )

        traceback.print_exc()

        messagebox.showerror(
            title,
            str(error)
        )


    # ==============================================
    # 18. CLOSE APPLICATION
    # ==============================================

    def close_application(self):

        self.cancel_pending_slider()

        for process in self.viewer_processes:

            if process.poll() is None:
                process.terminate()

        self.root.destroy()


# ==================================================
# 19. APPLICATION ENTRY POINT
# ==================================================

def main():

    if len(sys.argv) >= 4:

        if sys.argv[1] == "--viewer":

            run_3d_viewer(
                sys.argv[2],
                sys.argv[3]
            )

            return

    root = tk.Tk()

    try:

        app = RoadVisionDashboard(root)

        root.mainloop()

    except Exception as error:

        traceback.print_exc()

        messagebox.showerror(
            "RoadVision AI Error",
            str(error)
        )

        root.destroy()


if __name__ == "__main__":
    main()
