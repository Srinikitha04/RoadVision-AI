from pathlib import Path
import argparse
import subprocess
import sys
import tempfile
import threading
import numpy as np
import open3d as o3d

# ==========================================
# ROADVISION AI - COMMON 3D VIEWER
# ==========================================

def show_cloud_modes(modes, title):

    if "0" not in modes:
        raise ValueError("Default view missing")

    # Isolate Open3D rendering in a separate process

    with tempfile.TemporaryDirectory(
        prefix="roadvision_"
    ) as temp:

        scene_path = Path(temp) / "scene.npz"

        payload = {
            "keys": np.array(list(modes)),
            "labels": np.array([
                item[0]
                for item in modes.values()
            ])
        }

        for index, (_, cloud) in enumerate(
            modes.values()
        ):

            payload[f"points_{index}"] = (
                np.asarray(cloud.points).copy()
            )

            payload[f"colors_{index}"] = (
                np.asarray(cloud.colors).copy()
            )

            payload[f"normals_{index}"] = (
                np.asarray(cloud.normals).copy()
            )

        np.savez_compressed(
            scene_path,
            **payload
        )

        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--scene",
                str(scene_path),
                "--title",
                title
            ],
            check=True
        )


# ==========================================
# 1. LOAD TEMPORARY SCENE
# ==========================================

def run_scene(scene_path, title):

    if threading.current_thread() is not threading.main_thread():

        raise RuntimeError(
            "Viewer requires main thread"
        )

    modes = {}

    with np.load(
        scene_path,
        allow_pickle=False
    ) as data:

        keys = data["keys"]
        labels = data["labels"]

        for index, key in enumerate(keys):

            cloud = o3d.geometry.PointCloud()

            cloud.points = (
                o3d.utility.Vector3dVector(
                    data[f"points_{index}"]
                )
            )

            cloud.colors = (
                o3d.utility.Vector3dVector(
                    data[f"colors_{index}"]
                )
            )

            cloud.normals = (
                o3d.utility.Vector3dVector(
                    data[f"normals_{index}"]
                )
            )

            modes[str(key)] = (
                str(labels[index]),
                cloud
            )

    active = o3d.geometry.PointCloud(
        modes["0"][1]
    )

    if len(active.points) == 0:

        raise ValueError(
            "Default cloud is empty"
        )

    # ======================================
    # 2. INITIALIZE ONE VIEWER WINDOW
    # ======================================

    vis = (
        o3d.visualization.VisualizerWithKeyCallback()
    )

    created = vis.create_window(
        window_name=title,
        width=1280,
        height=720,
        left=50,
        top=50,
        visible=True
    )

    if not created:

        raise RuntimeError(
            "Open3D window creation failed"
        )

    try:

        if not vis.add_geometry(
            active,
            reset_bounding_box=True
        ):

            raise RuntimeError(
                "Unable to add point cloud"
            )

        opt = vis.get_render_option()

        if opt is None:

            raise RuntimeError(
                "Render context unavailable"
            )

        opt.background_color = np.array(
            [0.015, 0.025, 0.045]
        )

        opt.point_size = 3.0

        if not vis.poll_events():
            return

        vis.update_renderer()

        # ==================================
        # 3. POINT CLOUD SWITCHING
        # ==================================

        def switch_cloud(source, label):

            def callback(v):

                if len(source.points) == 0:

                    print(
                        f"{label}: No points"
                    )

                    return False

                active.points = (
                    o3d.utility.Vector3dVector(
                        np.asarray(source.points)
                    )
                )

                active.colors = (
                    o3d.utility.Vector3dVector(
                        np.asarray(source.colors)
                    )
                )

                active.normals = (
                    o3d.utility.Vector3dVector(
                        np.asarray(source.normals)
                    )
                )

                v.update_geometry(active)

                print("View:", label)

                return False

            return callback

        # ==================================
        # 4. CAMERA CONTROLS
        # ==================================

        def perspective(v):

            ctrl = v.get_view_control()

            ctrl.set_up([0, 1, 0])

            ctrl.set_front(
                [-0.65, -0.45, 0.60]
            )

            ctrl.set_up([0, 0, 1])

            return False

        def top_view(v):

            ctrl = v.get_view_control()

            ctrl.set_up([0, 1, 0])

            ctrl.set_front([0, 0, 1])

            ctrl.set_up([1, 0, 0])

            return False

        def zoom_in(v):

            v.get_view_control().scale(1)

            return False

        def zoom_out(v):

            v.get_view_control().scale(-1)

            return False

        def larger(v):

            opt.point_size = min(
                opt.point_size + 1,
                10
            )

            return False

        def smaller(v):

            opt.point_size = max(
                opt.point_size - 1,
                1
            )

            return False

        # ==================================
        # 5. REGISTER ALL ORIGINAL HOTKEYS
        # ==================================

        controls = {
            "1": perspective,
            "2": top_view,
            "Z": zoom_in,
            "X": zoom_out,
            "P": larger,
            "M": smaller
        }

        for key, (label, cloud) in modes.items():

            controls[key] = switch_cloud(
                cloud,
                label
            )

        for key, callback in controls.items():

            vis.register_key_callback(
                ord(key),
                callback
            )

        print("\n3D VIEWER CONTROLS")

        for key, (label, _) in modes.items():

            print(f"{key}: {label}")

        print("1: Perspective")
        print("2: Top view")
        print("Z/X: Zoom in/out")
        print("P/M: Point size")
        print("Mouse drag: Rotate")
        print("Mouse scroll: Zoom")
        print("Q: Close viewer")

        vis.run()

    finally:

        vis.destroy_window()

    print("Viewer closed successfully")


# ==========================================
# 6. STANDALONE VIEWER TEST
# ==========================================

def test_viewer():

    root = Path(__file__).resolve().parents[1]

    files = sorted(
        (root / "data/kitti_raw").glob(
            "**/velodyne_points/data/*.bin"
        )
    )

    if not files:

        raise FileNotFoundError(
            "KITTI LiDAR files not found"
        )

    raw = np.fromfile(
        files[0],
        dtype=np.float32
    )

    if raw.size == 0 or raw.size % 4 != 0:

        raise ValueError(
            "Invalid LiDAR frame"
        )

    points = raw.reshape(-1, 4)

    points = points[
        np.isfinite(points).all(axis=1)
    ]

    xyz = points[:, :3]

    cloud = o3d.geometry.PointCloud()

    cloud.points = (
        o3d.utility.Vector3dVector(
            xyz.astype(np.float64)
        )
    )

    height = np.clip(
        (xyz[:, 2] + 2.5) / 5.5,
        0,
        1
    )

    colors = np.column_stack([
        height,
        np.full(len(height), 0.7),
        1 - height
    ])

    cloud.colors = (
        o3d.utility.Vector3dVector(
            colors
        )
    )

    print("Open3D:", o3d.__version__)

    print("Points:", len(xyz))

    show_cloud_modes(
        {
            "0": ("Full cloud", cloud)
        },
        "RoadVision AI - Viewer Test"
    )


# ==========================================
# 7. ENTRY POINT
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--scene")

    parser.add_argument(
        "--title",
        default="RoadVision AI - 3D Viewer"
    )

    args = parser.parse_args()

    if args.scene:

        run_scene(
            Path(args.scene),
            args.title
        )

    else:

        test_viewer()