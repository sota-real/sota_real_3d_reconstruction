"""Open3D 渲染与 GLB 导出。

- :func:`frustum_lineset`：单张图的相机视锥体线框
- :func:`render_open3d`：交互窗口（可截图）
- :func:`render_offscreen`：无窗口截图（报告用）
- :func:`export_glb`：网格 + 点云 + 视锥体 -> GLB（任何 3D 查看器 / Blender 可打开）
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from sota_real_3d_reconstruction.geometry import bbox_diag
from sota_real_3d_reconstruction.types import CameraView, ReconstructionResult

PALETTE = [
    (0.95, 0.30, 0.20), (0.20, 0.55, 0.95), (0.20, 0.80, 0.35),
    (0.95, 0.70, 0.10), (0.70, 0.30, 0.90), (0.10, 0.80, 0.80),
    (0.90, 0.40, 0.70), (0.40, 0.90, 0.50), (0.50, 0.50, 0.90),
    (0.85, 0.85, 0.20), (0.20, 0.90, 0.90), (0.80, 0.20, 0.40),
    (0.40, 0.60, 0.20), (0.60, 0.20, 0.80),
]


def frustum_lineset(view: CameraView, depth: float, color: Sequence[float]):
    """把图像四角按内参投到 depth 深度平面，连同光心组成视锥体线框。"""
    import open3d as o3d

    K, pose = view.intrinsics, view.extrinsics
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    corners_px = [(0, 0), (view.width, 0), (view.width, view.height), (0, view.height)]
    corners_cam = [np.array([(u - cx) / fx * depth, (v - cy) / fy * depth, depth]) for u, v in corners_px]
    rotation, translation = pose[:3, :3], pose[:, 3]
    center = -rotation.T @ translation
    corners_world = [rotation.T @ (corner - translation) for corner in corners_cam]

    points = np.stack([center, *corners_world])
    lines = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]
    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(points),
        lines=o3d.utility.Vector2iVector(lines),
    )
    line_set.colors = o3d.utility.Vector3dVector([list(color)] * len(lines))
    return line_set


def cloud_geometry(points: np.ndarray, colors: np.ndarray):
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, np.float64))
    cloud.colors = o3d.utility.Vector3dVector(np.asarray(colors, np.float64) / 255.0)
    return cloud


def frustums(result: ReconstructionResult, depth: float | None = None, scale: float = 0.15):
    """所有视图的视锥体；深度默认取点云包围盒对角线的 15%。"""
    if depth is None:
        depth = scale * bbox_diag(result.points)
    return [frustum_lineset(v, depth, PALETTE[i % len(PALETTE)]) for i, v in enumerate(result.views)]


def _configure(vis, point_size: float, show_back_face: bool = True):
    option = vis.get_render_option()
    option.background_color = np.array([1.0, 1.0, 1.0])
    option.point_size = point_size
    option.mesh_show_back_face = show_back_face      # 重建网格可能有翻转面，双面渲染更直观
    return option


def render_open3d(result: ReconstructionResult, mesh=None, frustum_depth: float | None = None,
                  screenshot=None, show: bool = True, point_size: float = 2.0) -> list:
    """交互窗口渲染点云 + 视锥体（+ 可选网格）。``screenshot`` 给定时先截图再决定是否交互。"""
    import open3d as o3d

    geometries = ([mesh] if mesh is not None else [])
    geometries += [cloud_geometry(result.points, result.colors)] if len(result.points) else []
    geometries += frustums(result, frustum_depth)
    scene_size = bbox_diag(result.points)
    geometries.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1 * scene_size))

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=f"sota-real-3d-reconstruction - {result.method}", width=1280, height=800, visible=show)
    for geometry in geometries:
        vis.add_geometry(geometry)
    _configure(vis, point_size)
    vis.poll_events()
    vis.update_renderer()
    if screenshot is not None:
        screenshot = Path(screenshot)
        screenshot.parent.mkdir(parents=True, exist_ok=True)
        vis.capture_screen_image(str(screenshot), do_render=True)
        print(f"  截图已保存: {screenshot}")
    if show:
        vis.run()
    vis.destroy_window()
    return geometries


def render_offscreen(geometries: list, path, point_size: float = 2.5, zoom: float = 0.45,
                     size: tuple[int, int] = (1500, 800)) -> Path:
    """无窗口截图：固定视角参数，保证各方案截图口径一致。"""
    import open3d as o3d

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="render", width=size[0], height=size[1], visible=False)
    for g in geometries:
        vis.add_geometry(g)
    _configure(vis, point_size)
    vis.poll_events()
    vis.update_renderer()
    vis.reset_view_point(True)
    vis.get_view_control().set_zoom(zoom)
    vis.poll_events()
    vis.update_renderer()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vis.capture_screen_image(str(path), do_render=True)
    vis.destroy_window()
    print("  ->", path.name)
    return path


def export_glb(
    result: ReconstructionResult,
    path: str | Path,
    mesh=None,
    max_points: int = 200_000,
    include_frustums: bool = True,
    include_points: bool = True,
) -> Path:
    """导出 GLB（gltf 二进制）。``mesh`` 为 None 则只导出点云；点数超过 max_points 随机降采样。"""
    import trimesh

    scene = trimesh.Scene()
    if mesh is not None and len(mesh.triangles):
        surface = trimesh.Trimesh(
            vertices=np.asarray(mesh.vertices),
            faces=np.asarray(mesh.triangles),
            vertex_colors=np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None,
            process=False,
        )
        scene.add_geometry(surface, node_name="surface")
        print(f"  GLB<surface>: {len(surface.vertices):,} 顶点 / {len(surface.faces):,} 三角面")

    if include_points and len(result.points):
        points, colors = result.points, result.colors
        if len(points) > max_points:
            index = np.random.default_rng(0).choice(len(points), max_points, replace=False)
            points, colors = points[index], colors[index]
        scene.add_geometry(trimesh.PointCloud(points.astype(np.float64), colors=colors.astype(np.uint8)),
                           node_name="points")
        print(f"  GLB<points>: {len(points):,} 点")

    if include_frustums and result.views:
        segments, seg_colors = [], []
        depth = 0.15 * bbox_diag(result.points)
        for index, view in enumerate(result.views):
            lineset = frustum_lineset(view, depth, (1, 1, 1))
            pts = np.asarray(lineset.points)
            for a, b in np.asarray(lineset.lines):
                segments.append(pts[[a, b]])
            seg_colors += [PALETTE[index % len(PALETTE)]] * len(lineset.lines)
        path3d = trimesh.path.Path3D(
            entities=[trimesh.path.entities.Line(np.arange(2) + 2 * i) for i in range(len(segments))],
            vertices=np.concatenate(segments, axis=0),
        )
        path3d.colors = seg_colors
        scene.add_geometry(path3d, node_name="frustums")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(file_obj=str(path))
    print(f"  GLB 已保存: {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return path
