from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_lidar_bev(points, output_path, title, point_size = 0.3):
    """
    Save a bird's-eye-view plot of one LiDAR scan.

    Horizontal axis: LiDAR y
    Vertical axis: LiDAR x
    Point color: height z
    """
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"Expected points with shape (N, 4), got {points.shape}")

    if len(points) == 0:
        raise ValueError("Cannot visualize an empty point cloud.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    figure, axis = plt.subplots(figsize=(10, 10))
    scatter = axis.scatter(y, x, c=z, s=point_size, cmap="viridis")
    axis.scatter(0.0, 0.0, marker="^", s=100, label="LiDAR")

    axis.set_xlabel("LiDAR y: left (+) / right (-), meters")
    axis.set_ylabel("LiDAR x: forward, meters")
    axis.set_title(title)
    axis.axis("equal")
    axis.grid(True)
    axis.legend()

    colorbar = figure.colorbar(scatter, ax=axis)
    colorbar.set_label("Height z (meters)")

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)

    print(f"Saved LiDAR BEV: {output_path}") 

def _sample_points_for_plot(points, maximum_points, random_seed=42):
    """
    Randomly sample a point cloud when it is too large to plot.
    """
    if maximum_points <= 0:
        raise ValueError("maximum_points must be greater than zero.")

    if points.shape[0] <= maximum_points: return points

    random_generator = np.random.default_rng(random_seed)
    selected_indices = random_generator.choice(points.shape[0], size=maximum_points, replace=False)

    return points[selected_indices]

def plot_world_bev(points_world, output_path, title, maximum_points = 300_000):
    """
    Save a top-down visualization of a world-frame reconstruction.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    points_world = np.asarray(points_world)

    if points_world.ndim != 2 or points_world.shape[1] != 4:
        raise ValueError(f"points_world must have shape (N, 4), but received {points_world.shape}.")

    if points_world.shape[0] == 0:
        raise ValueError("Cannot visualize an empty point cloud.")

    sampled = _sample_points_for_plot(points_world, maximum_points=maximum_points)

    world_x = sampled[:, 0]
    world_y = sampled[:, 1]
    world_z = sampled[:, 2]

    height = -world_y

    figure, axis = plt.subplots(figsize=(12, 10))

    scatter = axis.scatter(world_x, world_z, c=height, s=0.4, alpha=0.8, cmap="viridis", linewidths=0)
    axis.set_title(title)
    axis.set_xlabel("World x — right (m)")
    axis.set_ylabel("World z — forward (m)")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, alpha=0.2)

    colorbar = figure.colorbar(scatter, ax=axis)
    colorbar.set_label("Approximate height, -world y (m)")

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)

def plot_world_3d(points_world, output_path, title, maximum_points = 150_000):
    """
    Save a sampled 3D visualization of the reconstructed map.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    points_world = np.asarray(points_world)

    if points_world.ndim != 2 or points_world.shape[1] != 4:
        raise ValueError(f"points_world must have shape (N, 4), but received {points_world.shape}.")

    if points_world.shape[0] == 0:
        raise ValueError("Cannot visualize an empty point cloud.")

    sampled = _sample_points_for_plot(points_world, maximum_points=maximum_points)

    world_x = sampled[:, 0]
    world_z = sampled[:, 2]
    height = -sampled[:, 1]

    figure = plt.figure(figsize=(14, 10))
    axis = figure.add_subplot(111, projection="3d")

    scatter = axis.scatter(world_x, world_z, height, c=height, s=0.3, alpha=0.7, cmap="viridis", linewidths=0)

    axis.set_title(title)
    axis.set_xlabel("World x — right (m)")
    axis.set_ylabel("World z — forward (m)")
    axis.set_zlabel("Height, -world y (m)")

    colorbar = figure.colorbar(scatter, ax=axis, shrink=0.7, pad=0.1)
    colorbar.set_label("Approximate height (m)")

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)

def plot_static_dynamic_bev(static_points, dynamic_points, output_path, title, maximum_static_points = 250_000, maximum_dynamic_points = 100_000):
    """
    Plot static and dynamic/transient points in one world-frame BEV.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    static_points = np.asarray(static_points)
    dynamic_points = np.asarray(dynamic_points)

    if (static_points.ndim != 2 or static_points.shape[1] != 4):
        raise ValueError("static_points must have shape (N, 4).")

    if (dynamic_points.ndim != 2 or dynamic_points.shape[1] != 4):
        raise ValueError("dynamic_points must have shape (N, 4).")

    if (static_points.shape[0] == 0 and dynamic_points.shape[0] == 0):
        raise ValueError("Cannot plot two empty point clouds.")

    sampled_static = _sample_points_for_plot(static_points, maximum_points=maximum_static_points)
    sampled_dynamic = _sample_points_for_plot(dynamic_points, maximum_points=maximum_dynamic_points)

    figure, axis = plt.subplots(figsize=(12, 10))

    if sampled_static.shape[0] > 0:
        axis.scatter(sampled_static[:, 0], sampled_static[:, 2], s=0.35, alpha=0.45, label="Static", linewidths=0)

    if sampled_dynamic.shape[0] > 0:
        axis.scatter(sampled_dynamic[:, 0], sampled_dynamic[:, 2], s=1.0, alpha=0.75, label="Dynamic / transient", linewidths=0)

    axis.set_title(title)
    axis.set_xlabel("World x — right (m)")
    axis.set_ylabel("World z — forward (m)")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, alpha=0.2)
    axis.legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)