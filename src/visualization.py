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