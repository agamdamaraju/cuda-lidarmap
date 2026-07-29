from pathlib import Path
import numpy as np


def filter_world_points(points, *, x_limits = None, y_limits = None, z_limits = None):
    """
    Optionally filter world-frame points by coordinate limits.
    """
    points = np.asarray(points)

    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"points must have shape (N, 4), but received {points.shape}.")

    mask = np.ones(points.shape[0], dtype=bool)

    if x_limits is not None:
        mask &= ((points[:, 0] >= x_limits[0]) & (points[:, 0] <= x_limits[1]))

    if y_limits is not None:
        mask &= ((points[:, 1] >= y_limits[0]) & (points[:, 1] <= y_limits[1]))

    if z_limits is not None:
        mask &= ((points[:, 2] >= z_limits[0]) & (points[:, 2] <= z_limits[1]))

    return points[mask]

def voxel_downsample(points, voxel_size):
    """
    Downsample an N x 4 point cloud by averaging points that fall inside the same voxel.
    """
    points = np.asarray(points, dtype=np.float32)

    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"points must have shape (N, 4), but received {points.shape}.")

    if voxel_size <= 0:
        raise ValueError("voxel_size must be greater than zero.")

    if points.shape[0] == 0:
        return points.copy()

    xyz = points[:, :3].astype(np.float64)
    reflectance = points[:, 3].astype(np.float64)

    voxel_indices = np.floor(xyz / voxel_size).astype(np.int64)
    _, inverse_indices = np.unique(voxel_indices, axis=0, return_inverse=True)
    voxel_count = int(inverse_indices.max()) + 1

    xyz_sums = np.zeros((voxel_count, 3), dtype=np.float64)
    reflectance_sums = np.zeros(voxel_count, dtype=np.float64)
    counts = np.zeros(voxel_count, dtype=np.int64)

    np.add.at(xyz_sums, inverse_indices, xyz)
    np.add.at(reflectance_sums, inverse_indices, reflectance)
    np.add.at(counts, inverse_indices, 1)

    downsampled_xyz = xyz_sums / counts[:, None]
    downsampled_reflectance = reflectance_sums / counts

    downsampled = np.column_stack((downsampled_xyz, downsampled_reflectance))
    return downsampled.astype(np.float32)

def compute_point_cloud_bounds(points):
    """
    Compute axis-aligned coordinate bounds for an N x 4 cloud.
    """
    points = np.asarray(points)

    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"points must have shape (N, 4), but received {points.shape}.")

    if points.shape[0] == 0:
        raise ValueError("Cannot compute bounds for an empty point cloud.")

    xyz = points[:, :3]

    return {
        "x_min": float(np.min(xyz[:, 0])),
        "x_max": float(np.max(xyz[:, 0])),
        "y_min": float(np.min(xyz[:, 1])),
        "y_max": float(np.max(xyz[:, 1])),
        "z_min": float(np.min(xyz[:, 2])),
        "z_max": float(np.max(xyz[:, 2]))
    }

def save_point_cloud_ply(output_path, points):
    """
    Save an N x 4 XYZ-reflectance point cloud as an ASCII PLY file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    points = np.asarray(points, dtype=np.float32)

    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"points must have shape (N, 4), but received {points.shape}.")

    if not np.all(np.isfinite(points)):
        raise ValueError("Cannot export a point cloud containing NaN or infinite values.")

    with output_path.open("w", encoding="utf-8") as file:
        file.write("ply\n")
        file.write("format ascii 1.0\n")
        file.write(f"element vertex {points.shape[0]}\n")
        file.write("property float x\n")
        file.write("property float y\n")
        file.write("property float z\n")
        file.write("property float reflectance\n")
        file.write("end_header\n")

        np.savetxt(file, points, fmt="%.6f %.6f %.6f %.6f")