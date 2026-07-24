from pathlib import Path
import numpy as np

def list_velodyne_files(velodyne_dir):
    """ Return all KITTI velodyne .bin files in numerical frame order"""

    velodyne_dir = Path(velodyne_dir)

    if not velodyne_dir.is_dir():
        raise FileNotFoundError(f"Velodyne directory not found: {velodyne_dir}")
    
    files = list(velodyne_dir.glob("*.bin"))
    if not files:
        raise ValueError(f"No .bin files were found in {velodyne_dir}")
    
    try:
        files.sort(key=lambda path: int(path.stem))
    except ValueError as error:
        raise ValueError("Velodyne filenames must contain numeric frame indices.") from error
    
    return files

def load_velodyne_scan(scan_path):
    """
    Load one KITTI Velodyne scan as an N x 4 float32 array.
    Each row contains:
        x, y, z, reflectance
    """
    scan_path = Path(scan_path)
    if not scan_path.is_file():
        raise FileNotFoundError(f"LiDAR scan not found: {scan_path}")
    
    values = np.fromfile(scan_path, dtype=np.float32)
    if values.size == 0:
        raise ValueError(f"LiDAR scan is empty: {scan_path}")
    
    if values.size % 4 != 0:
        raise ValueError(f"Invalid LiDAR scan {scan_path}: {values.size} values cannot be reshaped into groups of 4.")
    
    points = values.reshape(-1, 4)
    if not np.isfinite(points).all():
        raise ValueError(f"LiDAR scan contains NaN or infinite values: {scan_path}")

    return points

def filter_roi(points, x_min, x_max, y_min, y_max, z_min, z_max):
    """
    Keep only points inside a 3D region of interest.
    """

    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"Expected points with shape (N, 4), got {points.shape}")

    if x_min >= x_max:
        raise ValueError("x_min must be smaller than x_max.")

    if y_min >= y_max:
        raise ValueError("y_min must be smaller than y_max.")

    if z_min >= z_max:
        raise ValueError("z_min must be smaller than z_max.")

    mask = ((points[:, 0] >= x_min) & (points[:, 0] <= x_max) & (points[:, 1] >= y_min) & (points[:, 1] <= y_max) & (points[:, 2] >= z_min) & (points[:, 2] <= z_max))
    return points[mask]

def compute_lidar_statistics(points):
    """
    Compute geometric and reflectance statistics for one scan.
    """
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"Expected points with shape (N, 4), got {points.shape}")

    if len(points) == 0:
        raise ValueError("Cannot compute statistics for an empty point cloud.")

    xyz = points[:, :3]
    reflectance = points[:, 3]

    ranges = np.linalg.norm(xyz, axis=1) # sqrt(x^2 + y^2 + z^2)

    return {
        "point_count": int(len(points)),
        "x_min": float(xyz[:, 0].min()),
        "x_max": float(xyz[:, 0].max()),
        "y_min": float(xyz[:, 1].min()),
        "y_max": float(xyz[:, 1].max()),
        "z_min": float(xyz[:, 2].min()),
        "z_max": float(xyz[:, 2].max()),
        "mean_range": float(ranges.mean()),
        "max_range": float(ranges.max()),
        "reflectance_mean": float(reflectance.mean()),
        "reflectance_std": float(reflectance.std()),
        "reflectance_min": float(reflectance.min()),
        "reflectance_max": float(reflectance.max()),
    }

def select_frame_indices(total_frames, start_frame, num_frames, stride):
    """
    Select valid frame indices from a LiDAR sequence.
    """
    if total_frames <= 0:
        raise ValueError("total_frames must be positive.")

    if start_frame < 0:
        raise ValueError("start_frame cannot be negative.")

    if start_frame >= total_frames:
        raise ValueError(f"start_frame {start_frame} is outside a sequence containing {total_frames} frames.")

    if num_frames <= 0:
        raise ValueError("num_frames must be positive.")

    if stride <= 0:
        raise ValueError("stride must be positive.")

    stop_frame = min(start_frame + num_frames * stride, total_frames)
    return list(range(start_frame, stop_frame, stride))