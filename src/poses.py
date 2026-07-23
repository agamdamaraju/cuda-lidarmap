from pathlib import Path
import numpy as np

def load_kitti_poses(pose_path):
    """
    Load KITTI odometry poses from text file.

    Every line has 12 values representing row major 3x4 pose.
    Every pose is converted into 4x4 homogenious transformation.
    """

    pose_path = Path(pose_path)
    if not pose_path.is_file():
        raise FileNotFoundError(f"Pose file not found: {pose_path}")
    
    poses = []

    with pose_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped_line = line.strip()
            if not stripped_line: continue

            values = np.fromstring(stripped_line, sep=" ", dtype=np.float64)
            if values.size != 12:
                raise ValueError(f"Line {line_number}: expected 12 values, but found {values.size}.")
            
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :4] = values.reshape(3, 4)
            poses.append(pose)
    
    if not poses: raise ValueError(f"No valid poses found in {pose_path}")
    return poses

def extract_translation(pose):
    """Return the translation vector from one 4x4 pose."""
    if pose.shape != (4, 4):
        raise ValueError(f"Expected pose shape (4, 4), got {pose.shape}")

    return pose[:3, 3].copy()

def extract_rotation(pose):
    """Return the rotation matrix from one 4x4 pose"""
    if pose.shape != (4,4):
        raise ValueError(f"Expected pose shape (4,4), got {pose.shape}")
    
    return pose[:3, :3].copy()


def extract_trajectory(poses):
    "Return an Nx3 array of traslation vectors"
    if not poses: raise ValueError("Cannot extract a trajectory from an empty pose list.")
    return np.stack([extract_translation(pose) for pose in poses], axis=0)

def compute_relative_transform(pose_source, pose_target):
    """
    Compute the transform from the source frame to the target frame

    T_source_target = inverse(T_world_source) @ T_world_target
    """
    if pose_source.shape != (4,4) or pose_target.shape != (4,4):
        raise ValueError("Both poses must have shape (4,4)")

    return np.linalg.inv(pose_source) @ pose_target

def compute_step_distances(trajectory):
    """
    Computer Euclidean displacement between consecutive  positions
    """
    if trajectory.ndim != 2 or trajectory.shape[1] != 3:
        raise ValueError("Trajectory must have shape (N,3)")
    
    if len(trajectory) < 2:
        return np.empty(0, dtype=np.float64)
    
    displacement = np.diff(trajectory, axis=0)
    return np.linalg.norm(displacement, axis=1)

def compute_total_distance(trajectory):
    """Compute total traveled distance along the trajectory"""
    step_distances = compute_step_distances(trajectory)
    return float(step_distances.sum())