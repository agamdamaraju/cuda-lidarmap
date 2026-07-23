import numpy as np

def validate_homogenious_pose(pose, atol=1e-5):
    """Validate basic mathematical properties of a 4x4 rigid transform"""
    errors = []
    if pose.shape != (4,4):
        return False, [f"Expected shape (4,4), got {pose.shape}."]
    
    expected_bottom_row = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    if not np.allclose(pose[3], expected_bottom_row, atol=atol):
        errors.append("Invalid homogenious bottom row.")

    rotation = pose[:3, :3]
    identity = np.eye(3, dtype=np.float64)

    if not np.allclose(rotation.T @ rotation, identity, atol=atol):
        errors.append(f"Rotation matrix is not orthonormal.")

    determinant = np.linalg.det(rotation)

    if not np.isclose(determinant, 1.0, atol=atol):
        errors.append(f"Rotation determinant should be 1, but is {determinant:.8f}.")

    return len(errors) == 0, errors

def validate_pose_sequence(poses):
    """
    Raise an error if any pose is invalid
    """
    if not poses:
        raise ValueError("Pose sequence is empty.")
    
    for index, pose in enumerate(poses):
        is_valid, errors = validate_homogenious_pose(pose)
        if not is_valid:
            joined_errors = "; ".join(errors)
            raise ValueError(f"Invalid pose at index {index}: {joined_errors}")