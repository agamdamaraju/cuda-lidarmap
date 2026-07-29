from pathlib import Path
import numpy as np

def _matrix_3x4_to_4x4(matrix):
    """
    Convert a 3x4 rigid transformation matrix into a 4x4
    homogeneous transformation matrix.
    """
    matrix = np.asarray(matrix, dtype=np.float64)

    if matrix.shape != (3,4):
        raise ValueError(f"Expected a 3x4 matrix, but received {matrix.shape}.")
    
    homogeneous = np.eye(4, dtype=np.float64)
    homogeneous[:3, :4] = matrix

    return homogeneous

def validate_rigid_transform(transform, name, atol = 1e-5):
    """
    Validate that a matrix is a finite and approximately rigid
    4x4 homogeneous transformation.
    """
    transform = np.asarray(transform, dtype=np.float64)
    if transform.shape != (4,4):
        raise ValueError(f"{name} must have shape (4, 4), but received {transform.shape}.")
    
    if not np.all(np.isfinite(transform)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    
    expected_last_row = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    if not np.allclose(transform[3], expected_last_row, atol=atol):
        raise ValueError(f"{name} has an invalid homogeneous last row: {transform[3]}.")
    
    rotation = transform[:3, :3]
    identity = np.eye(3, dtype=np.float64)

    if not np.allclose(rotation.T @ rotation, identity, atol=atol):
        raise ValueError(f"{name} rotation matrix is not orthonormal.")
    
    determinant = np.linalg.det(rotation)

    if not np.isclose(determinant, 1.0, atol=atol):
        raise ValueError(f"{name} rotation determinant must be approximately 1, but received {determinant:.8f}.")
    
def load_kitti_calibration(calibration_path):
    """
    Load matrices from a KITTI odometry calibration file.

    KITTI sequence calibration files normally contain:
        P0, P1, P2, P3, and Tr
    """
    calibration_path = Path(calibration_path)

    if not calibration_path.is_file():
        raise FileNotFoundError(f"Calibration file not found: {calibration_path}")
    
    calibration = {}

    with calibration_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            
            if not line: continue

            if ":" not in line:
                raise ValueError(f"Invalid calibration line {line_number}: {line}")

            key, values_text = line.split(":", maxsplit=1)

            try:
                values = np.array([float(value) for value in values_text.split()], dtype=np.float64)

            except ValueError as error:
                raise ValueError(f"Could not parse numeric values on calibration line {line_number}.") from error

            if values.size != 12:
                raise ValueError(f"Calibration entry {key!r} contains {values.size} values; expected 12.")

            calibration[key] = values.reshape(3, 4)
    return calibration

def load_velodyne_to_camera_transform(calibration_path):
    """
    Load the Velodyne-to-reference-camera transform from KITTI calibration data.
    """
    calibration = load_kitti_calibration(calibration_path)
    possible_keys = ("Tr", "Tr_velo_to_cam", "Tr_velo_cam")
    transform_key = next((key for key in possible_keys if key in calibration), None)

    if transform_key is None:
        raise KeyError(f"Could not find a Velodyne-to-camera transform. Available calibration entries: {list(calibration)}")
    
    transform = _matrix_3x4_to_4x4(calibration[transform_key])
    validate_rigid_transform(transform, name="T_camera_velodyne", atol=1e-4)
    return transform