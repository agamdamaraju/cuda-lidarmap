import numpy as np
from src.calibration import validate_rigid_transform

def to_homogeneous(points_xyz):
    """
    Convert an Nx3 XYZ array into an Nx4 homogeneous array.
    """
    points_xyz = np.asarray(points_xyz)

    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError(f"points_xyz must have shape (N, 3), but received {points_xyz.shape}.")

    if not np.all(np.isfinite(points_xyz)):
        raise ValueError("points_xyz contains NaN or infinite values.")

    ones = np.ones((points_xyz.shape[0], 1), dtype=points_xyz.dtype,)
    return np.hstack((points_xyz, ones))

def transform_xyz(points_xyz, transform):
    """
    Apply a 4x4 rigid transformation to an N x 3 point array.
    """
    points_xyz = np.asarray(points_xyz, dtype=np.float64)
    transform = np.asarray(transform, dtype=np.float64)
    validate_rigid_transform(transform, name="point_transform", atol=1e-4)
    homogeneous_points = to_homogeneous(points_xyz)
    transformed_homogeneous = homogeneous_points @ transform.T
    transformed_xyz = transformed_homogeneous[:, :3]

    if not np.all(np.isfinite(transformed_xyz)):
        raise ValueError("The transformed point cloud contains NaN or infinite values.")

    return transformed_xyz

def compose_transforms(first_transform, second_transform):
    """
    Compose two transforms.

    The returned matrix applies second_transform first and then first_transform.
    """
    first_transform = np.asarray(first_transform, dtype=np.float64)
    second_transform = np.asarray(second_transform, dtype=np.float64)

    validate_rigid_transform(first_transform, name="first_transform", atol=1e-4)
    validate_rigid_transform(second_transform, name="second_transform", atol=1e-4)

    composed = first_transform @ second_transform

    validate_rigid_transform(composed, name="composed_transform", atol=1e-4)
    return composed

def transform_lidar_to_world(lidar_points, world_from_camera, camera_from_velodyne):
    """
    Transform an N x 4 LiDAR scan from the Velodyne frame into the world frame while preserving reflectance.
    """
    lidar_points = np.asarray(lidar_points)

    if lidar_points.ndim != 2 or lidar_points.shape[1] != 4:
        raise ValueError(f"lidar_points must have shape (N, 4), but received {lidar_points.shape}.")

    xyz_velodyne = lidar_points[:, :3]
    reflectance = lidar_points[:, 3:4]

    world_from_velodyne = compose_transforms(world_from_camera, camera_from_velodyne)

    xyz_world = transform_xyz(xyz_velodyne, world_from_velodyne)

    transformed_points = np.hstack(
        (
            xyz_world.astype(np.float32),
            reflectance.astype(np.float32)
        )
    )
    return transformed_points

def invert_transform(transform):
    """
    Compute the inverse of a rigid 4x4 transformation.
    """
    transform = np.asarray(transform, dtype=np.float64)
    validate_rigid_transform(transform, name="transform_to_invert", atol=1e-4)

    rotation = transform[:3, :3]
    translation = transform[:3, 3]

    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -(rotation.T @ translation)

    validate_rigid_transform(inverse, name="inverse_transform", atol=1e-4)
    return inverse