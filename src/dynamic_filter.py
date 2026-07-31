from dataclasses import dataclass
import numpy as np
from src.temporal_occupancy import (TemporalVoxelMap, points_to_voxel_indices)

@dataclass
class ClassifiedPointCloud:
    static_points: np.ndarray
    dynamic_points: np.ndarray
    static_mask: np.ndarray

def classify_world_points(points_world, temporal_map):
    """
    Classify world-frame points using temporal voxel persistence.
    """
    points_world = np.asarray(points_world, dtype=np.float32)

    if (points_world.ndim != 2 or points_world.shape[1] != 4):
        raise ValueError(f"points_world must have shape (N, 4), but received {points_world.shape}.")

    if points_world.shape[0] == 0:
        empty_mask = np.empty(0, dtype=bool)
        return ClassifiedPointCloud(static_points=points_world.copy(), dynamic_points=points_world.copy(), static_mask=empty_mask)

    voxel_indices = points_to_voxel_indices(points_world[:, :3], temporal_map.config.voxel_size)
    static_mask = np.zeros(points_world.shape[0], dtype=bool)

    classification_cache = {}

    for point_index, voxel_index in enumerate(voxel_indices):
        voxel_key = (int(voxel_index[0]), int(voxel_index[1]), int(voxel_index[2]))
        is_static = classification_cache.get(voxel_key)

        if is_static is None:
            is_static = (temporal_map.is_static_with_neighborhood( voxel_key))
            classification_cache[voxel_key] = (is_static)

        static_mask[point_index] = is_static

    return ClassifiedPointCloud(static_points=points_world[static_mask], dynamic_points=points_world[~static_mask], static_mask=static_mask)

def combine_classified_clouds( classified_clouds, ):
    """
    Combine static and dynamic points from multiple frames.
    """
    if not classified_clouds:
        raise ValueError("classified_clouds cannot be empty.")

    static_arrays = [cloud.static_points for cloud in classified_clouds if cloud.static_points.shape[0] > 0]
    dynamic_arrays = [cloud.dynamic_points for cloud in classified_clouds if cloud.dynamic_points.shape[0] > 0]
    static_points = (np.concatenate(static_arrays, axis=0) if static_arrays else np.empty((0, 4), dtype=np.float32))
    dynamic_points = (np.concatenate(dynamic_arrays, axis=0) if dynamic_arrays else np.empty((0, 4), dtype=np.float32))

    return static_points, dynamic_points