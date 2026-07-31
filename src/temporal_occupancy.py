from collections import defaultdict
from dataclasses import dataclass
import numpy as np

VoxelKey = tuple[int, int, int]

@dataclass(frozen=True)
class TemporalOccupancyConfig:
    """
    Configuration values used by the temporal occupancy map.
    """
    voxel_size: float = 0.20
    minimum_static_observations: int = 4
    minimum_static_frame_span: int = 3
    neighborhood_radius: int = 1

    def __post_init__(self) -> None:
        if self.voxel_size <= 0:
            raise ValueError("voxel_size must be greater than zero.")

        if self.minimum_static_observations <= 0:
            raise ValueError("minimum_static_observations must be greater than zero.")

        if self.minimum_static_frame_span < 0:
            raise ValueError("minimum_static_frame_span cannot be negative.")

        if self.neighborhood_radius < 0:
            raise ValueError("neighborhood_radius cannot be negative.")
        
def points_to_voxel_indices(points_xyz, voxel_size):
    """
    Convert world-frame XYZ points into integer voxel indices.
    """
    points_xyz = np.asarray(points_xyz, dtype=np.float64)

    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError(f"points_xyz must have shape (N, 3), but received {points_xyz.shape}.")

    if voxel_size <= 0:
        raise ValueError("voxel_size must be greater than zero.")

    if not np.all(np.isfinite(points_xyz)):
        raise ValueError("points_xyz contains NaN or infinite values.")

    return np.floor(points_xyz / voxel_size).astype(np.int64)

def unique_voxel_keys(points_xyz, voxel_size):
    """
    Return the unique voxels occupied by one point-cloud frame.
    """
    voxel_indices = points_to_voxel_indices(points_xyz, voxel_size)

    if voxel_indices.shape[0] == 0: return set()

    unique_indices = np.unique(voxel_indices, axis=0)

    return {(int(index[0]), int(index[1]), int(index[2])) for index in unique_indices}

@dataclass
class VoxelTemporalRecord:
    observation_count: int
    first_frame: int
    last_frame: int

class TemporalVoxelMap:
    """
    Tracks how often world-space voxels are observed across frames.
    """
    def __init__(self, config: TemporalOccupancyConfig):
        self.config = config
        self._records = {}
        self._frame_voxels = {}

    def update(self, frame_index, points_world_xyz):
        """
        Add one frame's world-coordinate observations.
        """
        if frame_index < 0:
            raise ValueError("frame_index cannot be negative.")

        occupied_voxels = unique_voxel_keys(points_world_xyz, self.config.voxel_size)
        self._frame_voxels[frame_index] = occupied_voxels

        for voxel_key in occupied_voxels:
            record = self._records.get(voxel_key)

            if record is None:
                self._records[voxel_key] = (VoxelTemporalRecord(observation_count=1, first_frame=frame_index, last_frame=frame_index))
            else:
                record.observation_count += 1
                record.last_frame = frame_index

    @property
    def records(self):
        return self._records

    @property
    def frame_voxels(self):
        return self._frame_voxels

    def get_record(self, voxel_key):
        return self._records.get(voxel_key)
    
    def is_directly_static(self, voxel_key):
        """
        Return True when a voxel satisfies the direct persistence rules.
        """
        record = self._records.get(voxel_key)

        if record is None: return False

        frame_span = (record.last_frame - record.first_frame)
        return (record.observation_count >= self.config.minimum_static_observations and frame_span >= self.config.minimum_static_frame_span)
    
    def is_static_with_neighborhood(self, voxel_key):
        """
        Check the voxel and nearby voxels for static persistence.
        """
        if self.is_directly_static(voxel_key): return True

        radius = self.config.neighborhood_radius

        if radius == 0: return False

        vx, vy, vz = voxel_key

        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                for dz in range(-radius, radius + 1):
                    neighbor = (vx + dx, vy + dy, vz + dz)

                    if self.is_directly_static(neighbor): return True

        return False
    
    def static_voxel_keys(self):
        """
        Return all directly persistent static voxel keys.
        """
        return {voxel_key for voxel_key in self._records if self.is_directly_static(voxel_key)}