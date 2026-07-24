from dataclasses import dataclass
from pathlib import Path
import numpy as np

@dataclass
class LidarFrame:
    """
    Store one LiDAR scan together with its frame index and pose.
    """

    index: int
    path: Path
    points: np.ndarray
    pose: np.ndarray

    @property
    def xyz(self):
        """Return only the x, y and z coordinates"""
        return self.points[:, :3]
    
    @property
    def reflectance(self):
        """Return the reflectance values"""
        return self.points[:, 3]