## Part 1: KITTI Odometry and Pose Foundations

Part 1 establishes the transformation and coordinate-system foundation
for multi-frame LiDAR reconstruction.

The implementation:

- Loads KITTI odometry ground-truth poses
- Converts 3×4 matrices into 4×4 homogeneous transformations
- Extracts translation and rotation components
- Validates rotation orthonormality and determinant
- Computes relative transforms between frames
- Measures trajectory displacement and total traveled distance
- Compares pose count against the number of Velodyne frames
- Visualizes the ground-truth vehicle trajectory

### Outputs

- `results/trajectory_00_first_100.png`
- `results/trajectory_00_full.png`
- `results/pose_summary_00.txt`

The trajectory is shown in the camera x-z plane because KITTI's camera
coordinate convention uses x for rightward motion, y for downward motion,
and z for forward motion.

## Part 2: LiDAR Loading and Inspection

Part 2 implements a validated KITTI Velodyne loading and inspection pipeline.

### Features

- Discovers Velodyne `.bin` files in numerical frame order
- Loads each scan as an `N × 4` float32 array
- Separates XYZ geometry and reflectance values
- Validates scan structure and finite values
- Associates each LiDAR scan with its corresponding ground-truth pose
- Applies a configurable three-dimensional region-of-interest (ROI) filter
- Computes raw and filtered point-cloud statistics
- Saves bird's-eye-view (BEV) visualizations colored by point height
- Processes multiple frames incrementally to minimize memory usage

### Velodyne Coordinate System

KITTI Velodyne scans use the following convention:

- **x:** forward
- **y:** left
- **z:** upward

### Sample Outputs

#### Bird's-Eye View (BEV)

| Frame | Visualization |
|-------|---------------|
| 000000 | ![](results/lidar_frame_000000_bev.png) |
| 000050 | ![](results/lidar_frame_000050_bev.png) |
| 000099 | ![](results/lidar_frame_000099_bev.png) |

#### Generated Files

- `results/lidar_frame_statistics_00.csv`
- `results/lidar_sequence_summary_00.txt`

The LiDAR points remain in the local Velodyne coordinate frame during Part 2. Calibration and transformation into a common world coordinate system are implemented in **Part 3**.