## Part 1: KITTI Odometry and Pose Foundations

Part 1 establishes the transformation and coordinate-system foundation for multi-frame LiDAR reconstruction.

### Features

- Loads KITTI odometry ground-truth poses
- Converts `3 × 4` pose matrices into `4 × 4` homogeneous transformations
- Extracts translation and rotation components
- Validates rotation-matrix orthonormality and determinant
- Computes relative transforms between consecutive frames
- Measures frame-to-frame displacement and total traveled distance
- Compares the number of poses against the number of Velodyne scans
- Visualizes the ground-truth vehicle trajectory

### Results

For KITTI odometry sequence `00`:

- **Loaded poses:** 4,541
- **Velodyne frames:** 4,541
- **Pose-to-LiDAR count match:** Yes
- **Total traveled distance:** 3,724.187 m

#### First 100 Frames

![KITTI Sequence 00 trajectory for the first 100 frames](results/trajectory_00_first_100.png)

#### Full Sequence Trajectory

![KITTI Sequence 00 full ground-truth trajectory](results/trajectory_00_full.png)

### Generated Files

- `results/trajectory_00_first_100.png`
- `results/trajectory_00_full.png`
- `results/pose_summary_00.txt`

The trajectory is plotted in the camera `x-z` plane because KITTI's camera coordinate convention uses:

- **x:** right
- **y:** down
- **z:** forward

Using `x` horizontally and `z` vertically therefore provides a top-down view of the vehicle's motion through the sequence.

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

## Part 3: Coordinate Transforms and Multi-Frame Reconstruction

Part 3 transforms individual KITTI Velodyne scans into a shared world coordinate system and combines them into a multi-frame 3D reconstruction.

### Features

- Loads and validates KITTI Velodyne-to-camera calibration
- Converts calibration matrices into homogeneous `4 × 4` transforms
- Transforms LiDAR points from the Velodyne frame into the reference camera frame
- Applies frame-specific KITTI ground-truth poses
- Preserves point reflectance during coordinate transformation
- Validates transformations using forward-and-inverse round trips
- Accumulates multiple LiDAR scans in a shared world coordinate system
- Applies voxel-grid downsampling to reduce redundant points
- Exports the reconstructed map as a PLY point cloud
- Generates world-frame BEV and 3D visualizations
- Saves per-frame and aggregate reconstruction statistics

### Transformation Chain

For every LiDAR point:

\[
\mathbf{p}_{world}
=
\mathbf{T}_{world\leftarrow camera}
\mathbf{T}_{camera\leftarrow velodyne}
\mathbf{p}_{velodyne}
\]

The KITTI pose places the reference camera in the world frame, while the calibration matrix accounts for the rotation and translation between the Velodyne sensor and the camera.

### Sample Reconstruction

#### Bird's-Eye View

![KITTI sequence 00 multi-frame reconstruction](results/reconstruction_00_frames_000000_000099_bev.png)

#### 3D Reconstruction

![KITTI sequence 00 3D reconstruction](results/reconstruction_00_frames_000000_000099_3d.png)

### Generated Files

- `results/reconstruction_00_frames_000000_000099.ply`
- `results/reconstruction_00_frames_000000_000099_bev.png`
- `results/reconstruction_00_frames_000000_000099_3d.png`
- `results/reconstruction_statistics_00.csv`
- `results/reconstruction_summary_00.txt`

Dynamic vehicles and pedestrians are not removed during Part 3. Static and dynamic scene separation is implemented in Part 4.