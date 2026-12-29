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

$$
\mathbf{p}_{\text{world}} = \mathbf{T}_{\text{world}\leftarrow\text{camera}}\mathbf{T}_{\text{camera}\leftarrow\text{velodyne}}\mathbf{p}_{\text{velodyne}}
$$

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

## Part 4: Temporal Static–Dynamic Scene Separation

Part 4 extends the global LiDAR reconstruction pipeline with temporal voxel consistency analysis. Points from multiple frames are transformed into the world coordinate system, grouped into fixed-size voxels, and evaluated according to how consistently each voxel is occupied over time.

Voxels observed across enough distinct frames and over a sufficient temporal span are treated as persistent static structure. Low-persistence observations are exported separately as dynamic or transient scene content.

### Features

- Builds a temporal occupancy map from world-coordinate LiDAR scans
- Counts each occupied voxel at most once per frame
- Tracks voxel observation count, first frame, last frame, and temporal span
- Uses configurable persistence thresholds for static-scene classification
- Searches neighboring voxels to tolerate LiDAR noise and voxel-boundary variation
- Performs two-pass processing:
  1. Builds the temporal voxel map
  2. Classifies points using the completed temporal history
- Separates persistent static points from dynamic or transient observations
- Applies independent voxel-grid downsampling to both output point clouds
- Exports static and dynamic/transient maps as PLY files
- Generates separate and combined bird's-eye-view visualizations
- Saves temporal voxel statistics and an aggregate classification summary

### Temporal Classification Configuration

The 100-frame reconstruction used:

| Parameter | Value |
|-----------|------:|
| Sequence | `00` |
| Frames | `000000–000099` |
| Frames processed | 100 |
| Frame stride | 1 |
| Temporal voxel size | 0.20 m |
| Minimum static observations | 4 frames |
| Minimum static frame span | 3 frames |
| Neighborhood radius | 1 voxel |
| Output voxel size | 0.10 m |

### Results

For the first 100 frames of KITTI odometry sequence `00`:

| Metric | Value |
|--------|------:|
| Temporal voxels created | 294,071 |
| Static points before output downsampling | 10,410,746 |
| Dynamic/transient points before output downsampling | 130,697 |
| Total classified points | 10,541,443 |
| Static classification percentage | 98.76% |
| Dynamic/transient classification percentage | 1.24% |
| Static points after downsampling | 1,023,048 |
| Dynamic/transient points after downsampling | 88,778 |

The large static proportion is expected because most LiDAR returns in the selected sequence correspond to persistent road surfaces, buildings, vegetation, poles, and other stationary infrastructure.

#### Persistent Static Map

![KITTI sequence 00 persistent static map](results/static_map_00_frames_000000_000099_bev.png)

This visualization contains points whose voxels received sufficient temporal support across the selected frames.

#### Dynamic and Transient Observations

![KITTI sequence 00 dynamic and transient observations](results/dynamic_points_00_frames_000000_000099_bev.png)

This output contains low-persistence observations. These may include moving vehicles or pedestrians, but they can also include distant, occluded, newly visible, or briefly observed static surfaces.

#### Combined Static–Dynamic Visualization

![KITTI sequence 00 combined static and dynamic visualization](results/static_dynamic_00_frames_000000_000099_bev.png)

The combined visualization makes it possible to compare persistent map structure against low-persistence scene content in the same world-coordinate view.

### Two-Pass Processing

Part 4 uses two passes over the selected point clouds.

#### Pass 1: Temporal-map construction

Each LiDAR scan is:

1. Loaded from its Velodyne binary file
2. Filtered using the configured region of interest
3. Transformed into the shared world coordinate system
4. Converted into temporal voxel indices
5. Added to the voxel observation history

At the end of the first pass, the system has recorded how often and over what frame span each world-space voxel was observed.

#### Pass 2: Point classification

Each world-coordinate point is then classified using the completed temporal map:

- A point is considered static when its voxel, or a nearby voxel, satisfies the temporal persistence criteria.
- Otherwise, it is classified as dynamic or transient.

The classified point clouds are accumulated across all selected frames and downsampled before export.

### Important Limitation

This method detects temporal persistence rather than semantic object motion. It does not identify object classes or explicitly estimate object velocity.

As a result, the dynamic/transient output may contain:

- Moving vehicles
- Pedestrians or cyclists
- Distant static geometry
- Occluded surfaces
- Newly visible structures
- Points near the beginning and end of the selected frame range
- Static surfaces affected by pose error, sensor noise, or voxel boundaries

The output should therefore be described as a **dynamic/transient classification baseline**, not as perfect moving-object detection.

### Generated Files

- `results/static_map_00_frames_000000_000099.ply`
- `results/dynamic_points_00_frames_000000_000099.ply`
- `results/static_map_00_frames_000000_000099_bev.png`
- `results/dynamic_points_00_frames_000000_000099_bev.png`
- `results/static_dynamic_00_frames_000000_000099_bev.png`
- `results/temporal_voxel_statistics_00.csv`
- `results/static_dynamic_summary_00.txt`
