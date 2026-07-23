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