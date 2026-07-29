import argparse, csv, sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import load_velodyne_to_camera_transform
from src.lidar import list_velodyne_files, load_velodyne_scan
from src.poses import load_kitti_poses
from src.reconstruction import (compute_point_cloud_bounds, save_point_cloud_ply, voxel_downsample)
from src.transforms import (compose_transforms, invert_transform, transform_lidar_to_world, transform_xyz)
from src.visualization import plot_world_3d, plot_world_bev

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=("Reconstruct multiple KITTI Velodyne frames in a shared world coordinate system."))

    parser.add_argument("--pose_path", type=Path, required=True, help="Path to the KITTI sequence pose file.")
    parser.add_argument("--calib_path", type=Path, required=True, help="Path to the KITTI sequence calibration file.")
    parser.add_argument("--velodyne_dir", type=Path, required=True, help="Directory containing KITTI Velodyne .bin files.")
    parser.add_argument("--sequence", type=str, default="00", help="KITTI sequence identifier.")
    parser.add_argument("--start_frame", type=int, default=0, help="First frame index to process.")
    parser.add_argument("--num_frames", type=int, default=10, help="Number of frames to process.")
    parser.add_argument( "--stride", type=int, default=1, help="Difference between consecutive frame indices.")
    parser.add_argument( "--voxel_size", type=float, default=0.10, help="Voxel size in meters.")
    parser.add_argument( "--output_dir", type=Path, default=PROJECT_ROOT / "results", help="Directory for generated outputs.")

    return parser.parse_args()

def validate_arguments(arguments):
    if arguments.start_frame < 0: 
        raise ValueError("start_frame cannot be negative.")

    if arguments.num_frames <= 0:
        raise ValueError("num_frames must be greater than zero.")

    if arguments.stride <= 0:
        raise ValueError("stride must be greater than zero.")

    if arguments.voxel_size <= 0:
        raise ValueError("voxel_size must be greater than zero.")
    
def select_frame_indices(*, start_frame, num_frames, stride, available_frame_count):
    requested_indices = [start_frame + offset * stride for offset in range(num_frames)]

    selected_indices = [index for index in requested_indices if index < available_frame_count]

    if not selected_indices: 
        raise ValueError("No requested frame indices exist in the sequence.")

    if len(selected_indices) < len(requested_indices):
        print("Warning: Some requested frames exceeded the available sequence length and were skipped.")

    return selected_indices

def filter_velodyne_roi(points):
    """
    Keep a practical driving-scene region in the local Velodyne frame.
    """
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"points must have shape (N, 4), but received {points.shape}." )

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    mask = (
        (x >= -10.0)
        & (x <= 80.0)
        & (y >= -40.0)
        & (y <= 40.0)
        & (z >= -3.0)
        & (z <= 5.0)
    )

    return points[mask]

def compute_round_trip_error(points_xyz, transform, maximum_test_points = 1_000):
    """
    Transform points forward and backward and return the maximum
    absolute reconstruction error.
    """
    if points_xyz.shape[0] == 0: return 0.0

    test_points = points_xyz[:maximum_test_points]
    transformed = transform_xyz(test_points, transform)
    recovered = transform_xyz(transformed, invert_transform(transform))

    return float(np.max(np.abs(test_points - recovered)))

def write_reconstruction_statistics(output_path, rows):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "frame_index",
        "raw_point_count",
        "roi_point_count",
        "world_point_count",
        "pose_x",
        "pose_y",
        "pose_z",
        "round_trip_error",
    ]

    with output_path.open("w", newline="", encoding="utf-8",) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def write_reconstruction_summary(output_path, *, sequence, frame_indices, raw_accumulated_points, downsampled_points, voxel_size, bounds, maximum_round_trip_error):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    reduction_percent = (100.0 * (raw_accumulated_points - downsampled_points) / raw_accumulated_points if raw_accumulated_points > 0 else 0.0)

    lines = [
        f"KITTI sequence: {sequence}",
        f"First frame: {frame_indices[0]:06d}",
        f"Last frame: {frame_indices[-1]:06d}",
        f"Processed frames: {len(frame_indices)}",
        f"Accumulated ROI points: {raw_accumulated_points}",
        f"Downsampled points: {downsampled_points}",
        f"Voxel size: {voxel_size:.3f} m",
        f"Point reduction: {reduction_percent:.2f}%",
        (
            "Maximum transform round-trip error: "
            f"{maximum_round_trip_error:.12e}"
        ),
        "",
        "World-coordinate bounds:",
        f"x: [{bounds['x_min']:.3f}, {bounds['x_max']:.3f}] m",
        f"y: [{bounds['y_min']:.3f}, {bounds['y_max']:.3f}] m",
        f"z: [{bounds['z_min']:.3f}, {bounds['z_max']:.3f}] m",
    ]

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def main():
    arguments = parse_arguments()
    validate_arguments(arguments)

    arguments.output_dir.mkdir(parents=True, exist_ok=True)

    poses = load_kitti_poses(arguments.pose_path)

    lidar_files = list_velodyne_files(arguments.velodyne_dir)

    print(f"Sequence: {arguments.sequence}")
    print(f"Total poses: {len(poses)}")
    print(f"Total LiDAR frames: {len(lidar_files)}")

    if len(poses) != len(lidar_files):
        raise ValueError(f"Pose count and LiDAR frame count do not match: {len(poses)} poses versus {len(lidar_files)} scans.")

    camera_from_velodyne = (load_velodyne_to_camera_transform(arguments.calib_path))

    frame_indices = select_frame_indices(start_frame=arguments.start_frame, num_frames=arguments.num_frames, stride=arguments.stride, available_frame_count=len(lidar_files))

    print(f"Selected frames: {frame_indices[0]:06d} to {frame_indices[-1]:06d}")

    lidar_file_by_index = {int(path.stem): path for path in lidar_files}

    accumulated_world_frames = []
    statistics_rows = []
    round_trip_errors = []

    total_accumulated_points = 0

    for processing_number, frame_index in enumerate(frame_indices, start=1):
        if frame_index not in lidar_file_by_index:
            raise FileNotFoundError(f"Missing Velodyne frame {frame_index:06d}.bin")

        scan_path = lidar_file_by_index[frame_index]
        pose = poses[frame_index]

        raw_points = load_velodyne_scan(scan_path)
        roi_points = filter_velodyne_roi(raw_points)

        if roi_points.shape[0] == 0:
            print(f"Warning: Frame {frame_index:06d} contains no points after ROI filtering.")
            continue

        world_points = transform_lidar_to_world(lidar_points=roi_points, world_from_camera=pose, camera_from_velodyne=camera_from_velodyne)

        world_from_velodyne = compose_transforms(pose, camera_from_velodyne)

        round_trip_error = compute_round_trip_error(roi_points[:, :3], world_from_velodyne)

        accumulated_world_frames.append(world_points)

        total_accumulated_points += (world_points.shape[0])

        round_trip_errors.append(round_trip_error)

        statistics_rows.append(
            {
                "frame_index": frame_index,
                "raw_point_count": raw_points.shape[0],
                "roi_point_count": roi_points.shape[0],
                "world_point_count": world_points.shape[0],
                "pose_x": float(pose[0, 3]),
                "pose_y": float(pose[1, 3]),
                "pose_z": float(pose[2, 3]),
                "round_trip_error": round_trip_error,
            }
        )

        print(
            f"[{processing_number}/{len(frame_indices)}] "
            f"Frame {frame_index:06d}: "
            f"raw={raw_points.shape[0]:,}, "
            f"ROI={roi_points.shape[0]:,}, "
            f"world={world_points.shape[0]:,}, "
            f"round-trip error={round_trip_error:.3e}"
        )

    if not accumulated_world_frames:
        raise RuntimeError("No point clouds were reconstructed.")

    accumulated_world_points = np.concatenate(accumulated_world_frames, axis=0)

    print(f"\nAccumulated points before downsampling: {accumulated_world_points.shape[0]:,}")

    downsampled_world_points = voxel_downsample(accumulated_world_points, voxel_size=arguments.voxel_size)

    print(f"Points after voxel downsampling: {downsampled_world_points.shape[0]:,}")

    
    bounds = compute_point_cloud_bounds(downsampled_world_points)

    first_frame = frame_indices[0]
    last_frame = frame_indices[-1]

    output_prefix = (f"reconstruction_{arguments.sequence}_frames_{first_frame:06d}_{last_frame:06d}")

    ply_path = (arguments.output_dir / f"{output_prefix}.ply")

    bev_path = (arguments.output_dir / f"{output_prefix}_bev.png")

    plot_3d_path = (arguments.output_dir / f"{output_prefix}_3d.png")

    statistics_path = (arguments.output_dir / f"reconstruction_statistics_{arguments.sequence}.csv")

    summary_path = (arguments.output_dir / f"reconstruction_summary_{arguments.sequence}.txt")

    save_point_cloud_ply(ply_path, downsampled_world_points)

    plot_world_bev(downsampled_world_points, bev_path, title=(f"KITTI Sequence {arguments.sequence}: Frames {first_frame:06d}-{last_frame:06d}"))

    plot_world_3d(downsampled_world_points, plot_3d_path, title=(f"KITTI Sequence {arguments.sequence}: 3D Reconstruction {first_frame:06d}-{last_frame:06d}"))

    write_reconstruction_statistics(statistics_path, statistics_rows)

    write_reconstruction_summary(summary_path, sequence=arguments.sequence, frame_indices=frame_indices, raw_accumulated_points=total_accumulated_points, downsampled_points=downsampled_world_points.shape[0], voxel_size=arguments.voxel_size, bounds=bounds, maximum_round_trip_error=max(round_trip_errors))

    print("\nGenerated outputs:")
    print(f"PLY map: {ply_path}")
    print(f"BEV image: {bev_path}")
    print(f"3D image: {plot_3d_path}")
    print(f"Statistics: {statistics_path}")
    print(f"Summary: {summary_path}")

if __name__ == "__main__":
    main()