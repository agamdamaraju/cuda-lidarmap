import argparse, csv
from pathlib import Path
import sys, numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.frame import LidarFrame
from src.lidar import (compute_lidar_statistics, filter_roi, list_velodyne_files, load_velodyne_scan, select_frame_indices)
from src.poses import load_kitti_poses
from src.validation import validate_pose_sequence
from src.visualization import plot_lidar_bev

def parse_arguments():
    parser = argparse.ArgumentParser(description=("Load, inspect, filter, and visualize KITTI Velodyne frames."))

    parser.add_argument("--pose_path", type=Path, required=True, help="Path to the KITTI pose file.")
    parser.add_argument("--velodyne_dir", type=Path, required=True, help="Path to the KITTI Velodyne directory.")
    parser.add_argument("--sequence", type=str, default="00", help="KITTI sequence identifier.")
    parser.add_argument("--start_frame", type=int, default=0, help="First frame index to process.")
    parser.add_argument("--num_frames", type=int, default=100, help="Number of frames to process.")
    parser.add_argument("--stride", type=int, default=1, help="Difference between consecutive selected frame indices.")
    parser.add_argument("--x_min", type=float, default=0.0)
    parser.add_argument("--x_max", type=float, default=50.0)
    parser.add_argument("--y_min", type=float, default=-25.0)
    parser.add_argument("--y_max", type=float, default=25.0)
    parser.add_argument("--z_min", type=float, default=-3.0)
    parser.add_argument("--z_max", type=float, default=3.0)
    parser.add_argument("--output_dir", type=Path, default=Path("results"), help="Directory for generated outputs.")

    return parser.parse_args()

def build_lidar_frame(frame_index, lidar_files, poses):
    """
    Load one LiDAR scan and attach its corresponding pose.
    """
    scan_path = lidar_files[frame_index]
    points = load_velodyne_scan(scan_path)
    pose = poses[frame_index]
    expected_index = int(scan_path.stem)

    if expected_index != frame_index:
        raise ValueError(f"Frame-index mismatch: requested {frame_index}, but filename represents {expected_index}.")

    return LidarFrame(index=frame_index, path=scan_path, points=points, pose=pose)

def write_statistics_csv(output_path, rows):
    """
    Save per-frame LiDAR statistics to CSV.
    """
    if not rows: raise ValueError("Cannot write an empty statistics table.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved statistics CSV: {output_path}")

def write_sequence_summary(output_path, sequence, total_lidar_frames, total_poses, selected_indices, statistics_rows, roi_limits):
    """
    Save a readable summary of the Part 2 run.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_counts = np.array([row["raw_point_count"] for row in statistics_rows], dtype=np.float64)
    filtered_counts = np.array([row["filtered_point_count"] for row in statistics_rows], dtype=np.float64)
    retention_percentages = (filtered_counts / raw_counts * 100.0)

    with output_path.open("w", encoding="utf-8") as file:
        file.write(f"KITTI sequence: {sequence}\n")
        file.write(f"Total LiDAR frames: {total_lidar_frames}\n")
        file.write(f"Total poses: {total_poses}\n")
        file.write(f"Selected frames: {len(selected_indices)}\n")
        file.write(f"First selected frame: {selected_indices[0]}\n")
        file.write(f"Last selected frame: {selected_indices[-1]}\n")
        
        file.write("\nRegion of interest:\n")

        for name, value in roi_limits.items():
            file.write(f"{name}: {value}\n")

        file.write("\nPoint statistics:\n")
        file.write(f"Mean raw points per frame: {raw_counts.mean():.2f}\n")
        file.write(f"Mean filtered points per frame: {filtered_counts.mean():.2f}\n")
        file.write(f"Mean ROI retention: {retention_percentages.mean():.2f}%\n")
        file.write(f"Minimum ROI retention: {retention_percentages.min():.2f}%\n")
        file.write(f"Maximum ROI retention: {retention_percentages.max():.2f}%\n")

    print(f"Saved sequence summary: {output_path}")

def choose_visualization_indices(selected_indices):
    """
    Select the first, middle, and last processed frames.
    """
    if not selected_indices: raise ValueError("No selected indices are available.")

    middle_position = len(selected_indices) // 2

    return {selected_indices[0], selected_indices[middle_position], selected_indices[-1]}

def main():
    args = parse_arguments()
    poses = load_kitti_poses(args.pose_path)
    validate_pose_sequence(poses)
    lidar_files = list_velodyne_files(args.velodyne_dir)

    print(f"Sequence: {args.sequence}")
    print(f"Total poses: {len(poses)}")
    print(f"Total LiDAR frames: {len(lidar_files)}")

    if len(poses) != len(lidar_files):
        raise ValueError("Pose and LiDAR-frame counts do not match. Ensure they belong to the same KITTI sequence.")

    selected_indices = select_frame_indices(total_frames=len(lidar_files), start_frame=args.start_frame, num_frames=args.num_frames, stride=args.stride)

    visualization_indices = choose_visualization_indices(selected_indices)

    roi_limits = {
        "x_min": args.x_min,
        "x_max": args.x_max,
        "y_min": args.y_min,
        "y_max": args.y_max,
        "z_min": args.z_min,
        "z_max": args.z_max,
    }

    statistics_rows = []

    for frame_index in selected_indices:
        lidar_frame = build_lidar_frame(frame_index=frame_index, lidar_files=lidar_files, poses=poses)
        filtered_points = filter_roi(lidar_frame.points, x_min=args.x_min, x_max=args.x_max, y_min=args.y_min, y_max=args.y_max, z_min=args.z_min, z_max=args.z_max)
        raw_statistics = compute_lidar_statistics(lidar_frame.points)

        if len(filtered_points) == 0:
            raise ValueError(f"ROI filtering removed every point from frame {frame_index}.")

        filtered_statistics = compute_lidar_statistics(filtered_points)

        row = {
            "frame_index": frame_index,
            "raw_point_count": raw_statistics["point_count"],
            "filtered_point_count": filtered_statistics["point_count"],
            "retained_percent": (filtered_statistics["point_count"] / raw_statistics["point_count"] * 100.0),
            "raw_x_min": raw_statistics["x_min"],
            "raw_x_max": raw_statistics["x_max"],
            "raw_y_min": raw_statistics["y_min"],
            "raw_y_max": raw_statistics["y_max"],
            "raw_z_min": raw_statistics["z_min"],
            "raw_z_max": raw_statistics["z_max"],
            "filtered_mean_range": filtered_statistics["mean_range"],
            "filtered_max_range": filtered_statistics["max_range"],
            "reflectance_mean": filtered_statistics["reflectance_mean"],
            "reflectance_std": filtered_statistics["reflectance_std"],
        }

        statistics_rows.append(row)

        print(
            f"Frame {frame_index:06d}: "
            f"raw={raw_statistics['point_count']}, "
            f"filtered={filtered_statistics['point_count']}, "
            f"retained={row['retained_percent']:.2f}%"
        )

        if frame_index in visualization_indices:
            plot_lidar_bev(points=filtered_points,output_path=(args.output_dir / (f"lidar_frame_{frame_index:06d}_bev.png")),
                title=(f"KITTI Sequence {args.sequence} LiDAR Frame {frame_index:06d}"))

    write_statistics_csv(output_path=(args.output_dir / (f"lidar_frame_statistics_{args.sequence}.csv")), rows=statistics_rows)
    write_sequence_summary(output_path=(args.output_dir / (f"lidar_sequence_summary_{args.sequence}.txt")),sequence=args.sequence, total_lidar_frames=len(lidar_files), total_poses=len(poses), selected_indices=selected_indices, statistics_rows=statistics_rows, roi_limits=roi_limits)

    print("Part 2 completed successfully.")

if __name__ == "__main__":
    main()