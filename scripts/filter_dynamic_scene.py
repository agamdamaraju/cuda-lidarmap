import argparse, csv, sys
from pathlib import Path
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.calibration import (load_velodyne_to_camera_transform)
from src.dynamic_filter import (classify_world_points, combine_classified_clouds)
from src.lidar import (list_velodyne_files, load_velodyne_scan)
from src.poses import load_kitti_poses
from src.reconstruction import (compute_point_cloud_bounds, save_point_cloud_ply, voxel_downsample)
from src.temporal_occupancy import (TemporalOccupancyConfig, TemporalVoxelMap)
from src.transforms import transform_lidar_to_world
from src.visualization import (plot_static_dynamic_bev, plot_world_bev)

def parse_arguments():
    parser = argparse.ArgumentParser(description=("Separate persistent static structure from dynamic or transient LiDAR observations."))

    parser.add_argument("--pose_path", type=Path, required=True)
    parser.add_argument("--calib_path", type=Path, required=True)
    parser.add_argument("--velodyne_dir", type=Path, required=True)
    parser.add_argument("--sequence", type=str, default="00")
    parser.add_argument("--start_frame", type=int, default=0)
    parser.add_argument("--num_frames", type=int, default=100)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--temporal_voxel_size", type=float, default=0.20, help=("Voxel size used for temporal consistency analysis."))
    parser.add_argument("--minimum_static_observations", type=int, default=4, help=("Minimum distinct-frame observations required for a voxel to be static."))
    parser.add_argument("--minimum_static_frame_span", type=int, default=3, help=("Minimum last-frame minus first-frame difference required for a static voxel."))
    parser.add_argument("--neighborhood_radius", type=int, default=1)
    parser.add_argument("--output_voxel_size", type=float, default=0.10, help=("Final downsampling voxel size for exported maps."))
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "results")
    
    return parser.parse_args()
    
def validate_arguments(arguments):
    if arguments.start_frame < 0:
        raise ValueError("start_frame cannot be negative.")

    if arguments.num_frames <= 0:
        raise ValueError("num_frames must be greater than zero.")

    if arguments.stride <= 0:
        raise ValueError("stride must be greater than zero.")

    if arguments.temporal_voxel_size <= 0:
        raise ValueError("temporal_voxel_size must be greater than zero.")

    if arguments.output_voxel_size <= 0:
        raise ValueError("output_voxel_size must be greater than zero.")

    if arguments.minimum_static_observations <= 0:
        raise ValueError("minimum_static_observations must be positive.")
    
def select_frame_indices(*, start_frame, num_frames, stride, available_frame_count):
    requested_indices = [start_frame + offset * stride for offset in range(num_frames)]
    selected_indices = [index for index in requested_indices if index < available_frame_count]

    if not selected_indices:
        raise ValueError("No requested frame indices are available.")

    return selected_indices

def filter_velodyne_roi(points):
    if (points.ndim != 2 or points.shape[1] != 4):
        raise ValueError("points must have shape (N, 4).")

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    mask = ((x >= -10.0) & (x <= 80.0) & (y >= -40.0) & (y <= 40.0) & (z >= -3.0) & (z <= 5.0))
    return points[mask]

def write_temporal_statistics(output_path, temporal_map):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        fieldnames = ["voxel_x", "voxel_y", "voxel_z", "observation_count", "first_frame", "last_frame", "frame_span", "directly_static"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for voxel_key, record in (temporal_map.records.items()):
            frame_span = (record.last_frame - record.first_frame)

            writer.writerow(
                {
                    "voxel_x": voxel_key[0],
                    "voxel_y": voxel_key[1],
                    "voxel_z": voxel_key[2],
                    "observation_count": (
                        record.observation_count
                    ),
                    "first_frame": record.first_frame,
                    "last_frame": record.last_frame,
                    "frame_span": frame_span,
                    "directly_static": (
                        temporal_map.is_directly_static(
                            voxel_key
                        )
                    ),
                }
            )

def write_summary(output_path, *, sequence, frame_indices, temporal_map, raw_static_count, raw_dynamic_count, final_static_count, final_dynamic_count, static_bounds):
    total_classified = (raw_static_count + raw_dynamic_count)
    static_percentage = (100.0 * raw_static_count / total_classified if total_classified > 0 else 0.0)
    dynamic_percentage = (100.0 * raw_dynamic_count / total_classified if total_classified > 0 else 0.0)

    static_voxel_count = len(temporal_map.static_voxel_keys())

    lines = [
        f"KITTI sequence: {sequence}",
        f"First frame: {frame_indices[0]:06d}",
        f"Last frame: {frame_indices[-1]:06d}",
        f"Processed frames: {len(frame_indices)}",
        (
            "Temporal voxel size: "
            f"{temporal_map.config.voxel_size:.3f} m"
        ),
        (
            "Minimum static observations: "
            f"{temporal_map.config.minimum_static_observations}"
        ),
        (
            "Minimum static frame span: "
            f"{temporal_map.config.minimum_static_frame_span}"
        ),
        (
            "Neighborhood radius: "
            f"{temporal_map.config.neighborhood_radius}"
        ),
        f"Total temporal voxels: {len(temporal_map.records)}",
        f"Directly static voxels: {static_voxel_count}",
        "",
        f"Raw static points: {raw_static_count}",
        f"Raw dynamic/transient points: {raw_dynamic_count}",
        f"Static percentage: {static_percentage:.2f}%",
        (
            "Dynamic/transient percentage: "
            f"{dynamic_percentage:.2f}%"
        ),
        f"Final static points: {final_static_count}",
        f"Final dynamic points: {final_dynamic_count}",
    ]

    if static_bounds is not None:
        lines.extend(
            [
                "",
                "Static-map world bounds:",
                (
                    f"x: [{static_bounds['x_min']:.3f}, "
                    f"{static_bounds['x_max']:.3f}] m"
                ),
                (
                    f"y: [{static_bounds['y_min']:.3f}, "
                    f"{static_bounds['y_max']:.3f}] m"
                ),
                (
                    f"z: [{static_bounds['z_min']:.3f}, "
                    f"{static_bounds['z_max']:.3f}] m"
                ),
            ]
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def main():
    arguments = parse_arguments()
    validate_arguments(arguments)

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    poses = load_kitti_poses(arguments.pose_path)

    lidar_files = list_velodyne_files(arguments.velodyne_dir)

    if len(poses) != len(lidar_files):
        raise ValueError(f"Pose and LiDAR counts do not match: {len(poses)} poses versus {len(lidar_files)} scans.")

    frame_indices = select_frame_indices(start_frame=arguments.start_frame, num_frames=arguments.num_frames, stride=arguments.stride, available_frame_count=len(lidar_files))
    lidar_file_by_index = {int(path.stem): path for path in lidar_files}
    camera_from_velodyne = (load_velodyne_to_camera_transform(arguments.calib_path))

    temporal_config = TemporalOccupancyConfig(voxel_size=arguments.temporal_voxel_size, minimum_static_observations=(arguments.minimum_static_observations), minimum_static_frame_span=(arguments.minimum_static_frame_span), neighborhood_radius=(arguments.neighborhood_radius))
    temporal_map = TemporalVoxelMap(temporal_config)
    world_frames = {}
    print("Pass 1: Building temporal voxel map")

    for processing_number, frame_index in enumerate(frame_indices, start=1):
        scan_path = lidar_file_by_index.get(frame_index)

        if scan_path is None:
            raise FileNotFoundError(f"Missing frame {frame_index:06d}.bin")

        raw_points = load_velodyne_scan( scan_path )
        roi_points = filter_velodyne_roi( raw_points )

        if roi_points.shape[0] == 0:
            print(f"Warning: Frame {frame_index:06d} has no ROI points.")
            continue

        world_points = transform_lidar_to_world(lidar_points=roi_points, world_from_camera=poses[frame_index], camera_from_velodyne=(camera_from_velodyne))
        world_frames[frame_index] = (world_points)
        temporal_map.update(frame_index, world_points[:, :3])

        print(
            f"[{processing_number}/{len(frame_indices)}] "
            f"Frame {frame_index:06d}: "
            f"world points={world_points.shape[0]:,}, "
            f"total temporal voxels="
            f"{len(temporal_map.records):,}"
        )

    if not world_frames:
        raise RuntimeError("No world-frame point clouds were generated.")

    print("\nPass 2: Classifying points using temporal persistence")

    classified_clouds = []

    for processing_number, frame_index in enumerate(sorted(world_frames), start=1):
        classified = classify_world_points(world_frames[frame_index], temporal_map)
        classified_clouds.append(classified)

        print(
            f"[{processing_number}/{len(world_frames)}] "
            f"Frame {frame_index:06d}: "
            f"static={classified.static_points.shape[0]:,}, "
            f"dynamic/transient="
            f"{classified.dynamic_points.shape[0]:,}"
        )

    raw_static_points, raw_dynamic_points = (combine_classified_clouds(classified_clouds))

    print("\nCombined classification:")
    print(f"Static points: {raw_static_points.shape[0]:,}")
    print(f"Dynamic/transient points: {raw_dynamic_points.shape[0]:,}")

    static_points = (voxel_downsample(raw_static_points, arguments.output_voxel_size) if raw_static_points.shape[0] > 0 else raw_static_points)

    dynamic_points = (voxel_downsample(raw_dynamic_points, arguments.output_voxel_size) if raw_dynamic_points.shape[0] > 0 else raw_dynamic_points)

    print("\nAfter output downsampling:")
    print(f"Static points: {static_points.shape[0]:}")
    print(f"Dynamic/transient points: {dynamic_points.shape[0]:}")

    first_frame = frame_indices[0]
    last_frame = frame_indices[-1]

    range_suffix = (f"{arguments.sequence}_frames_{first_frame:06d}_{last_frame:06d}")
    static_ply_path = (arguments.output_dir / f"static_map_{range_suffix}.ply")
    dynamic_ply_path = (arguments.output_dir / f"dynamic_points_{range_suffix}.ply")
    static_bev_path = (arguments.output_dir / f"static_map_{range_suffix}_bev.png")
    dynamic_bev_path = (arguments.output_dir / f"dynamic_points_{range_suffix}_bev.png")
    combined_bev_path = (arguments.output_dir / f"static_dynamic_{range_suffix}_bev.png")
    statistics_path = (arguments.output_dir / f"temporal_voxel_statistics_{arguments.sequence}.csv")
    summary_path = (arguments.output_dir / f"static_dynamic_summary_{arguments.sequence}.txt")

    if static_points.shape[0] > 0:
        save_point_cloud_ply(static_ply_path, static_points)
        plot_world_bev(static_points, static_bev_path, title=(f"KITTI Sequence {arguments.sequence}: Persistent Static Map"))

    if dynamic_points.shape[0] > 0:
        save_point_cloud_ply(dynamic_ply_path, dynamic_points)
        plot_world_bev(dynamic_points, dynamic_bev_path, title=(f"KITTI Sequence {arguments.sequence}: Dynamic and Transient Observations"))

    plot_static_dynamic_bev(static_points, dynamic_points, combined_bev_path, title=(f"KITTI Sequence {arguments.sequence}: Temporal Static–Dynamic Classification"))
    
    write_temporal_statistics(statistics_path, temporal_map)
    static_bounds = (compute_point_cloud_bounds(static_points) if static_points.shape[0] > 0 else None)
    write_summary(summary_path, sequence=arguments.sequence, frame_indices=frame_indices, temporal_map=temporal_map, raw_static_count=(raw_static_points.shape[0]), raw_dynamic_count=(raw_dynamic_points.shape[0]), final_static_count=(static_points.shape[0]), final_dynamic_count=(dynamic_points.shape[0]), static_bounds=static_bounds)

    print("\nGenerated outputs:")
    if static_points.shape[0] > 0:
        print(f"Static PLY: {static_ply_path}")
        print(f"Static BEV: {static_bev_path}")

    if dynamic_points.shape[0] > 0:
        print(f"Dynamic PLY: {dynamic_ply_path}")
        print(f"Dynamic BEV: {dynamic_bev_path}")

    print(f"Combined BEV: {combined_bev_path}")
    print(f"Voxel statistics: {statistics_path}")
    print(f"Summary: {summary_path}")

if __name__ == "__main__":
    main()