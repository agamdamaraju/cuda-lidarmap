import argparse
from pathlib import Path
import numpy as np

from src.poses import (compute_relative_transform, compute_step_distances, compute_total_distance, extract_trajectory, load_kitti_poses)
from src.trajectory import plot_top_down_trajectory
from src.validation import validate_pose_sequence

def count_velodyne_frames(velodyne_dir):
    if not velodyne_dir.is_dir(): 
        raise FileNotFoundError(f"Velodyne directory not found: {velodyne_dir}")
    
    return len(list(velodyne_dir.glob("*.bin")))

def write_pose_summary(output_path, poses, trajectory):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    step_distances = compute_step_distances(trajectory)
    total_distance = compute_total_distance(trajectory)
    relative_0_to_1 = (compute_relative_transform(poses[0], poses[1]) if len(poses) >= 2 else None)

    with output_path.open("w", encoding="utf-8") as file:
        file.write(f"Number of poses: {len(poses)}\n")
        file.write(f"Start position: {trajectory[0].tolist()}\n")
        file.write(f"End position: {trajectory[-1].tolist()}\n")
        file.write(f"Total path distance: {total_distance:.3f} m\n")

        if len(step_distances) > 0:
            file.write(f"Mean frame displacement: {step_distances.mean():.6f} m\n")
            file.write(f"Maximum frame displacement: {step_distances.max():.6f} m\n")

        file.write("\nFirst pose:\n")
        file.write(np.array2string(poses[0], precision=6))
        file.write("\n")
        file.write("\nLast pose:\n")
        file.write(np.array2string(poses[-1], precision=6))
        file.write("\n")

        if relative_0_to_1 is not None:
            file.write("\nRelative transform from frame 0 to frame 1:\n")
            file.write(np.array2string(relative_0_to_1, precision=6))
            file.write("\n")

def main() -> None:
    parser = argparse.ArgumentParser(description="KITTI odometry pose analysis and trajectory visualization.")
    parser.add_argument("--pose_path", type=Path, required=True, help="Path to the KITTI pose file.")
    parser.add_argument("--velodyne_dir", type=Path, required=True, help="Path to the sequence Velodyne directory.")
    parser.add_argument("--sequence", type=str, default="00", help="KITTI odometry sequence identifier.")

    args = parser.parse_args()
    poses = load_kitti_poses(args.pose_path)
    validate_pose_sequence(poses)
    trajectory = extract_trajectory(poses)
    velodyne_count = count_velodyne_frames(args.velodyne_dir)

    print(f"Sequence: {args.sequence}")
    print(f"Loaded poses: {len(poses)}")
    print(f"Velodyne frames: {velodyne_count}")
    print(f"First position: {trajectory[0]}")
    print(f"Last position: {trajectory[-1]}")
    print(f"Total traveled distance: {compute_total_distance(trajectory):.3f} m")

    if len(poses) != velodyne_count:
        print("Warning: pose and Velodyne counts do not match. Check that both belong to the same sequence.")

    else:
        print("Pose and Velodyne-frame counts match.")

    first_100_trajectory = trajectory[:100]
    
    plot_top_down_trajectory(trajectory=first_100_trajectory, output_path=Path(f"results/trajectory_{args.sequence}_first_100.png"), title=(f"KITTI Sequence {args.sequence}: First 100 Ground-Truth Poses"))
    plot_top_down_trajectory(trajectory=trajectory, output_path=Path(f"results/trajectory_{args.sequence}_full.png"), title=(f"KITTI Sequence {args.sequence}: Full Ground-Truth Trajectory"))
    write_pose_summary(output_path=Path(f"results/pose_summary_{args.sequence}.txt"), poses=poses, trajectory=trajectory)

if __name__ == "__main__":
    main()