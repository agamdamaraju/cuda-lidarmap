from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def plot_top_down_trajectory(trajectory, output_path, title):
    """Plot a top-down KITTI trajectory using camera x and z coordinates"""
    if trajectory.ndim != 2 or trajectory.shape[1] != 3:
        raise ValueError("Trajectory must have shape (N, 3)")
    
    if len(trajectory) == 0:
        raise ValueError("Cannot plot an empty trajectory.")
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    x = trajectory[:, 0]
    z = trajectory[:, 2]

    figure, axis = plt.subplots(figsize=(10, 8))

    axis.plot(x, z, linewidth=1.5, label="Ground-truth trajectory")
    
    axis.scatter(x[0], z[0], marker="o", s=70, label="Start")
    axis.scatter(x[-1], z[-1], marker="x", s=70, label="End")

    axis.set_xlabel("Camera x position (m)")
    axis.set_ylabel("Camera z position (m)")
    axis.set_title(title)
    axis.axis("equal")
    axis.grid(True)
    axis.legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    print(f"Saved trajectory plot: {output_path}")