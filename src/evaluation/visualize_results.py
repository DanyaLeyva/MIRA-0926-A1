import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("results/evaluation")
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

DATASETS = ["rehabilitation", "sports"]
MODELS = ["mediapipe", "openpose"]


# Load experimental measurements
def load_data(dataset, model):
    path = RESULTS / f"{dataset}_{model}.csv"

    with open(path, newline="") as file:
        return list(csv.DictReader(file))


# Figure 1: Mean inference time
def plot_inference():

    x = np.arange(len(DATASETS))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    for i, model in enumerate(MODELS):

        averages = []

        for dataset in DATASETS:
            rows = load_data(dataset, model)

            averages.append(np.mean([float(row["inference_ms"]) for row in rows]))

        bars = ax.bar(x + (i - 0.5) * width, averages, width, label=model.capitalize())

        ax.bar_label(bars, fmt="%.2f")

    ax.set_xticks(x, ["Rehabilitation", "Sports"])
    ax.set_ylabel("Mean inference time (ms)")
    ax.set_title("Pose Estimation Inference Performance")
    ax.legend()
    fig.tight_layout()

    fig.savefig(FIGURES / "inference_performance.png", dpi=300)

    plt.close(fig)


# Figure 2: Joint measurement availability
def plot_availability():

    joints = [
        "left_elbow",
        "right_elbow",
        "left_shoulder",
        "right_shoulder",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
    ]

    for dataset in DATASETS:

        x = np.arange(len(joints))
        width = 0.35

        fig, ax = plt.subplots(figsize=(11, 6))

        for i, model in enumerate(MODELS):

            rows = load_data(dataset, model)

            values = [
                100 * sum(bool(row[joint].strip()) for row in rows) / len(rows)
                for joint in joints
            ]

            ax.bar(x + (i - 0.5) * width, values, width, label=model.capitalize())

        ax.set_xticks(
            x, [j.replace("_", " ").title() for j in joints], rotation=30, ha="right"
        )

        ax.set_ylim(0, 110)
        ax.set_ylabel("Measurement availability (%)")
        ax.set_title(f"Joint Measurement Availability: {dataset.title()}")
        ax.legend()
        fig.tight_layout()

        fig.savefig(FIGURES / f"{dataset}_availability.png", dpi=300)

        plt.close(fig)


# Figure 3: Estimated hip torque over time
def plot_torque():

    for dataset in DATASETS:

        fig, ax = plt.subplots(figsize=(10, 5))

        for model in MODELS:

            rows = load_data(dataset, model)

            timestamps = [float(row["timestamp_ms"]) / 1000 for row in rows]

            torque = [
                float(row["hip_torque_nm"]) if row["hip_torque_nm"].strip() else np.nan
                for row in rows
            ]

            ax.plot(timestamps, torque, label=model.capitalize())

        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Estimated hip torque (N·m)")
        ax.set_title(f"Estimated Hip Torque: {dataset.title()}")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()

        fig.savefig(FIGURES / f"{dataset}_hip_torque.png", dpi=300)

        plt.close(fig)

        # Figure 4: Joint angle errors against Kinect


def plot_reference_errors():

    with open(RESULTS / "reference_comparison.csv", newline="") as file:
        rows = list(csv.DictReader(file))

    joints = [
        "left_elbow",
        "right_elbow",
        "left_shoulder",
        "right_shoulder",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "torso_angle_deg",
    ]

    x = np.arange(len(joints))
    width = 0.35

    for metric in ["mae", "rmse"]:

        fig, ax = plt.subplots(figsize=(12, 6))

        for i, model in enumerate(MODELS):

            measurements = {
                row["measurement"]: row for row in rows if row["model"] == model
            }

            values = [
                (
                    float(measurements[joint][metric])
                    if measurements[joint][metric].strip()
                    else np.nan
                )
                for joint in joints
            ]

            bars = ax.bar(
                x + (i - 0.5) * width, values, width, label=model.capitalize()
            )

            ax.bar_label(
                bars,
                labels=[f"{v:.1f}" if np.isfinite(v) else "N/A" for v in values],
                padding=3,
            )

        ax.set_xticks(
            x, [j.replace("_", " ").title() for j in joints], rotation=30, ha="right"
        )

        ax.set_ylabel(f"{metric.upper()} (degrees)")
        ax.set_title(f"Joint Angle {metric.upper()} Against Kinect")
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
        ax.margins(y=0.15)

        fig.tight_layout()

        fig.savefig(FIGURES / f"kinect_reference_{metric}.png", dpi=300)

        plt.close(fig)


# Figure 5: Estimated hip torque against Kinect
def plot_reference_torque():

    fig, ax = plt.subplots(figsize=(12, 6))

    for model in ["mediapipe", "openpose", "kinect"]:

        rows = load_data("rehabilitation", model)

        frames = [int(row["frame_index"]) for row in rows]

        torque = [
            float(row["hip_torque_nm"]) if row["hip_torque_nm"].strip() else np.nan
            for row in rows
        ]

        ax.plot(frames, torque, label=model.capitalize(), linewidth=1.5)

    ax.set_xlabel("Synchronized RGB frame")
    ax.set_ylabel("Estimated hip torque (N·m)")
    ax.set_title("Estimated Hip Torque Comparison Against Kinect")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(FIGURES / "kinect_reference_torque.png", dpi=300)

    plt.close(fig)


# Generate all experimental figures
if __name__ == "__main__":

    plot_inference()
    plot_availability()
    plot_torque()
    plot_reference_errors()
    plot_reference_torque()

    print(f"Figures saved to: {FIGURES}")
