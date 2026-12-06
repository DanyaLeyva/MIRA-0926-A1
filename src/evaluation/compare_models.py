import csv
import math
from pathlib import Path
from statistics import mean, median

RESULTS = Path("results/evaluation")

MEASUREMENTS = [
    "left_elbow",
    "right_elbow",
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "torso_angle_deg",
    "hip_torque_nm",
]


# Load CSV measurements indexed by video frame
def load_results(dataset, model):
    path = RESULTS / f"{dataset}_{model}.csv"

    with open(path, newline="") as file:
        return {int(row["frame_index"]): row for row in csv.DictReader(file)}


# Calculate measurement availability
def availability(rows, column):
    valid = sum(bool(row[column].strip()) for row in rows.values())

    return 100 * valid / len(rows)


# Compare both models using matching video frames
def compare_models(dataset):

    mp = load_results(dataset, "mediapipe")
    op = load_results(dataset, "openpose")

    common_frames = sorted(mp.keys() & op.keys())

    # Verify timestamp alignment
    for frame in common_frames:
        if mp[frame]["timestamp_ms"] != op[frame]["timestamp_ms"]:
            raise ValueError(f"Timestamp mismatch at frame {frame}")

    print(f"\n{'=' * 60}")
    print(f"DATASET: {dataset.upper()}")
    print(f"{'=' * 60}")
    print(f"MediaPipe frames: {len(mp)}")
    print(f"OpenPose frames: {len(op)}")
    print(f"Matching frames: {len(common_frames)}")

    # Compare inference performance
    for name, rows in [
        ("MediaPipe", mp),
        ("OpenPose", op),
    ]:
        times = [float(row["inference_ms"]) for row in rows.values()]

        print(f"\n{name}")
        print(f"Mean inference: {mean(times):.2f} ms")
        print(f"Median inference: {median(times):.2f} ms")
        print(f"Estimated inference FPS: {1000 / mean(times):.2f}")

    summary = []

    # Compare availability and numerical agreement
    for column in MEASUREMENTS:

        differences = []

        for frame in common_frames:

            a = mp[frame][column]
            b = op[frame][column]

            # Compare only when both measurements exist
            if a.strip() and b.strip():
                differences.append(float(a) - float(b))

        mae = mean(abs(d) for d in differences) if differences else None

        rmse = math.sqrt(mean(d**2 for d in differences)) if differences else None

        row = {
            "dataset": dataset,
            "measurement": column,
            "mediapipe_availability_pct": round(availability(mp, column), 2),
            "openpose_availability_pct": round(availability(op, column), 2),
            "paired_frames": len(differences),
            "mae": round(mae, 3) if mae is not None else None,
            "rmse": round(rmse, 3) if rmse is not None else None,
        }

        summary.append(row)

        print(f"\n{column}")
        print(f"  MediaPipe availability: {availability(mp, column):.2f}%")
        print(f"  OpenPose availability: {availability(op, column):.2f}%")
        print(f"  Paired measurements: {len(differences)}")
        print(f"  MAE: {row['mae']}")
        print(f"  RMSE: {row['rmse']}")

    return summary


# Evaluate both datasets and export the comparison
if __name__ == "__main__":

    results = []

    for dataset in ["rehabilitation", "sports"]:
        results.extend(compare_models(dataset))

    output = RESULTS / "comparison_summary.csv"

    with open(output, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nComparison saved to: {output}")
