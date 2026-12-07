import csv
import math
from pathlib import Path
from statistics import mean
from src.evaluation.compare_models import MEASUREMENTS

RESULTS = Path("results/evaluation")


def load_data(model):
    path = RESULTS / f"rehabilitation_{model}.csv"

    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))

    data = {int(row["frame_index"]): row for row in rows}

    if len(data) != len(rows):
        raise ValueError("Duplicate frame indices")

    return data


def compare_reference(model):
    reference = load_data("kinect")
    predictions = load_data(model)

    if reference.keys() != predictions.keys():
        raise ValueError("Frame indices do not match")

    summary = []

    print(f"\n{model.upper()} VS KINECT")

    for measurement in MEASUREMENTS:
        errors = []

        # Compare synchronized measurements
        for frame in sorted(reference):
            actual = reference[frame][measurement]
            predicted = predictions[frame][measurement]

            if actual.strip() and predicted.strip():
                error = float(predicted) - float(actual)

                if math.isfinite(error):
                    errors.append(error)

        # Calculate reference agreement metrics
        mae = mean(abs(e) for e in errors) if errors else None

        rmse = math.sqrt(mean(e**2 for e in errors)) if errors else None

        row = {
            "model": model,
            "measurement": measurement,
            "paired_frames": len(errors),
            "mae": round(mae, 3) if mae is not None else None,
            "rmse": round(rmse, 3) if rmse is not None else None,
        }

        summary.append(row)
        print(row)

    return summary


if __name__ == "__main__":
    results = []

    for model in ["mediapipe", "openpose"]:
        results.extend(compare_reference(model))

    output = RESULTS / "reference_comparison.csv"

    with open(output, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))

        writer.writeheader()
        writer.writerows(results)

    print("\nResults saved to:", output)
