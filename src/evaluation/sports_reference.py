import ezc3d
from pathlib import Path

# Sports motion-capture reference file
C3D_PATH = Path("datasets/sports/pipelines/p10/P10_CMJ_03.c3d")

# Load motion-capture data
reference = ezc3d.c3d(str(C3D_PATH))

# Extract marker measurements and metadata
points = reference["data"]["points"]
parameters = reference["parameters"]["POINT"]

print("Sampling rate:", parameters["RATE"]["value"])
print("Data shape:", points.shape)
print("Total frames:", points.shape[2])
print("Units:", parameters["UNITS"]["value"])

# Display available marker labels
print("\nAvailable markers and measurements:")

for index, label in enumerate(parameters["LABELS"]["value"]):
    print(index, label)

# Inspect modeled anatomical joint centers
labels = parameters["LABELS"]["value"]

print("\nJoint center measurements:")

for index, label in enumerate(labels):
    if label.endswith("JC"):
        print(index, label)

# Inspect recording frame boundaries
print("\nPoint header:")
print(reference["header"]["points"])

# Inspect available measurement metadata
print("\nPoint parameter keys:")
print(list(parameters.keys()))

print("\nEvent metadata:")
print(reference["parameters"].get("EVENT", {}))

# Combine all C3D channel labels
all_labels = []

for key in ["LABELS", "LABELS2", "LABELS3"]:
    if key in parameters:
        all_labels.extend(parameters[key]["value"])

print("\nTotal channel labels:", len(all_labels))

# Locate anatomical joint centers
print("\nJoint centers:")

for index, label in enumerate(all_labels):
    if label.endswith("JC"):
        print(index, label)

# Inspect video synchronization metadata
print("\nSynchronization metadata:")

for key in ["MOVIE_DELAY", "MOVIE_ID", "X_SCREEN", "Y_SCREEN"]:
    print(key, parameters[key]["value"])

# Anatomical joint centers used by MIRA
joint_centers = [
    "LSJC",
    "RSJC",
    "LEJC",
    "REJC",
    "LWJC",
    "RWJC",
    "LHJC",
    "RHJC",
    "LKJC",
    "RKJC",
    "LAJC",
    "RAJC",
]

print("\nAnatomical joint coordinates:")

for name in joint_centers:

    index = all_labels.index(name)

    coordinates = points[:3, index, 0]

    print(name, coordinates)

print("\nMovie delay metadata:")
print(parameters["MOVIE_DELAY"])

# Inspect vertical ankle movement throughout the trial
import numpy as np
import matplotlib.pyplot as plt

rate = float(parameters["RATE"]["value"][0])

timestamps = np.arange(points.shape[2]) / rate

for name in ["LAJC", "RAJC"]:
    index = all_labels.index(name)

    plt.plot(timestamps, points[2, index, :], label=name)

plt.axvline(1.595, linestyle="--", label="C3D Takeoff")
plt.axvline(2.865, linestyle=":", label="C3D Landing")

plt.xlabel("Time (seconds)")
plt.ylabel("Vertical ankle position (mm)")
plt.title("Motion-Capture Jump Verification")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# Save motion-capture verification figure
output = Path("results/evaluation/figures")
output.mkdir(parents=True, exist_ok=True)

plt.savefig(output / "sports_reference_verification.png", dpi=300)

plt.close()

print("Sports reference verification figure saved.")
