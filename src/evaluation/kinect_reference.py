import json
import cv2
import numpy as np
import subprocess
import csv
from src.biomechanics.hip_torque import (
    calculate_torso_inclination,
    calculate_hip_torque,
)

from pathlib import Path


from types import SimpleNamespace
from src.vision.joint_angles import calculate_angle

# Rehabilitation dataset directory
DATASET_DIR = Path("datasets/rehabilitation/execheck/p0")

# Reference skeleton, calibration, and RGB recording
REFERENCE_PATH = DATASET_DIR / "forward_lunge_correct_sdk.json"
CALIBRATION_PATH = DATASET_DIR / "calibration.json"
VIDEO_PATH = DATASET_DIR / "forward_lunge_correct.mkv"


def load_reference():
    """Load Kinect skeletal joint measurements."""
    with open(REFERENCE_PATH, "r") as file:
        return json.load(file)


def load_calibration():
    """Load depth and RGB camera calibration parameters."""
    with open(CALIBRATION_PATH, "r") as file:
        data = json.load(file)

    cameras = data["CalibrationInformation"]["Cameras"]

    depth_camera = next(
        camera
        for camera in cameras
        if camera["Purpose"] == "CALIBRATION_CameraPurposeDepth"
    )

    color_camera = next(
        camera
        for camera in cameras
        if camera["Purpose"] == "CALIBRATION_CameraPurposePhotoVideo"
    )

    return depth_camera, color_camera


def depth_to_color(points, depth_camera, color_camera):
    """Transform depth-camera coordinates into RGB coordinates."""

    # Load camera rotation matrices
    depth_rotation = np.array(depth_camera["Rt"]["Rotation"]).reshape(3, 3)

    color_rotation = np.array(color_camera["Rt"]["Rotation"]).reshape(3, 3)

    # Convert calibration translations from meters to millimeters
    depth_translation = np.array(depth_camera["Rt"]["Translation"]) * 1000

    color_translation = np.array(color_camera["Rt"]["Translation"]) * 1000

    # Calculate relative camera transformation
    rotation = color_rotation @ depth_rotation.T

    translation = color_translation - rotation @ depth_translation

    # Transform 3D joint positions
    points = np.asarray(points, dtype=float)

    return points @ rotation.T + translation


def project_to_image(points, color_camera):
    """Project 3D RGB camera coordinates into 720p image pixels."""

    # Load Brown-Conrady calibration parameters
    params = color_camera["Intrinsics"]["ModelParameters"]

    cx, cy, fx, fy = params[:4]
    k1, k2, k3, k4, k5, k6 = params[4:10]
    codx, cody, p2, p1 = params[10:14]

    # Apply Azure Kinect 720p calibration conversion
    fx *= 1280
    fy *= 960
    cx = cx * 1280 - 0.5
    cy = cy * 960 - 120 - 0.5

    # Camera intrinsic matrix
    camera_matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)

    # OpenCV Brown-Conrady coefficient order
    distortion = np.array([k1, k2, p1, p2, k3, k4, k5, k6], dtype=float)

    points = np.asarray(points, dtype=float)

    # Exclude invalid points behind the camera
    valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
    projected = np.full((len(points), 2), np.nan)

    if valid.any():
        pixels, _ = cv2.projectPoints(
            points[valid], np.zeros(3), np.zeros(3), camera_matrix, distortion
        )

        projected[valid] = pixels.reshape(-1, 2)

    return projected


def synchronize_frames(reference, rgb_timestamps, offset_usec):
    """Match RGB frames to the nearest Kinect reference timestamps."""

    reference_times = np.array(
        [frame["timestamp_usec"] for frame in reference["frames"]]
    )

    rgb_times = (
        np.rint(np.asarray(rgb_timestamps) * 1_000_000).astype(np.int64) + offset_usec
    )

    matches = []

    for rgb_index, timestamp in enumerate(rgb_times):

        # Find the closest Kinect reference frame
        differences = np.abs(reference_times - timestamp)
        reference_index = int(np.argmin(differences))
        error_usec = int(differences[reference_index])

        # Accept matches within half a frame interval
        if error_usec <= 16667:
            matches.append((rgb_index, reference_index, error_usec))

    return matches


def calculate_reference_angles(projected, joint_names):
    """Calculate 2D joint angles from projected Kinect landmarks."""

    joints = dict(zip(joint_names, projected))

    definitions = {
        "left_elbow": ("SHOULDER_LEFT", "ELBOW_LEFT", "WRIST_LEFT"),
        "right_elbow": ("SHOULDER_RIGHT", "ELBOW_RIGHT", "WRIST_RIGHT"),
        "left_shoulder": ("HIP_LEFT", "SHOULDER_LEFT", "ELBOW_LEFT"),
        "right_shoulder": ("HIP_RIGHT", "SHOULDER_RIGHT", "ELBOW_RIGHT"),
        "left_hip": ("SHOULDER_LEFT", "HIP_LEFT", "KNEE_LEFT"),
        "right_hip": ("SHOULDER_RIGHT", "HIP_RIGHT", "KNEE_RIGHT"),
        "left_knee": ("HIP_LEFT", "KNEE_LEFT", "ANKLE_LEFT"),
        "right_knee": ("HIP_RIGHT", "KNEE_RIGHT", "ANKLE_RIGHT"),
    }

    angles = {}

    for name, joint_triplet in definitions.items():
        points = [joints[joint] for joint in joint_triplet]

        if not np.isfinite(points).all():
            angles[name] = None
            continue

        landmarks = [SimpleNamespace(x=p[0], y=p[1]) for p in points]

        angles[name] = calculate_angle(*landmarks)

    return angles


def export_reference_measurements(reference, depth_camera, color_camera, matches):
    """Export synchronized Kinect reference measurements."""

    output_path = Path("results/evaluation/rehabilitation_kinect.csv")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    joint_names = reference["joint_names"]

    fieldnames = [
        "frame_index",
        "reference_frame_index",
        "timestamp_error_usec",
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

    with open(output_path, "w", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for rgb_index, reference_index, error in matches:

            # Retrieve synchronized reference skeleton
            frame = reference["frames"][reference_index]

            row = {
                "frame_index": rgb_index,
                "reference_frame_index": reference_index,
                "timestamp_error_usec": error,
            }

            if len(frame["bodies"]) != 1:
                writer.writerow(row)
                continue

            points = frame["bodies"][0]["joint_positions"]

            # Transform and project Kinect landmarks
            transformed = depth_to_color(points, depth_camera, color_camera)

            projected = project_to_image(transformed, color_camera)

            # Calculate the eight reference joint angles
            angles = calculate_reference_angles(projected, joint_names)

            joints = dict(zip(joint_names, projected))

            # Calculate shoulder and hip midpoints
            shoulder_center = (joints["SHOULDER_LEFT"] + joints["SHOULDER_RIGHT"]) / 2

            hip_center = (joints["HIP_LEFT"] + joints["HIP_RIGHT"]) / 2

            torso_angle = None

            if np.isfinite([shoulder_center, hip_center]).all():

                torso_angle = calculate_torso_inclination(
                    shoulder_center, hip_center, 1, 1
                )

            # Apply the same biomechanical model
            hip_torque = calculate_hip_torque(torso_angle)

            # Save measurements
            row.update(angles)
            row["torso_angle_deg"] = torso_angle
            row["hip_torque_nm"] = hip_torque

            writer.writerow(row)

    print("\nReference measurements exported:", len(matches))
    print("Results saved to:", output_path)


if __name__ == "__main__":

    reference = load_reference()
    depth_camera, color_camera = load_calibration()

    # Extract RGB timestamps directly from the recording
    timestamp_output = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "csv=p=0",
            str(VIDEO_PATH),
        ],
        text=True,
    )

    rgb_timestamps = np.array(
        [float(line) for line in timestamp_output.splitlines() if line.strip()]
    )

    # Synchronize RGB and Kinect reference frames
    matches = synchronize_frames(reference, rgb_timestamps, 49422)

    if not matches:
        raise RuntimeError("No synchronized frames found.")

    print("Matched frames:", len(matches))
    print("Maximum timestamp error:", max(match[2] for match in matches), "us")

    # Select beginning, middle, and end frames
    selected = [matches[0], matches[len(matches) // 2], matches[-1]]

    capture = cv2.VideoCapture(str(VIDEO_PATH))

    try:
        current_index = -1

        for rgb_index, reference_index, error in selected:

            # Decode sequentially to preserve frame alignment
            while current_index < rgb_index:
                success, frame = capture.read()

                if not success:
                    raise RuntimeError("Could not read RGB frame.")

                current_index += 1

            # Load synchronized Kinect joints
            points = reference["frames"][reference_index]["bodies"][0][
                "joint_positions"
            ]

            transformed = depth_to_color(points, depth_camera, color_camera)

            projected = project_to_image(transformed, color_camera)

            # Draw projected reference landmarks
            for point in projected:
                if np.isfinite(point).all():
                    x, y = point.astype(int)
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

            cv2.putText(
                frame,
                f"RGB: {rgb_index} | Kinect: {reference_index}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            print(f"Checking RGB frame {rgb_index}")

            cv2.imshow("Kinect Reference Projection", frame)
            cv2.waitKey(0)

    finally:
        capture.release()
        cv2.destroyAllWindows()

    # Export synchronized reference measurements
    export_reference_measurements(reference, depth_camera, color_camera, matches)
