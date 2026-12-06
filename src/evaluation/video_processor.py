import argparse
import csv
import time
import cv2
from pathlib import Path

from src.biomechanics.hip_torque import (
    calculate_torso_inclination,
    calculate_hip_torque,
)

# External research datasets
DATASETS = {
    "rehabilitation": Path(
        "datasets/rehabilitation/execheck/p0/forward_lunge_correct.mkv"
    ),
    "sports": Path("datasets/sports/pipelines/p10/subject_10_jump_3_origin.mp4"),
}


# Measurements recorded for every video frame
JOINTS = [
    "left_elbow",
    "right_elbow",
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
]


# Calculate the midpoint between two landmarks
def midpoint(a, b):
    return (
        (a[0] + b[0]) / 2,
        (a[1] + b[1]) / 2,
    )


# Process a prerecorded video using the selected model
def process_video(model, dataset, max_frames=None):

    video_path = DATASETS[dataset]

    # Load only the selected model's dependencies
    if model == "mediapipe":
        from src.vision.pose_detector import (
            create_pose_landmarker,
            detect_pose,
        )
        from src.vision.camera import (
            calculate_joint_angles,
            landmarks_are_visible,
        )

        detector = create_pose_landmarker()

    else:
        from src.vision.openpose_detector import (
            create_openpose_detector,
            detect_openpose,
        )
        from src.vision.openpose_camera import (
            calculate_openpose_angles,
        )

        detector = create_openpose_detector()

    capture = cv2.VideoCapture(str(video_path))

    output_directory = Path("results/evaluation")
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = output_directory / f"{dataset}_{model}.csv"

    fieldnames = [
        "frame_index",
        "timestamp_ms",
        "inference_ms",
        "pose_detected",
        *JOINTS,
        "torso_angle_deg",
        "hip_torque_nm",
    ]

    frame_index = 0

    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open {video_path}")

        fps = capture.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            raise RuntimeError("Invalid video frame rate")

        with open(output_path, "w", newline="") as file:

            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()

            while max_frames is None or frame_index < max_frames:

                success, frame = capture.read()

                if not success:
                    break

                height, width = frame.shape[:2]

                # Use video time instead of processing time
                timestamp_ms = int(frame_index * 1000 / fps)

                angles = {}
                torso_angle = None
                detected = False

                start = time.perf_counter()

                if model == "mediapipe":

                    result = detect_pose(detector, frame, timestamp_ms)

                    inference_ms = (time.perf_counter() - start) * 1000

                    if result.pose_landmarks:

                        detected = True
                        landmarks = result.pose_landmarks[0]

                        angles = calculate_joint_angles(landmarks, width, height)

                        if landmarks_are_visible(
                            landmarks[11],
                            landmarks[12],
                            landmarks[23],
                            landmarks[24],
                        ):

                            shoulder = midpoint(
                                (landmarks[11].x, landmarks[11].y),
                                (landmarks[12].x, landmarks[12].y),
                            )

                            hip = midpoint(
                                (landmarks[23].x, landmarks[23].y),
                                (landmarks[24].x, landmarks[24].y),
                            )

                            torso_angle = calculate_torso_inclination(
                                shoulder, hip, width, height
                            )

                else:

                    landmarks = detect_openpose(detector, frame)

                    inference_ms = (time.perf_counter() - start) * 1000

                    detected = any(point is not None for point in landmarks)

                    angles = calculate_openpose_angles(landmarks)

                    if all(landmarks[i] is not None for i in (2, 5, 9, 12)):

                        shoulder = midpoint(landmarks[2], landmarks[5])

                        hip = midpoint(landmarks[9], landmarks[12])

                        torso_angle = calculate_torso_inclination(shoulder, hip, 1, 1)

                # Estimate torque using the shared biomechanical model
                hip_torque = calculate_hip_torque(torso_angle)

                row = {
                    "frame_index": frame_index,
                    "timestamp_ms": timestamp_ms,
                    "inference_ms": round(inference_ms, 3),
                    "pose_detected": int(detected),
                    "torso_angle_deg": torso_angle,
                    "hip_torque_nm": hip_torque,
                }

                # Preserve missing measurements as empty CSV values
                for joint in JOINTS:
                    joint_name = joint.replace("_", " ").title()
                    row[joint] = angles.get(joint_name)

                writer.writerow(row)

                frame_index += 1

                if frame_index % 50 == 0:
                    print(f"Processed {frame_index} frames")

    finally:
        capture.release()

        if model == "mediapipe":
            detector.close()

    print(f"Model: {model}")
    print(f"Dataset: {dataset}")
    print(f"Frames processed: {frame_index}")
    print(f"Results saved to: {output_path}")


# Command-line interface
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["mediapipe", "openpose"],
        required=True,
    )

    parser.add_argument(
        "--dataset",
        choices=["rehabilitation", "sports"],
        required=True,
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    process_video(
        args.model,
        args.dataset,
        args.max_frames,
    )
