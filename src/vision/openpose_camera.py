import cv2
import time

from types import SimpleNamespace
from src.vision.data_recorder import DataRecorder
from src.vision.openpose_detector import create_openpose_detector, detect_openpose
from src.vision.joint_angles import calculate_angle
from src.biomechanics.hip_torque import (
    calculate_torso_inclination,
    calculate_hip_torque,
)

# --------------------------------------------------
# BODY_25 skeleton connections
# Connects landmarks to visualize the human skeleton.
# --------------------------------------------------

POSE_PAIRS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (1, 5),
    (5, 6),
    (6, 7),
    (1, 8),
    (8, 9),
    (9, 10),
    (10, 11),
    (8, 12),
    (12, 13),
    (13, 14),
    (0, 15),
    (15, 17),
    (0, 16),
    (16, 18),
    (14, 19),
    (19, 20),
    (14, 21),
    (11, 22),
    (22, 23),
    (11, 24),
]


# --------------------------------------------------
# Joint definitions
# Each angle requires three anatomical landmarks.
# --------------------------------------------------

JOINT_DEFINITIONS = {
    "Left Elbow": (5, 6, 7),
    "Right Elbow": (2, 3, 4),
    "Left Shoulder": (12, 5, 6),
    "Right Shoulder": (9, 2, 3),
    "Left Hip": (5, 12, 13),
    "Right Hip": (2, 9, 10),
    "Left Knee": (12, 13, 14),
    "Right Knee": (9, 10, 11),
}


def calculate_openpose_angles(landmarks):
    """
    Calculate joint angles using the shared MIRA function.
    This allows both pose estimation models to use
    the same mathematical method.
    """

    angles = {}

    for name, (a, b, c) in JOINT_DEFINITIONS.items():

        # Avoid calculating angles from missing landmarks.
        if any(landmarks[i] is None for i in (a, b, c)):
            angles[name] = None
            continue

        # Convert OpenPose tuples into objects compatible
        # with the existing joint-angle function.
        points = [
            SimpleNamespace(x=landmarks[i][0], y=landmarks[i][1]) for i in (a, b, c)
        ]

        # OpenPose coordinates are already in pixels.
        angles[name] = calculate_angle(*points)

    return angles


def run_openpose_camera():

    # Load the model and initialize the camera.
    net = create_openpose_detector()
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Unable to access camera.")
        camera.release()
        return

    # Initialize CSV recording for OpenPose measurements.
    recorder = DataRecorder("results/openpose")

    # Establish the session starting time.
    start_time = time.monotonic()

    try:
        while True:

            success, frame = camera.read()

            if not success:
                break

            # Start measuring processing time.
            start = time.perf_counter()

            # Detect body landmarks.
            landmarks = detect_openpose(net, frame)

            # Calculate the eight joint angles.
            joint_angles = calculate_openpose_angles(landmarks)

            # ------------------------------------------
            # Biomechanical measurements
            # ------------------------------------------

            torso_angle = None
            hip_torque = None

            # Required shoulder and hip landmarks.
            required_points = (2, 5, 9, 12)

            # Only calculate when all required
            # landmarks are available.
            if all(landmarks[i] is not None for i in required_points):

                # Calculate the shoulder midpoint.
                shoulder_center = (
                    (landmarks[2][0] + landmarks[5][0]) / 2,
                    (landmarks[2][1] + landmarks[5][1]) / 2,
                )

                # Calculate the hip midpoint.
                hip_center = (
                    (landmarks[9][0] + landmarks[12][0]) / 2,
                    (landmarks[9][1] + landmarks[12][1]) / 2,
                )

                # Calculate torso inclination.
                # Coordinates are already in pixels.
                torso_angle = calculate_torso_inclination(
                    shoulder_center, hip_center, 1, 1
                )

                # Estimate gravitational hip torque.
                hip_torque = calculate_hip_torque(torso_angle)

            # Calculate elapsed session time in milliseconds.
            timestamp_ms = int((time.monotonic() - start_time) * 1000)

            # Save measurements when a pose is detected.
            if any(point is not None for point in landmarks):
                recorder.record(timestamp_ms, 1, joint_angles, torso_angle, hip_torque)

            # ------------------------------------------
            # Skeleton visualization
            # ------------------------------------------

            # Draw connections between visible landmarks.
            for a, b in POSE_PAIRS:

                if landmarks[a] is not None and landmarks[b] is not None:
                    cv2.line(
                        frame, landmarks[a][:2], landmarks[b][:2], (255, 255, 255), 2
                    )

            # Draw individual detected landmarks.
            for point in landmarks:

                if point is not None:
                    cv2.circle(frame, point[:2], 5, (0, 255, 0), -1)

            # ------------------------------------------
            # Performance measurement
            # ------------------------------------------

            elapsed = time.perf_counter() - start

            fps = 1 / elapsed if elapsed > 0 else 0

            cv2.putText(
                frame,
                f"OpenPose BODY_25 | FPS: {fps:.2f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

            # ------------------------------------------
            # Display joint-angle measurements
            # ------------------------------------------

            y = 65

            for name, angle in joint_angles.items():

                if angle is None:
                    label = f"{name}: N/A"
                else:
                    label = f"{name}: {angle:.1f} deg"

                cv2.putText(
                    frame,
                    label,
                    (15, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )

                y += 25

            # ------------------------------------------
            # Display biomechanical measurements
            # ------------------------------------------

            torso_label = (
                f"Torso Angle: {torso_angle:.1f} deg"
                if torso_angle is not None
                else "Torso Angle: N/A"
            )

            torque_label = (
                f"Est. Hip Torque: {hip_torque:.2f} Nm"
                if hip_torque is not None
                else "Est. Hip Torque: N/A"
            )

            cv2.putText(
                frame,
                torso_label,
                (15, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                torque_label,
                (15, y + 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2,
            )

            # Display the processed camera frame.
            cv2.imshow("MIRA - OpenPose", frame)

            # Press Q to exit the application.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        # Close the CSV file and release camera resources.
        recorder.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_openpose_camera()
