import cv2
import time
import numpy as np
from copy import copy
from src.vision.data_recorder import DataRecorder
from src.biomechanics.hip_torque import (
    calculate_torso_inclination,
    calculate_hip_torque,
)

# Mediapipe landmark indicaes used to calcualte joint angles.
# Each tuple contains three landmarks: (point A, joint, point C).
# The middle landmark represents the vertex of the angle.

JOINT_DEFINITIONS = {
    "Left Elbow": (11, 13, 15),
    "Right Elbow": (12, 14, 16),
    "Left Shoulder": (23, 11, 13),
    "Right Shoulder": (24, 12, 14),
    "Left Hip": (11, 23, 25),
    "Right Hip": (12, 24, 26),
    "Left Knee": (23, 25, 27),
    "Right Knee": (24, 26, 28),
}


from mediapipe.tasks.python.vision import PoseLandmarksConnections
from src.vision.pose_detector import create_pose_landmarker, detect_pose
from src.vision.joint_angles import calculate_angle


def landmarks_are_visible(*landmarks, threshold=0.8):
    """
    Check whether all required landmarks are visible
    and located within the camera frame.
    """

    for landmark in landmarks:

        # Reject landmarks without a visibility score.
        if landmark.visibility is None:
            return False

        # Reject landmarks with low visibility.
        if landmark.visibility < threshold:
            return False

        # Check that the landmark is inside the camera frame.
        if not (0 <= landmark.x <= 1):
            return False

        if not (0 <= landmark.y <= 1):
            return False

    return True


def calculate_joint_angles(landmarks, frame_width, frame_height):
    """
    Calculate the angles of all eight selected joints.

    Returns a dictionary containing joint names and
    their measured angles in degrees.
    """

    joint_angles = {}

    # Iterate through each joint defined in JOINT_DEFINITIONS.
    for joint_name, indices in JOINT_DEFINITIONS.items():

        # Retrieve the three landmarks defining the joint.
        point_a = landmarks[indices[0]]
        point_b = landmarks[indices[1]]
        point_c = landmarks[indices[2]]

        # Calculate the angle only when all three
        # landmarks satisfy the visibility requirements.
        if landmarks_are_visible(point_a, point_b, point_c):

            joint_angles[joint_name] = calculate_angle(
                point_a, point_b, point_c, frame_width, frame_height
            )

        else:
            # Record unavailable measurements as None
            # rather than incorrectly assigning zero degrees.
            joint_angles[joint_name] = None

    return joint_angles


def draw_landmarkers(frame, pose_landmarks):
    height, width, _ = frame.shape

    visibility_threshold = 0.6

    def is_visible(landmark):
        return (
            landmark.visibility is not None
            and landmark.visibility >= visibility_threshold
            and 0 <= landmark.x <= 1
            and 0 <= landmark.y <= 1
        )

    # Landmark groups
    left_arm = {11, 13, 15, 17, 19, 21}
    right_arm = {12, 14, 16, 18, 20, 22}

    left_leg = {23, 25, 27, 29, 31}
    right_leg = {24, 26, 28, 30, 32}

    # Draw visible landmarks
    for landmark in pose_landmarks:
        if not is_visible(landmark):
            continue

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

    # Draw skeleton connections
    for connection in PoseLandmarksConnections.POSE_LANDMARKS:
        start = pose_landmarks[connection.start]
        end = pose_landmarks[connection.end]

        if not is_visible(start) or not is_visible(end):
            continue

        start_x = int(start.x * width)
        start_y = int(start.y * height)

        end_x = int(end.x * width)
        end_y = int(end.y * height)

        # Choose connection color
        if connection.start in left_arm and connection.end in left_arm:
            color = (0, 255, 0)  # Green

        elif connection.start in right_arm and connection.end in right_arm:
            color = (255, 0, 0)  # Blue

        elif connection.start in left_leg and connection.end in left_leg:
            color = (0, 0, 255)  # Red

        elif connection.start in right_leg and connection.end in right_leg:
            color = (0, 165, 255)  # Orange

        else:
            color = (255, 255, 255)  # White

        cv2.line(
            frame,
            (start_x, start_y),
            (end_x, end_y),
            color,
            2,
        )


def run_camera():
    """
    Capture live video, detect multiple people, maintain
    individual tracking histories, and calculate joint angles.
    """

    # Open the default webcam.
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Could not open the camera.")
        return

    print("Camera was opened successfully.")
    print("Press 'q' to quit the camera.")

    # Initialize the MediaPipe pose detection model.
    pose_landmarker = create_pose_landmarker()
    # Initalizing a new CSV recording session.
    recorder = DataRecorder()
    # Create a window that automatically fits the combined image.
    cv2.namedWindow("MIRA Camera", cv2.WINDOW_NORMAL)
    window_initialized = False

    # Use a monotonic clock for video timestamps.
    start_time = time.monotonic()
    last_timestamp_ms = -1

    # Maintain separate tracking histories for each person.
    previous_landmarks = {}
    previous_centers = {}

    # Assign unique IDs to newly detected people.
    next_person_id = 1

    # Exponential smoothing factor to reduce landmark jitter.
    smoothing_alpha = 0.4

    # Maximum normalized distance allowed when matching
    # a detection to a person from the previous frame.
    matching_threshold = 0.20

    try:
        while True:

            # Capture one frame from the webcam.
            success, frame = camera.read()

            if not success:
                print("Error: Could not read the camera frame.")
                break

            height, width = frame.shape[:2]

            # Set the width of each measurement panel in pixels.
            panel_width = 260

            # Create two black panels with the same height
            # as the camera frame.
            left_panel = np.zeros((height, panel_width, 3), dtype=np.uint8)

            right_panel = np.zeros((height, panel_width, 3), dtype=np.uint8)

            # Generate a strictly increasing timestamp
            # required by MediaPipe's VIDEO mode.
            timestamp_ms = int((time.monotonic() - start_time) * 1000)

            timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms

            # Detect all available people in the frame.
            result = detect_pose(pose_landmarker, frame, timestamp_ms)

            # Store tracking information for the current frame.
            current_centers = {}
            current_histories = {}

            # Prevent assigning the same ID to two people.
            used_ids = set()

            # Process each detected person independently.
            for person_index, landmarks in enumerate(result.pose_landmarks):

                # Estimate the person's body center using
                # the left and right hip landmarks.
                center_x = (landmarks[23].x + landmarks[24].x) / 2

                center_y = (landmarks[23].y + landmarks[24].y) / 2

                person_id = None
                closest_distance = matching_threshold

                # Compare the current body center with
                # previously tracked body centers.
                for old_id, old_center in previous_centers.items():

                    if old_id in used_ids:
                        continue

                    distance = (
                        (center_x - old_center[0]) ** 2
                        + (center_y - old_center[1]) ** 2
                    ) ** 0.5

                    # Select the closest available previous ID.
                    if distance < closest_distance:
                        closest_distance = distance
                        person_id = old_id

                # Assign a new ID if no previous person matches.
                if person_id is None:
                    person_id = next_person_id
                    next_person_id += 1

                used_ids.add(person_id)

                current_centers[person_id] = (center_x, center_y)

                # Retrieve this person's previous landmarks.
                history = previous_landmarks.get(person_id)

                smoothed_landmarks = []

                # Smooth each person's landmarks independently.
                for i, landmark in enumerate(landmarks):

                    smoothed_landmark = copy(landmark)

                    # Only smooth landmarks that are visible
                    # in both the current and previous frames.
                    if (
                        history is not None
                        and landmarks_are_visible(landmark)
                        and landmarks_are_visible(history[i])
                    ):
                        smoothed_landmark.x = (
                            smoothing_alpha * landmark.x
                            + (1 - smoothing_alpha) * history[i].x
                        )

                        smoothed_landmark.y = (
                            smoothing_alpha * landmark.y
                            + (1 - smoothing_alpha) * history[i].y
                        )

                    smoothed_landmarks.append(smoothed_landmark)

                # Save this person's landmark history.
                current_histories[person_id] = smoothed_landmarks

                # Draw this person's skeleton.
                draw_landmarkers(frame, smoothed_landmarks)

                # Calculate all eight joint angles independently.
                joint_angles = calculate_joint_angles(smoothed_landmarks, width, height)

                # Extract shoulder and hip landmarks.
                left_shoulder = smoothed_landmarks[11]
                right_shoulder = smoothed_landmarks[12]
                left_hip = smoothed_landmarks[23]
                right_hip = smoothed_landmarks[24]

                # Initialize biomechanical measurements.
                torso_angle = None
                hip_torque = None

                # Only calculate when all four landmarks are visible.
                if landmarks_are_visible(
                    left_shoulder, right_shoulder, left_hip, right_hip
                ):

                    # Calculate the midpoint between both shoulders.
                    shoulder_center = (
                        (left_shoulder.x + right_shoulder.x) / 2,
                        (left_shoulder.y + right_shoulder.y) / 2,
                    )

                    # Calculate the midpoint between both hips.
                    hip_center = (
                        (left_hip.x + right_hip.x) / 2,
                        (left_hip.y + right_hip.y) / 2,
                    )

                    # Calculate torso inclination from vertical.
                    torso_angle = calculate_torso_inclination(
                        shoulder_center, hip_center, width, height
                    )

                    # Estimate gravitational torque about the hip.
                    hip_torque = calculate_hip_torque(torso_angle)

                # Save biomechanical measurements for each detected person.
                # Save joint angles and biomechanical measurements.
                recorder.record(
                    timestamp_ms, person_id, joint_angles, torso_angle, hip_torque
                )

                # Display the person's ID near their body center.
                cv2.putText(
                    frame,
                    f"Person {person_id}",
                    (int(center_x * width), int(center_y * height)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                )

                # Display the first person's measurements on
                panel = left_panel if person_index == 0 else right_panel

                x_position = 15
                y_position = 30

                # Display the measurement panel heading.
                cv2.putText(
                    panel,
                    f"Person {person_id}",
                    (x_position, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )

                y_position += 30

                # Display all eight joint-angle measurements.
                for joint_name, angle in joint_angles.items():

                    if angle is None:
                        label = f"{joint_name}: N/A"
                        color = (0, 0, 255)
                    else:
                        label = f"{joint_name}: {angle:.1f} deg"
                        color = (0, 255, 0)

                    cv2.putText(
                        panel,
                        label,
                        (x_position, y_position),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                    )

                    y_position += 25
                    # Prepare the torso inclination display.
                if torso_angle is None:
                    torso_label = "Torso Angle: N/A"
                else:
                    torso_label = f"Torso Angle: {torso_angle:.1f} deg"

                # Prepare the estimated hip torque display.
                if hip_torque is None:
                    torque_label = "Hip Torque: N/A"
                else:
                    torque_label = f"Hip Torque: {hip_torque:.2f} Nm"

                # Add spacing between joint angles and biomechanics.
                y_position += 15

                # Display biomechanical measurements.
                for label in [torso_label, torque_label]:
                    cv2.putText(
                        panel,
                        label,
                        (x_position, y_position),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2,
                    )

                    y_position += 30

            # Update tracking histories for the next frame.
            # People no longer detected are removed.
            previous_centers = current_centers
            previous_landmarks = current_histories

            # Display the total number of detected people.
            cv2.putText(
                frame,
                f"People detected: {len(result.pose_landmarks)}",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            # Display the processed camera feed.
            display_frame = np.hstack((left_panel, frame, right_panel))

            # Display the combined interface in one window.
            # Set the initial window size only once.
            if not window_initialized:
                display_width = 1200
                scale = display_width / display_frame.shape[1]
                display_height = int(display_frame.shape[0] * scale)

                cv2.resizeWindow("MIRA Camera", display_width, display_height)

                window_initialized = True
            cv2.imshow("MIRA Camera", display_frame)
            # Press Q to exit the application.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        # Close the CSV recording session.
        recorder.close()
        # Release resources even if an error occurs.
        pose_landmarker.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_camera()
