import cv2
import time
from copy import copy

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
    # Open the default camera
    camera = cv2.VideoCapture(0)

    # Make sure the camera opened successfully
    if not camera.isOpened():
        print("Error: Could not open the camera.")
        return

    print("Camera was opened successfully.")
    print("Press 'q' to quit the camera.")

    pose_landmarker = create_pose_landmarker()
    start_time = time.time()
    previous_landmarks = None
    smoothing_alpha = 0.4

    while True:
        # Read one frame from the camera
        success, frame = camera.read()

        if not success:
            print("Error: Could not read the camera frame.")
            break

        # create time stamp for MediaPipe video prosesing
        timestamp_ms = int((time.time() - start_time) * 1000)

        # detect pose landmarks
        result = detect_pose(pose_landmarker, frame, timestamp_ms)

        # Print when a pose is detected
        if result.pose_landmarks:
            print("Pose detected!!")

            current_landmarks = result.pose_landmarks[0]

            if previous_landmarks is None:
                previous_landmarks = [
                    (landmark.x, landmark.y) for landmark in current_landmarks
                ]

            smoothed_landmarks = []

            for i, landmark in enumerate(current_landmarks):
                prev_x, prev_y = previous_landmarks[i]

                smooth_x = smoothing_alpha * landmark.x + (1 - smoothing_alpha) * prev_x

                smooth_y = smoothing_alpha * landmark.y + (1 - smoothing_alpha) * prev_y

                smoothed_landmark = copy(landmark)
                smoothed_landmark.x = smooth_x
                smoothed_landmark.y = smooth_y

                smoothed_landmarks.append(smoothed_landmark)

            previous_landmarks = [
                (landmark.x, landmark.y) for landmark in smoothed_landmarks
            ]

            draw_landmarkers(frame, smoothed_landmarks)

            def arm_visible(shoulder, elbow, wrist):
                visibility_threshold = 0.8

                for landmark in (shoulder, elbow, wrist):
                    if landmark.visibility is None:
                        return False

                    if landmark.visibility < visibility_threshold:
                        return False

                    if not (0 <= landmark.x <= 1):
                        return False

                    if not (0 <= landmark.y <= 1):
                        return False
                return True

            # get the landmarks for the left arm
            left_shoulder = smoothed_landmarks[11]
            left_elbow = smoothed_landmarks[13]
            left_wrist = smoothed_landmarks[15]

            # Retrieve the camera frame dimensions.
            height, width = frame.shape[:2]

            # Calculate all eight joint angles using the
            # smoothed landmarks and actual frame dimensions.
            joint_angles = calculate_joint_angles(smoothed_landmarks, width, height)

            # Set the starting position for displaying measurements.
            y_position = 40

            # Display each joint angle on the camera feed.
            for joint_name, angle in joint_angles.items():

                # Handle missing or insufficiently visible landmarks.
                if angle is None:
                    label = f"{joint_name}: N/A"
                    color = (0, 0, 255)
                else:
                    label = f"{joint_name}: {angle:.1f} deg"
                    color = (0, 255, 0)

                # Overlay the measurement onto the camera frame.
                cv2.putText(
                    frame,
                    label,
                    (20, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

                # Move the next measurement down to avoid overlap.
                y_position += 30
        else:
            previous_landmarks = None

        # Display the camera frame
        cv2.imshow("MIRA Camera", frame)

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        # Close MediaPipe and release the camera
    pose_landmarker.close()
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_camera()
