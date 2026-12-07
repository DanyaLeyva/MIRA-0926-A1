import streamlit as st
import cv2
import numpy as np
import time

from src.vision.pose_detector import create_pose_landmarker, detect_pose

# Import existing movement analysis and visualization functions
from src.vision.camera import (
    calculate_joint_angles,
    draw_landmarkers,
    landmarks_are_visible,
)

# Import existing biomechanical calculation functions
from src.biomechanics.hip_torque import (
    calculate_torso_inclination,
    calculate_hip_torque,
)

# Configure the browser page
st.set_page_config(page_title="MIRA-0926-A1", page_icon="🔬", layout="wide")

# Application heading
st.title("MIRA-0926-A1")
st.subheader("Motion Intelligence & Recognition Assistant")

st.write(
    "A vision-based research platform for human movement "
    "analysis, pose estimation, and biomechanical measurements."
)

# Navigation
page = st.sidebar.radio(
    "Navigation", ["Home", "Movement Analysis", "Research Results", "About"]
)

if page == "Home":
    st.header("Welcome to MIRA")
    st.write(
        "Explore markerless pose estimation, joint-angle "
        "measurements, and simplified hip torque estimation."
    )

elif page == "Movement Analysis":
    st.header("Movement Analysis")

    st.write("Upload an image to analyze human movement.")

    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:

        # Convert the uploaded image into an OpenCV frame
        image_bytes = np.frombuffer(uploaded_file.getvalue(), np.uint8)

        frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

        if frame is None:
            st.error("Unable to read the uploaded image.")
            st.stop()

        if st.button("Analyze Movement"):

            # Initialize the existing pose estimation model
            landmarker = create_pose_landmarker()

            try:
                result = detect_pose(landmarker, frame, int(time.monotonic() * 1000))

                if result.pose_landmarks:

                    # Obtain image dimensions for angle calculations
                    frame_height, frame_width = frame.shape[:2]

                    # Analyze each detected person
                    for person_id, landmarks in enumerate(
                        result.pose_landmarks, start=1
                    ):

                        # Draw skeletal landmarks
                        draw_landmarkers(frame, landmarks)

                        # Calculate joint angles
                        joint_angles = calculate_joint_angles(
                            landmarks, frame_width, frame_height
                        )

                        st.subheader(f"Person {person_id} — Joint Measurements")

                        # Display measurements in a table
                        measurements = [
                            {
                                "Joint": joint,
                                "Angle": (
                                    f"{angle:.2f}°" if angle is not None else "N/A"
                                ),
                            }
                            for joint, angle in joint_angles.items()
                        ]

                        st.table(measurements)
                        # Initialize biomechanical measurements
                        torso_angle = None
                        hip_torque = None

                        # Verify shoulder and hip landmark visibility
                        if landmarks_are_visible(
                            landmarks[11],
                            landmarks[12],
                            landmarks[23],
                            landmarks[24],
                        ):
                            # Calculate midpoint between shoulders
                            shoulder_center = (
                                (landmarks[11].x + landmarks[12].x) / 2,
                                (landmarks[11].y + landmarks[12].y) / 2,
                            )

                            # Calculate midpoint between hips
                            hip_center = (
                                (landmarks[23].x + landmarks[24].x) / 2,
                                (landmarks[23].y + landmarks[24].y) / 2,
                            )

                            # Calculate torso inclination
                            torso_angle = calculate_torso_inclination(
                                shoulder_center,
                                hip_center,
                                frame_width,
                                frame_height,
                            )

                            # Estimate simplified static hip torque
                            hip_torque = calculate_hip_torque(torso_angle)

                        # Display biomechanical measurements
                        st.subheader("Biomechanical Measurements")

                        col1, col2 = st.columns(2)

                        col1.metric(
                            "Torso Inclination",
                            f"{torso_angle:.2f}°" if torso_angle is not None else "N/A",
                        )

                        col2.metric(
                            "Estimated Hip Torque",
                            (
                                f"{hip_torque:.2f} N·m"
                                if hip_torque is not None
                                else "N/A"
                            ),
                        )

                        st.caption(
                            "Simplified static model: assumed mass of "
                            "40 kg and center-of-mass distance of 0.30 m. "
                            "For research purposes only."
                        )

                    st.success("Human pose detected.")

                else:
                    st.warning("No human pose detected.")

                # Display the analyzed image
                st.image(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    caption="Pose Estimation Results",
                )

            finally:
                landmarker.close()

elif page == "Research Results":
    st.header("Experimental Results")

    st.write(
        "Comparative evaluation of MediaPipe and OpenPose "
        "using rehabilitation and sports datasets."
    )

    # Experimental dataset summary
    col1, col2, col3 = st.columns(3)

    col1.metric("Pose Estimation Models", 2)
    col2.metric("Datasets", 2)
    col3.metric("Video Frames Analyzed", 792)

    st.divider()

    # Organize experimental results into tabs
    performance, rehab, sports, reference = st.tabs(
        [
            "Computational Performance",
            "Rehabilitation",
            "Sports",
            "Reference Evaluation",
        ]
    )

    # Computational performance
    with performance:
        st.subheader("Inference Performance")

        st.image("assets/figures/inference_performance.png")

        st.write(
            "MediaPipe achieved approximately 3.9 to 4.7 times "
            "faster inference than OpenPose in our experiments."
        )

    # Rehabilitation dataset results
    with rehab:
        st.subheader("Rehabilitation — Forward Lunge")

        st.caption("ExeCheck dataset | 542 analyzed frames")

        st.image("assets/figures/rehabilitation_availability.png")

        st.image("assets/figures/rehabilitation_hip_torque.png")

        st.write(
            "The mean absolute difference in estimated hip torque "
            "between the two models was 5.32 N·m."
        )

    # Sports dataset results
    with sports:
        st.subheader("Sports — Countermovement Jump")

        st.caption("Pipelines Open Dataset | 250 analyzed frames")

        st.image("assets/figures/sports_availability.png")

        st.image("assets/figures/sports_hip_torque.png")

        st.write(
            "The mean absolute difference in estimated hip torque "
            "between the two models was 51.53 N·m."
        )

        st.warning(
            "Sports reference synchronization could not be verified. "
            "These results represent inter-model disagreement, "
            "not validated measurement accuracy."
        )

    # Reference evaluation
    with reference:
        st.subheader("Kinect Reference Evaluation")

        st.caption("542 synchronized rehabilitation frames")

        st.image("assets/figures/kinect_reference_mae.png")

        st.image("assets/figures/kinect_reference_rmse.png")

        st.image("assets/figures/kinect_reference_torque.png")

        st.write(
            "Estimated hip torque MAE was 4.00 N·m for "
            "MediaPipe and 7.13 N·m for OpenPose."
        )

        st.caption(
            "Kinect skeletal tracking serves as a reference. "
            "Torque values are simplified estimates, "
            "not directly measured physiological joint torque."
        )

        st.divider()

        st.subheader("Sports Reference Synchronization")

        st.image("assets/figures/sports_reference_verification.png")

        st.write(
            "Synchronization limitations prevented direct "
            "reference-based error analysis for the sports dataset."
        )

elif page == "About":
    st.header("About MIRA")
    st.write("CSC 492 — Senior Design")
    st.write("California State University, Dominguez Hills")
    st.write("Developed by Danya Leyva")
