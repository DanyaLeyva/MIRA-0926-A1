import streamlit as st
import cv2
import numpy as np
import time

from src.vision.pose_detector import create_pose_landmarker, detect_pose

from src.vision.camera import calculate_joint_angles, draw_landmarkers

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

                    for landmarks in result.pose_landmarks:
                        draw_landmarkers(frame, landmarks)

                    st.success("Human pose detected.")

                else:
                    st.warning("No human pose detected.")

                st.image(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    caption="Pose Estimation Results",
                )

            finally:
                landmarker.close()

elif page == "Research Results":
    st.header("Experimental Results")

elif page == "About":
    st.header("About MIRA")
    st.write("CSC 492 — Senior Design")
    st.write("California State University, Dominguez Hills")
    st.write("Developed by Danya Leyva")
