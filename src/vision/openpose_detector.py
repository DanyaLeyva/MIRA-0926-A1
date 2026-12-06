import cv2

# OpenPose BODY_25 model paths
MODEL_CONFIG = "models/openpose/pose_deploy.prototxt"
MODEL_WEIGHTS = "models/openpose/pose_iter_584000.caffemodel"

# Number of body landmarks
NUM_POINTS = 25

# Minimum landmark confidence
CONFIDENCE_THRESHOLD = 0.1


def create_openpose_detector():
    """Load the pretrained OpenPose model."""

    net = cv2.dnn.readNetFromCaffe(MODEL_CONFIG, MODEL_WEIGHTS)

    # Run inference using the CPU
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    return net


def detect_openpose(net, frame):
    """Detect body landmarks from an input frame."""

    height, width = frame.shape[:2]

    # Prepare the image for inference
    blob = cv2.dnn.blobFromImage(
        frame, 1.0 / 256, (320, 192), (128, 128, 128), swapRB=False, crop=False
    )

    net.setInput(blob)
    output = net.forward()

    output_height = output.shape[2]
    output_width = output.shape[3]

    landmarks = []

    # Extract the strongest prediction for each landmark
    for i in range(NUM_POINTS):

        heatmap = output[0, i, :, :]

        _, confidence, _, point = cv2.minMaxLoc(heatmap)

        # Convert coordinates to the original frame size
        x = width * point[0] / output_width
        y = height * point[1] / output_height

        if confidence > CONFIDENCE_THRESHOLD:
            landmarks.append((int(x), int(y), confidence))
        else:
            landmarks.append(None)

    return landmarks
