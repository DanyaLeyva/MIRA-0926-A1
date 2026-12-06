import math


def calculate_torso_inclination(shoulder_center, hip_center, frame_width, frame_height):
    """
    Calculate torso inclination that is relative vertical
    using normalized shoulder and hip coordinates.
    """

    # Convert normalized coordinates into pixel distances.
    dx = (shoulder_center[0] - hip_center[0]) * frame_width
    dy = (hip_center[1] - shoulder_center[1]) * frame_height

    # Prevent calculations when both points overlap.
    if math.hypot(dx, dy) == 0:
        return None

    # Calculate the torso inclination from vertical.
    angle = math.degrees(math.atan2(dx, dy))

    return angle


def calculate_hip_torque(torso_angle, mass=40.0, com_distance=0.30, gravity=9.81):
    """
    an estimate on gravitational torque about the hip using
    a simplified static biomechanical model.
    Returns torque in Newton-meters (N·m).
    """

    # Do not calculate torque when the angle is missing.
    if torso_angle is None:
        return None

    # Convert degrees to radians.
    theta = math.radians(torso_angle)

    # Calculate gravitational torque magnitude.
    torque = mass * gravity * com_distance * abs(math.sin(theta))

    return torque
