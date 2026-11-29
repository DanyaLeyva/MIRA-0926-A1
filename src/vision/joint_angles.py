import math


def calculate_angle(point_a, point_b, point_c, frame_width=1, frame_height=1):
    """
    Calc the 2D angle between three body landmarks.

    parameters:
        point_a: First body landmark.
        point_b: center joiny(vertex of the angle).
        point_c: Third body landmark.
        frame_width: width of the image in pixels.
        frame_height: height of the image in pixels.

    Returns:
        Joint angle in degree, or None if the angle cannot be calculated.

    """
    # Convert normalized coordinates into pixel coordinates.
    # This corrects for differences between image width
    # and image height.
    ax = point_a.x * frame_width
    ay = point_a.y * frame_height

    bx = point_b.x * frame_width
    by = point_b.y * frame_height

    cx = point_c.x * frame_width
    cy = point_c.y * frame_height

    # Create two vectors originating from the center joint.
    vector_a = (ax - bx, ay - by)
    vector_b = (cx - bx, cy - by)

    # Calculate the dot product between the two vectors.
    dot_product = vector_a[0] * vector_b[0] + vector_a[1] * vector_b[1]

    # Calculate the magnitude (length) of each vector.
    magnitude_a = math.hypot(*vector_a)
    magnitude_b = math.hypot(*vector_b)

    # Prevent division by zero if two landmarks overlap.
    if magnitude_a == 0 or magnitude_b == 0:
        return None

    # Calculate the cosine of the angle between the vectors.
    cosine_angle = dot_product / (magnitude_a * magnitude_b)

    # Prevent floating-point rounding errors from producing
    # values outside the valid domain of arccosine.
    cosine_angle = max(-1.0, min(1.0, cosine_angle))

    # Calculate the angle in radians and convert to degrees.
    angle = math.degrees(math.acos(cosine_angle))

    return angle
