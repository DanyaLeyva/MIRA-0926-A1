import pytest
from types import SimpleNamespace
from src.vision.joint_angles import calculate_angle


# Create synthetic landmarks without requiring a camera.
def point(x, y):
    return SimpleNamespace(x=x, y=y)


# Test a 90-degree joint angle.
def test_right_angle():
    result = calculate_angle(point(1, 0), point(0, 0), point(0, 1))
    assert result == pytest.approx(90.0)


# Test a fully extended joint.
def test_straight_angle():
    result = calculate_angle(point(-1, 0), point(0, 0), point(1, 0))
    assert result == pytest.approx(180.0)


# Test a zero-degree angle.
def test_zero_angle():
    result = calculate_angle(point(1, 0), point(0, 0), point(1, 0))
    assert result == pytest.approx(0.0)


# Test a 45-degree joint angle.
def test_acute_angle():
    result = calculate_angle(point(1, 0), point(0, 0), point(1, 1))
    assert result == pytest.approx(45.0)


# Test overlapping landmarks.
def test_invalid_landmarks():
    result = calculate_angle(point(0, 0), point(0, 0), point(1, 0))
    assert result is None


# Test correction for unequal image dimensions.
def test_frame_dimensions():
    result = calculate_angle(point(1, 0), point(0, 0), point(1, 1), 200, 100)
    assert result == pytest.approx(26.565051)
