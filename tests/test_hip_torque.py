import pytest

from src.biomechanics.hip_torque import (
    calculate_torso_inclination,
    calculate_hip_torque,
)


# Test an upright torso.
def test_upright_torso():
    assert calculate_torso_inclination((0, 0), (0, 1), 1, 1) == pytest.approx(0.0)


# Test rightward torso inclination.
def test_right_inclination():
    assert calculate_torso_inclination((1, 0), (0, 1), 1, 1) == pytest.approx(45.0)


# Test leftward torso inclination.
def test_left_inclination():
    assert calculate_torso_inclination((-1, 0), (0, 1), 1, 1) == pytest.approx(-45.0)


# Test overlapping torso landmarks.
def test_invalid_torso():
    assert calculate_torso_inclination((0, 0), (0, 0), 1, 1) is None


# Verify torque at different inclination angles.
@pytest.mark.parametrize(
    "angle, expected",
    [(0, 0.0), (15, 30.4682), (30, 58.86), (45, 83.2398), (60, 101.9485), (90, 117.72)],
)
def test_hip_torque(angle, expected):
    assert calculate_hip_torque(angle) == pytest.approx(expected, abs=0.01)


# Verify symmetry of torque magnitude.
def test_torque_symmetry():
    assert calculate_hip_torque(-30) == pytest.approx(calculate_hip_torque(30))


# Verify handling of missing measurements.
def test_missing_angle():
    assert calculate_hip_torque(None) is None
