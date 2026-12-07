import numpy as np

from src.evaluation.kinect_reference import synchronize_frames


# Create synthetic Kinect reference timestamps.
def create_reference():
    return {
        "frames": [
            {"timestamp_usec": 0},
            {"timestamp_usec": 33333},
            {"timestamp_usec": 66667},
        ]
    }


# Verify that identical timestamps are matched correctly.
def test_exact_synchronization():
    reference = create_reference()
    timestamps = np.array([0, 0.033333, 0.066667])

    matches = synchronize_frames(reference, timestamps, 0)

    assert matches == [(0, 0, 0), (1, 1, 0), (2, 2, 0)]


# Verify that a recording offset is applied correctly.
def test_timestamp_offset():
    reference = {"frames": [{"timestamp_usec": 50000}, {"timestamp_usec": 83333}]}

    timestamps = np.array([0, 0.033333])
    matches = synchronize_frames(reference, timestamps, 50000)

    assert matches == [(0, 0, 0), (1, 1, 0)]


# Verify that the nearest reference frame is selected.
def test_nearest_frame():
    reference = create_reference()
    timestamps = np.array([0.034])

    matches = synchronize_frames(reference, timestamps, 0)

    assert matches == [(0, 1, 667)]


# Verify that unmatched timestamps are rejected.
def test_unmatched_timestamp():
    reference = create_reference()
    timestamps = np.array([1.0])

    matches = synchronize_frames(reference, timestamps, 0)

    assert matches == []
