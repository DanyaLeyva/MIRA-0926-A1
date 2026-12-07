import csv

from src.vision.data_recorder import DataRecorder


# Verify that the recorder creates a CSV file.
def test_csv_creation(tmp_path):
    recorder = DataRecorder(str(tmp_path))
    recorder.close()

    files = list(tmp_path.glob("*.csv"))
    assert len(files) == 1


# Verify that measurements are recorded correctly.
def test_record_measurements(tmp_path):
    recorder = DataRecorder(str(tmp_path))

    angles = {
        "Left Elbow": 90,
        "Right Elbow": 95,
        "Left Shoulder": 45,
        "Right Shoulder": 50,
        "Left Hip": 160,
        "Right Hip": 165,
        "Left Knee": 170,
        "Right Knee": 175,
    }

    recorder.record(1000, 1, angles, 30, 58.86)
    recorder.close()

    file = next(tmp_path.glob("*.csv"))

    with open(file, newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    assert int(rows[0]["timestamp_ms"]) == 1000
    assert int(rows[0]["person_id"]) == 1
    assert float(rows[0]["left_elbow"]) == 90
    assert float(rows[0]["right_knee"]) == 175
    assert float(rows[0]["torso_angle_deg"]) == 30
    assert float(rows[0]["hip_torque_nm"]) == 58.86


# Verify that missing measurements remain empty.
def test_missing_measurements(tmp_path):
    recorder = DataRecorder(str(tmp_path))
    recorder.record(1000, 1, {}, None, None)
    recorder.close()

    file = next(tmp_path.glob("*.csv"))

    with open(file, newline="") as f:
        rows = list(csv.DictReader(f))

    assert rows[0]["left_elbow"] == ""
    assert rows[0]["torso_angle_deg"] == ""
    assert rows[0]["hip_torque_nm"] == ""
