import csv
from pathlib import Path
from datetime import datetime


class DataRecorder:
    def __init__(self, output_directory="results"):

        # Create the results directory if it does not exist.
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)

        # Generate a filename for each recording session.
        session_time = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.file_path = self.output_directory / f"mira_session_{session_time}.csv"

        # Define the CSV column names.
        self.fieldnames = [
            "timestamp_ms",
            "person_id",
            "left_elbow",
            "right_elbow",
            "left_shoulder",
            "right_shoulder",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "torso_angle_deg",
            "hip_torque_nm",
        ]

        # Open the CSV file for writing.
        self.file = open(self.file_path, "w", newline="", encoding="utf-8")

        self.writer = csv.DictWriter(self.file, fieldnames=self.fieldnames)

        # Write the column headers.
        self.writer.writeheader()

    def record(
        self, timestamp_ms, person_id, joint_angles, torso_angle=None, hip_torque=None
    ):

        # Store the timestamp and person ID.
        row = {"timestamp_ms": timestamp_ms, "person_id": person_id}

        # Store the eight joint angles.
        # Missing measurements remain empty.
        for joint in self.fieldnames[2:10]:

            # Convert CSV column names to camera joint names.
            # Example: left_elbow becomes Left Elbow.
            joint_name = joint.replace("_", " ").title()

            row[joint] = joint_angles.get(joint_name)

        # Store the additional biomechanical measurements.
        row["torso_angle_deg"] = torso_angle
        row["hip_torque_nm"] = hip_torque

        # Write the measurement row to the CSV file.
        self.writer.writerow(row)
        self.file.flush()

    def close(self):

        # Close the recording file safely.
        self.file.close()

        print(f"Measurements saved to: {self.file_path}")
