# MIRA-0926-A1

**MIRA — Motion Intelligence & Recognition Assistant**

Vision-Based Biomechanical Analysis and Pose Estimation Reliability

MIRA is a vision-based research platform designed to investigate human movement analysis, pose-estimation reliability, and simplified biomechanical measurements using consumer camera hardware.

## Public Application

**Live Website:** https://mira-0926-a1.streamlit.app

The public application provides:

- Image-based human pose estimation
- Skeletal landmark visualization
- Joint-angle measurements
- Torso inclination measurements
- Simplified hip-joint torque estimation
- Interactive access to experimental research results

The public application uses MediaPipe for image analysis. OpenPose is implemented separately for comparative experimental evaluation.

## Research Focus

MIRA investigates how differences between markerless pose-estimation methods influence human movement measurements and downstream biomechanical calculations.

The project compares MediaPipe and OpenPose using rehabilitation and sports movement recordings.

## Research Questions

### RQ1 — Joint-Angle Reliability

How do MediaPipe and OpenPose compare in joint-angle measurement accuracy and reliability?

### RQ2 — Biomechanical Analysis

How do differences in pose estimation influence simplified hip-joint torque estimates?

### RQ3 — Recording Conditions

How do movement characteristics and recording conditions influence pose-estimation reliability?

## Project Objectives

- Develop a real-time computer vision pipeline.
- Implement MediaPipe and OpenPose pose estimation.
- Calculate joint angles from detected body landmarks.
- Evaluate measurement availability and processing performance.
- Compare estimated measurements against available reference data.
- Investigate the influence of pose-estimation differences on biomechanical calculations.
- Develop a publicly accessible research application.

## Technologies

- Python 3.12
- OpenCV
- MediaPipe
- OpenPose
- NumPy
- Matplotlib
- Streamlit
- Pytest
- FFmpeg
- Git and GitHub

## System Architecture

Camera or Image Input
→ Pose Estimation
→ Body Landmark Extraction
→ Joint-Angle Calculation
→ Biomechanical Analysis
→ Visualization and Data Recording

The modular architecture separates pose estimation, biomechanical calculations, experimental evaluation, and user interaction.

## Implemented Features

### Computer Vision

- Real-time webcam analysis
- MediaPipe pose estimation
- OpenPose-based experimental pipeline
- Skeleton visualization
- Landmark visibility filtering
- Landmark smoothing
- Basic multi-person tracking in the MediaPipe webcam pipeline

### Biomechanical Measurements

- Left and right elbow angles
- Left and right shoulder angles
- Left and right hip angles
- Left and right knee angles
- Torso inclination
- Simplified hip-joint torque estimation

### Data Analysis

- CSV measurement recording
- Video-based experimental evaluation
- Inference performance comparison
- Measurement availability analysis
- Mean Absolute Error (MAE)
- Root Mean Square Error (RMSE)
- Reference data synchronization
- Experimental result visualization

## Biomechanical Model

The simplified gravitational hip-torque model is defined as:

$$
\tau = mgL|\sin(\theta)|
$$

Where:

- τ = estimated hip torque (N·m)
- m = assumed effective upper-body mass (40 kg)
- g = gravitational acceleration (9.81 m/s²)
- L = assumed center-of-mass distance (0.30 m)
- θ = torso inclination relative to vertical

This model estimates a simplified gravitational moment rather than directly measuring actual physiological joint torque.

## Experimental Datasets

### Rehabilitation — ExeCheck

- Movement: Forward lunge
- Evaluated frames: 542
- Reference: Azure Kinect skeletal tracking
- Synchronized reference evaluation

### Sports — Pipelines Open Dataset

- Movement: Countermovement jump
- Evaluated frames: 250
- Reference investigation: C3D motion-capture data

A total of 792 video frames were evaluated across both datasets, producing 1,584 model inference records.

## Experimental Results

### Inference Performance

| Dataset        | MediaPipe |  OpenPose |
| -------------- | --------: | --------: |
| Rehabilitation |  29.90 ms | 140.79 ms |
| Sports         |  40.60 ms | 156.47 ms |

![Inference Performance](assets/figures/inference_performance.png)

### Rehabilitation Reference Evaluation

| Measurement          | MediaPipe MAE | OpenPose MAE |
| -------------------- | ------------: | -----------: |
| Right hip            |         3.94° |        6.60° |
| Right knee           |         6.24° |       10.20° |
| Torso inclination    |         2.36° |        4.12° |
| Estimated hip torque |      4.00 N·m |     7.13 N·m |

![Reference Evaluation](assets/figures/kinect_reference_mae.png)

### Biomechanical Comparison

![Rehabilitation Torque](assets/figures/rehabilitation_hip_torque.png)

![Sports Torque](assets/figures/sports_hip_torque.png)

The evaluated MediaPipe implementation demonstrated faster inference performance and lower errors for several measurements against the synchronized Kinect reference.

Differences between the two pose-estimation implementations also produced substantial differences in estimated hip torque.

These findings are specific to the evaluated recordings and implementation configurations.

## Software Testing

The project includes 25 automated unit tests covering:

- Joint-angle calculations
- Torso inclination
- Hip-torque calculations
- CSV data recording
- Reference synchronization
- Missing and invalid measurements

**Latest test result: 25/25 passed.**

## Project Structure

```text
MIRA-0926-A1/
├── assets/
│   └── figures/
├── models/
├── src/
│   ├── vision/
│   ├── biomechanics/
│   └── evaluation/
├── tests/
├── paper/
├── sandbox/
├── app.py
├── main.py
├── requirements.txt
├── requirements-openpose.txt
├── packages.txt
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/DanyaLeyva/MIRA-0926-A1.git
cd MIRA-0926-A1
```

### 2. Create a Python Environment

```bash
conda create -n mira python=3.12
conda activate mira
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
pip install pytest
```

### 4. Run the Web Application

```bash
python -m streamlit run app.py
```

### 5. Run Real-Time Webcam Analysis

```bash
python -m src.vision.camera
```

Allow camera access if prompted. Press `q` to exit.

### 6. Run Automated Tests

```bash
python -m pytest -v
```

## Experimental Reproducibility

OpenPose requires a separate environment and compatible model configuration and weight files.

The original experimental datasets and OpenPose model files are not distributed with this repository. They must be obtained separately before reproducing the full comparative experiments.

## Research Limitations

- Two-dimensional joint-angle measurements are sensitive to camera perspective.
- Occlusion and rapid movements may reduce landmark reliability.
- The OpenPose implementation uses independent heatmap-based landmark extraction rather than the complete multi-person association pipeline.
- Kinect skeletal estimates are reference measurements rather than absolute ground truth.
- Sports motion-capture synchronization could not be reliably established.
- Camera distance and viewing angle were not independently evaluated through controlled experiments.
- The simplified torque model does not account for dynamic forces, external loads, or individualized anthropometric measurements.
- The experimental findings are limited to the selected movement recordings.

## Future Work

- Expand experimental datasets and movement categories.
- Conduct controlled camera-angle and distance experiments.
- Improve multi-person tracking and occlusion handling.
- Investigate three-dimensional biomechanical measurements.
- Extend the biomechanical model to include dynamic forces.
- Explore applications in rehabilitation, wearable robotics, and human–robot interaction.

## Development Status

- [x] Research planning and literature review
- [x] MediaPipe implementation
- [x] Joint-angle measurements
- [x] Biomechanical modeling
- [x] OpenPose implementation
- [x] Comparative experiments
- [x] Rehabilitation reference evaluation
- [x] Experimental visualizations
- [x] Automated software testing
- [x] Public web application deployment
- [ ] Final research paper

## Project Documentation

Research logs, literature reviews, development decisions, and experimental documentation are maintained in the [MIRA GitHub Wiki](https://github.com/DanyaLeyva/MIRA-0926-A1/wiki).

## Author

**Danya Leyva**

Computer Science

California State University, Dominguez Hills

CSC 492 — Senior Design

Fall 2026
