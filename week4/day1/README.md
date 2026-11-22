# Week 4 — Day 1: ICP Registration & CNN Training

The first day of Week 4 introduces **Iterative Closest Point (ICP)** for 3D point cloud registration and revisits Convolutional Neural Networks (CNNs) using PyTorch.

The goal is to understand the mathematical foundations of point cloud alignment, experiment with Open3D registration methods, and implement a reproducible CNN training pipeline with a separate validation dataset.

## Learning Objectives

- Understand the ICP algorithm and its iterative optimization process.
- Learn how point correspondences are established.
- Compare Point-to-Point and Point-to-Plane ICP.
- Understand registration evaluation metrics: Fitness and Inlier RMSE.
- Analyze how correspondence distance thresholds affect registration.
- Build a CNN training pipeline using PyTorch.
- Introduce a separate validation dataset to monitor overfitting.
- Save model checkpoints, training metrics, and visualization plots.

---

# Part 1 — ICP Registration with Open3D

## 1. Dataset

The experiments use the built-in Open3D demonstration dataset:

`DemoICPPointClouds`

It contains two 3D point clouds:

- **Source** — the point cloud being transformed.
- **Target** — the reference point cloud.

The dataset is downloaded automatically by Open3D.

## 2. Registration Methods

Two ICP algorithms are evaluated.

### Point-to-Point ICP

Minimizes the Euclidean distance between corresponding points.

- Does not require surface normals.
- Uses point-to-point correspondences.
- Provides a basic registration approach.

### Point-to-Plane ICP

Minimizes the distance between source points and tangent planes of the target surface.

- Requires surface normals.
- Often converges faster on smooth surfaces.
- Can provide better alignment for structured surfaces.

## 3. Experimental Parameters

Maximum ICP iterations: `200`

Correspondence distance thresholds:

| Threshold | Description |
|---|---|
| 0.01 | Very restrictive correspondence distance |
| 0.02 | Restrictive correspondence distance |
| 0.05 | Moderate correspondence distance |
| 0.10 | More permissive correspondence distance |

The threshold is expressed in the coordinate units of the point cloud.

## 4. Evaluation Metrics

### Fitness

Measures the proportion of source points that have valid correspondences within the specified distance threshold.

Higher values generally indicate greater overlap.

### Inlier RMSE

Measures the root mean square distance between accepted correspondences.

Lower values indicate smaller registration errors.

Both metrics must be considered together when evaluating registration quality.

## 5. Experiment Results

The following graphs are generated:

- `day1_fitness.png` — Fitness comparison across different thresholds.
- `day1_rmse.png` — Inlier RMSE comparison across different thresholds.

The registration results are saved as PLY point clouds for further visualization.

## 6. ICP Results — Day 1

The following table is reserved for the threshold-based experiments performed on Day 1.

| Method | Threshold | Fitness | Inlier RMSE |
|---|---:|---:|---:|
| Initial | 0.01 | — | — |
| Initial | 0.02 | — | — |
| Initial | 0.05 | — | — |
| Initial | 0.10 | — | — |
| Point-to-Point | 0.05 | — | — |
| Point-to-Plane | 0.05 | — | — |

**Note:** The exact numerical results for these experiments have not yet been verified in the available reports.

Run the experiment to obtain the missing values:

```bash
python week4/day1/day1_icp_tutorial.py
```

Copy the corresponding Fitness and Inlier RMSE values from the console output or generated metrics files.

---

# Part 2 — CIFAR-10 CNN with PyTorch

## 1. Dataset

The project uses the CIFAR-10 image classification dataset.

The dataset contains 60,000 color images divided into 10 classes.

| Dataset | Images | Purpose |
|---|---:|---|
| Training | 45,000 | Model optimization |
| Validation | 5,000 | Monitoring generalization |
| Testing | 10,000 | Final model evaluation |

The original CIFAR-10 training dataset is split reproducibly using a fixed random seed (`42`).

The test dataset remains separate throughout training.

## 2. CNN Architecture

The implemented CNN contains three convolutional blocks.

| Component | Configuration |
|---|---|
| Input | 3 × 32 × 32 |
| Block 1 | 64 convolutional filters |
| Block 2 | 128 convolutional filters |
| Block 3 | 256 convolutional filters |
| Normalization | Batch Normalization |
| Activation | ReLU |
| Pooling | Max Pooling |
| Regularization | Dropout |
| Classifier | Fully Connected Layers |
| Output | 10 classes |

## 3. Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Weight Decay | 0.0001 |
| Batch Size | 128 |
| Scheduler | CosineAnnealingLR |
| Loss Function | CrossEntropyLoss |
| Random Seed | 42 |

## 4. Data Augmentation

Training images are augmented using:

- Random Cropping with padding.
- Random Horizontal Flipping.
- Normalization using CIFAR-10 channel statistics.

Validation and test images are normalized without random augmentation.

## 5. Model Evaluation

The training pipeline tracks four metrics after every epoch:

- Training Loss.
- Training Accuracy.
- Validation Loss.
- Validation Accuracy.

The best model checkpoint is selected based on validation accuracy.

After training, the saved best checkpoint is evaluated on the independent test dataset.

**Target:** 70%+ test accuracy.

This is an experimental target, not a guaranteed result.

## 6. Training Visualizations

The following graphs are generated:

- `loss.png` — Training and validation loss.
- `accuracy.png` — Training and validation accuracy.

These graphs help identify:

- Overfitting.
- Underfitting.
- Training convergence.
- Differences between training and validation performance.

## 7. CNN Results

The following results are available from the CIFAR-10 experiment documented in Day 3.

| Metric | Result |
|---|---:|
| Training Epochs | 50 |
| Best Validation Accuracy | 93.00% |
| Final Test Accuracy | 92.01% |
| Training Time | 5,970 s |
| Target Accuracy | ≥70% |
| Target Achieved | YES |

**Important:** These values come from the Day 3 experiment, not a separately verified Day 1 training run.

The final test accuracy was measured after reloading the saved model checkpoint.

### Results Analysis

The trained CNN achieved:

- 93.00% best validation accuracy.
- 92.01% test accuracy.
- Performance exceeding the initial 70% target by 22.01 percentage points.

The small difference between validation and test accuracy suggests good generalization on the independent test dataset.

The exact Best Epoch and Final Test Loss are not included because their values have not been verified.

**Source:** `week4/day3/results/day3/cifar_test_report.txt`

---

# Part 3 — Additional Experiments

## 1. Day 3 — ICP Method Comparison

Additional experiments compare Open3D Point-to-Point and Point-to-Plane ICP.

| Method | Iterations | Initial RMSE | Final RMSE |
|---|---:|---:|---:|
| Open3D Point-to-Point | 13 | 0.002435 | ~1.4e-16 |
| Open3D Point-to-Plane | 4 | 0.000781 | ~3.7e-17 |

### Observations

- Point-to-Plane converged in fewer iterations.
- Both methods achieved extremely small final RMSE values.
- Point-to-Plane started with a lower initial RMSE.

These experiments demonstrate how different ICP error formulations influence convergence.

**Source:** `week4/day3/results/day3/icp_method_comparison.csv`

## 2. Day 4 — Real Scan Registration

Registration experiments were performed using three point cloud scans.

Two approaches were compared:

- Open3D Point-to-Plane ICP.
- Custom Point-to-Point ICP.

### Registration Results

| Scan Pair | Method | Fitness | Inlier RMSE |
|---|---|---:|---:|
| scan1 → scan2 | Open3D | 0.6658 | 0.022309 |
| scan1 → scan2 | Custom ICP | 0.6665 | 0.022146 |
| scan2 → scan3 | Open3D | 0.8020 | 0.022053 |
| scan2 → scan3 | Custom ICP | 0.8123 | 0.022970 |

### Registration Pipeline — scan1 → scan2

| Stage | Fitness | Inlier RMSE |
|---|---:|---:|
| Before Registration | 0.1823 | 0.053558 |
| After RANSAC | 0.6710 | 0.029001 |
| RANSAC + Open3D Point-to-Plane | 0.6658 | 0.022310 |
| RANSAC + Custom Point-to-Point | 0.6665 | 0.022147 |

### Observations

- RANSAC significantly improved the initial alignment.
- Both ICP implementations reduced the registration error.
- Custom ICP achieved slightly higher fitness and lower RMSE for scan1 → scan2.
- For scan2 → scan3, Custom ICP achieved higher fitness but slightly higher RMSE than Open3D.

These results demonstrate that the best registration method depends on the input point clouds and evaluation metrics.

**Results:** `results/day4/metrics.json`

---

# Project Structure

```text
computer-vision-edu/
│
├── week4/
│   ├── README.md
│   ├── __init__.py
│   │
│   ├── src/
│   │   ├── __init__.py
│   │   ├── my_icp.py
│   │   └── test_icp.py
│   │
│   ├── day1/
│   │   ├── README.md
│   │   ├── __init__.py
│   │   ├── day1_icp_tutorial.py
│   │   ├── day1_cifar10.py
│   │   └── results/
│   │
│   ├── day2/
│   │   ├── __init__.py
│   │   └── main.py
│   │
│   ├── day3/
│   │   ├── __init__.py
│   │   ├── day3_global_registration.py
│   │   ├── day3_cifar10.py
│   │   └── results/
│   │       └── day3/
│   │           ├── cifar_test_report.txt
│   │           ├── icp_method_comparison.csv
│   │           └── training_history.csv
│   │
│   ├── day4/
│   │   ├── __init__.py
│   │   ├── day4_data_download.py
│   │   ├── day4_phone_scans.py
│   │   ├── fix_pointcloud.py
│   │   └── data/                 # Downloaded separately
│   │       ├── scan1.ply
│   │       ├── scan2.ply
│   │       └── scan3.ply
│   │
│   └── day5/
│       ├── __init__.py
│       ├── register.py
│       └── results/
│
├── results/
│   └── day4/
│       └── metrics.json
│
└── README.md
```

**Note:** Large datasets and generated point clouds are not necessarily stored in Git. Download scripts are provided where applicable.

---

# Technologies

- Python
- Open3D
- NumPy
- SciPy
- Matplotlib
- PyTorch
- Torchvision
- CIFAR-10

---

# Key Takeaways

1. ICP is an iterative local optimization algorithm that requires a reasonable initial alignment.
2. Point-to-Point and Point-to-Plane ICP use different distance minimization strategies.
3. Correspondence distance thresholds directly influence registration fitness and RMSE.
4. Fitness and Inlier RMSE should be interpreted together.
5. Validation data is essential for monitoring generalization and identifying overfitting.
6. A separate test dataset provides an independent evaluation of the trained CNN.
7. RANSAC can provide a reliable initial transformation for challenging point cloud registration tasks.
8. Custom ICP implementations can achieve results comparable to Open3D on real scan registration tasks.

---