# Week 4 — Point Cloud Registration (ICP)

Week 4 extends the 3D point-cloud workflow from Week 3 (preprocessing) to **rigid registration**: aligning a source point cloud with a target.

The project combines coarse global alignment, local ICP refinement, custom algorithm implementation, and quantitative evaluation. It explores different registration strategies using Open3D, NumPy, and SciPy, with additional experiments on registration accuracy, convergence, and computational efficiency.

A separate optional CIFAR-10 exercise revisits Convolutional Neural Networks (CNNs) using PyTorch.

**Stack:** Python, Open3D, NumPy, SciPy, Matplotlib, ImageIO, PyTorch  
**Core pipeline:** preprocessing → FPFH + RANSAC → ICP refinement → fitness / inlier RMSE evaluation

---

## Prerequisites: Week 3

Week 3 introduced point-cloud preprocessing techniques:

- Voxel downsampling.
- Statistical outlier removal.
- Radius outlier removal.
- Normal estimation.
- Region of Interest (ROI) cropping.

These operations prepare point clouds for registration by reducing noise, removing unwanted points, and controlling computational cost.

[Week 3 — Point Cloud Preprocessing](../week3_pointclouds/README.md)

---

# Learning Objectives

- Understand the mathematical foundations of rigid point-cloud registration.
- Implement the Iterative Closest Point (ICP) algorithm.
- Understand nearest-neighbor correspondence search using KD-trees.
- Estimate rigid transformations using Singular Value Decomposition (SVD).
- Compare Point-to-Point and Point-to-Plane ICP.
- Understand the role of surface normals in registration.
- Perform global registration using FPFH features and RANSAC.
- Evaluate registration using Fitness and Inlier RMSE.
- Investigate rotation robustness and ICP convergence.
- Analyze the influence of voxel size on registration speed and accuracy.
- Register real-world point cloud datasets.
- Build a reusable custom ICP module.
- Develop a complete registration pipeline with visualization and quantitative evaluation.

---

# Registration Pipeline

The project follows a coarse-to-fine registration strategy.

1. **Load** source and target point clouds (PLY/PCD; meshes can be sampled into point clouds).
2. **Preprocess** the clouds: remove invalid points and outliers, then downsample with voxels.
3. **Estimate normals** for feature computation and Point-to-Plane ICP.
4. **Find a coarse alignment** with FPFH features and RANSAC.
5. **Refine the pose** with Point-to-Point ICP, Point-to-Plane ICP, or the custom NumPy/SciPy implementation.
6. **Evaluate and export** the alignment, merged cloud, visualizations, and metrics.

```text
Source ──► Preprocessing ──► FPFH + RANSAC ──► ICP Refinement ──► Aligned Cloud
Target ──► Preprocessing ─────────┘                    │
                                                       ├──► Metrics
                                                       ├──► Visualizations
                                                       └──► Merged Cloud
```

ICP is a local optimization method. If the initial pose is too far from the correct alignment, ICP may converge to a poor local solution.

Global registration provides a coarse starting transformation, which is subsequently refined by ICP.

---

# Week 4 Overview

| Day | Topic | Main Deliverables |
|---|---|---|
| Day 1 | ICP fundamentals and CNN training | Open3D ICP experiments, threshold analysis, CIFAR-10 CNN |
| Day 2 | Custom ICP implementation | NumPy/SciPy ICP, KD-tree correspondence search, SVD transformation estimation |
| Day 3 | Global registration and experiments | FPFH, RANSAC, rotation robustness, method comparison, voxel experiments |
| Day 4 | Scan registration | Registration of three point clouds, Open3D vs Custom ICP, metrics and visualizations |
| Day 5 | Full registration pipeline | Point-to-Point, Point-to-Plane, Custom ICP, optional global initialization and GIF |

---

# Day 1 — ICP Fundamentals and CNN Training

Day 1 introduces ICP registration using Open3D and provides an optional CNN training exercise using CIFAR-10.

## ICP Experiments

The experiments use the Open3D demonstration dataset:

`DemoICPPointClouds`

Two registration methods are evaluated:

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

### Experimental Parameters

Maximum ICP iterations: `200`

Correspondence distance thresholds:

| Threshold | Description |
|---|---|
| 0.01 | Very restrictive correspondence distance |
| 0.02 | Restrictive correspondence distance |
| 0.05 | Moderate correspondence distance |
| 0.10 | More permissive correspondence distance |

### Evaluation Metrics

**Fitness**

Measures the proportion of source points that have valid correspondences within the specified distance threshold.

Higher values generally indicate greater overlap.

**Inlier RMSE**

Measures the root mean square distance between accepted correspondences.

Lower values indicate smaller registration errors.

### Day 1 Results

The following visualizations are generated:

- `day1_fitness.png` — Fitness comparison across different thresholds.
- `day1_rmse.png` — Inlier RMSE comparison across different thresholds.

Registration results are saved as PLY point clouds.

The threshold-based numerical results are not included here because the corresponding values have not yet been verified.

## Optional CNN — CIFAR-10

A separate image-classification exercise revisits CNN training using PyTorch.

The dataset contains 60,000 color images divided into 10 classes.

| Dataset | Images | Purpose |
|---|---:|---|
| Training | 45,000 | Model optimization |
| Validation | 5,000 | Monitoring generalization |
| Testing | 10,000 | Final model evaluation |

The training dataset is split reproducibly using random seed `42`.

The CNN architecture contains three convolutional blocks with 64, 128, and 256 filters.

Training includes:

- Batch Normalization.
- ReLU activation.
- Max Pooling.
- Dropout.
- Adam optimizer.
- CosineAnnealingLR scheduler.
- CrossEntropyLoss.
- Random cropping and horizontal flipping.

The pipeline tracks training loss, training accuracy, validation loss, and validation accuracy.

The best model checkpoint is selected based on validation accuracy.

---

# Day 2 — Custom ICP Implementation

Day 2 focuses on implementing the Point-to-Point ICP algorithm from scratch using NumPy and SciPy.

The goal is to understand the internal mechanics of registration rather than relying exclusively on Open3D.

## Main Components

### 1. Nearest-Neighbor Correspondence Search

A KD-tree is used to find the closest target point for each source point.

SciPy's `cKDTree` provides an efficient nearest-neighbor search implementation.

### 2. Rigid Transformation Estimation

The optimal rigid transformation is estimated using Singular Value Decomposition (SVD).

The algorithm calculates:

- Source and target centroids.
- Centered point coordinates.
- Cross-covariance matrix.
- SVD decomposition.
- Rotation matrix.
- Translation vector.

### 3. Reflection Correction

The determinant of the estimated rotation matrix is checked.

If the transformation contains a reflection, the SVD solution is corrected to ensure a proper rotation matrix.

A valid rotation must satisfy:

- Orthogonality: `R.T @ R = I`
- Determinant: `det(R) = +1`

### 4. Iterative Optimization

The ICP loop repeatedly:

1. Finds nearest-neighbor correspondences.
2. Estimates the best rigid transformation.
3. Updates the source point cloud.
4. Calculates registration error.
5. Checks convergence.

The process terminates when the maximum iteration count is reached or the change in error falls below the convergence tolerance.

## Shared ICP Module

The reusable implementation is stored in:

```text
week4/src/my_icp.py
```

It contains:

- `create_rotation_matrix()`
- `apply_transformation()`
- `best_fit_transform()`
- `icp()`

Day 2 imports these functions from the shared module rather than maintaining duplicated ICP implementations.

This module is also available to the later registration experiments.

## Validation

The custom implementation is tested using synthetic point clouds with known transformations.

Synthetic tests help verify:

- Rotation estimation.
- Translation estimation.
- SVD correctness.
- Reflection correction.
- ICP convergence.

Near-zero synthetic registration error validates the controlled test case but does not establish equivalent performance on partial or noisy real-world scans.

---

# Day 3 — Global Registration and Experiments

Day 3 investigates global registration and compares different ICP strategies.

The main objective is to understand how initial alignment, rotation, and point-cloud resolution influence registration performance.

## 1. Global Registration

Global registration provides an initial transformation without requiring the source and target point clouds to be approximately aligned.

The workflow uses:

- Voxel downsampling.
- Normal estimation.
- FPFH feature extraction.
- RANSAC-based feature matching.
- Local ICP refinement.

FPFH (Fast Point Feature Histograms) describes local geometric characteristics around points.

RANSAC identifies geometrically consistent feature correspondences and estimates a coarse transformation.

## 2. Rotation Robustness

The experiments investigate how different initial rotations affect ICP convergence.

The comparison includes:

- ICP with an initial transformation.
- ICP with global registration initialization.

The objective is to demonstrate why local optimization can fail when the initial alignment is too far from the correct solution.

Expected output:

- `rotation_robustness.csv`
- `rotation_success.png`

## 3. ICP Method Comparison

Open3D Point-to-Point and Point-to-Plane ICP are compared using convergence and RMSE measurements.

Recorded results:

| Method | Iterations | Initial RMSE | Final RMSE |
|---|---:|---:|---:|
| Open3D Point-to-Point | 13 | 0.002435 | ~1.4e-16 |
| Open3D Point-to-Plane | 4 | 0.000781 | ~3.7e-17 |

### Observations

- Point-to-Plane converged in fewer iterations.
- Both methods achieved extremely small final RMSE values.
- Point-to-Plane started with a lower initial RMSE.

These results demonstrate the influence of different ICP optimization objectives on convergence.

Output:

- `icp_method_comparison.csv`
- `icp_rmse_comparison.png`

**Source:** `week4/day3/results/day3/icp_method_comparison.csv`

## 4. Voxel Size Experiment

The experiment investigates the relationship between voxel size, registration speed, and accuracy.

Voxel downsampling reduces the number of points and computational cost.

However, aggressive downsampling can remove geometric details required for accurate registration.

Expected output:

- `voxel_experiment.csv`
- `voxel_speed_accuracy.png`

## 5. Optional CIFAR-10 CNN Experiment

Day 3 also contains a separate CIFAR-10 training experiment.

Recorded results:

| Metric | Result |
|---|---:|
| Training Epochs | 50 |
| Best Validation Accuracy | 93.00% |
| Reloaded Model Test Accuracy | 92.01% |
| Training Time | 5,970 s |
| Target Accuracy | ≥70% |
| Target Achieved | YES |

The final test accuracy was measured after reloading the saved model checkpoint.

The model exceeded the initial 70% target by 22.01 percentage points.

**Source:** `week4/day3/results/day3/cifar_test_report.txt`

The exact best epoch and final test loss have not been verified and are therefore not included.

---

# Day 4 — Real-World Scan Registration

Day 4 applies registration techniques to three point cloud scans.

The experiments compare Open3D registration with the custom ICP implementation.

The tested files are:

- `scan1.ply`
- `scan2.ply`
- `scan3.ply`

These are the point-cloud files used in the experiments. They should not be described as newly captured smartphone scans unless their provenance has been verified.

## 1. Dataset Preparation

The point cloud data is prepared using:

```text
week4/day4/day4_data_download.py
```

The download script creates the local data directory:

```text
week4/day4/data/
```

Large PLY files are stored locally and are not required to be committed to Git.

## 2. Registration Methods

Two approaches are compared:

- Open3D Point-to-Plane ICP.
- Custom Point-to-Point ICP.

The registration workflow uses an initial global alignment followed by local refinement.

## 3. Scan Registration Results

Recorded experimental results:

| Scan Pair | Method | Fitness | Inlier RMSE |
|---|---|---:|---:|
| scan1 → scan2 | Open3D | 0.6658 | 0.022309 |
| scan1 → scan2 | Custom ICP | 0.6665 | 0.022146 |
| scan2 → scan3 | Open3D | 0.8020 | 0.022053 |
| scan2 → scan3 | Custom ICP | 0.8123 | 0.022970 |

### Registration Pipeline — scan1 → scan2

The following table shows the intermediate stages of the registration pipeline.

| Stage | Fitness | Inlier RMSE |
|---|---:|---:|
| Before Registration | 0.1823 | 0.053558 |
| After RANSAC | 0.6710 | 0.029001 |
| RANSAC + Open3D Point-to-Plane | 0.6658 | 0.022310 |
| RANSAC + Custom Point-to-Point | 0.6665 | 0.022147 |

### Results Analysis

- RANSAC significantly improved the initial alignment.
- Both ICP implementations reduced the registration error.
- Custom ICP achieved slightly higher fitness and lower RMSE for scan1 → scan2.
- For scan2 → scan3, Custom ICP achieved higher fitness but slightly higher RMSE than Open3D.

The results demonstrate that the best registration method depends on the input point clouds and evaluation metrics.

Fitness and RMSE must be interpreted together.

## 4. Visual Results

The following visualizations are generated by the Day 4 registration script:

- [Before Registration](../results/day4/before.png)
- [After Registration](../results/day4/after.png)
- [Registration Metrics](../results/day4/metrics.json)

The visualizations and metrics are saved in the repository-level `results/day4/` directory.

---

# Day 5 — Full Registration Pipeline

Day 5 combines the registration techniques developed throughout the week into a reusable command-line pipeline.

The script supports multiple registration methods, optional global initialization, and visualization export.

Main script:

```text
week4/day5/register.py
```

## Supported Registration Methods

| Method | Description |
|---|---|
| `p2p` | Open3D Point-to-Point ICP |
| `p2l` | Open3D Point-to-Plane ICP |
| `my_icp` | Custom Point-to-Point ICP |

## Pipeline

1. Load source and target point clouds.
2. Preprocess the input data.
3. Estimate an initial transformation using global registration when enabled.
4. Refine alignment using the selected ICP method.
5. Calculate registration metrics.
6. Export aligned and merged point clouds.
7. Generate a registration animation when requested.

## Command-Line Options

| Argument | Description |
|---|---|
| `--source` | Source point cloud path |
| `--target` | Target point cloud path |
| `--method` | Registration method |
| `--no-global` | Skip global RANSAC initialization |
| `--make-gif` | Generate registration animation |
| `--max-iterations` | Set maximum ICP iterations |

## Expected Outputs

Depending on the selected options, the pipeline can generate:

- `metrics.json`
- `aligned_source.ply`
- `merged.ply`
- `icp_demo.gif`

The actual output filenames and locations depend on the implementation and execution options.

No Day 5 numerical results are hard-coded here. They should be added after running the pipeline and verifying its metrics.

---

# Results Summary

The following table summarizes the verified results available from the Week 4 experiments.

| Experiment | Main Result | Status |
|---|---|---|
| Day 1 — ICP thresholds | Numerical table not yet verified | Pending |
| Day 2 — Custom ICP | Synthetic transformation validation | Implemented |
| Day 3 — ICP comparison | Point-to-Point: 13 iterations; Point-to-Plane: 4 | Recorded |
| Day 3 — CIFAR-10 | 92.01% reloaded model test accuracy | Recorded |
| Day 3 — Rotation robustness | Experiment outputs generated by script | Experimental |
| Day 3 — Voxel size | Speed/accuracy experiment | Experimental |
| Day 4 — scan1 → scan2 | Custom ICP: 0.6665 fitness, 0.022146 RMSE | Recorded |
| Day 4 — scan2 → scan3 | Custom ICP: 0.8123 fitness, 0.022970 RMSE | Recorded |
| Day 5 — Full pipeline | Final evaluation and visualizations | Pending |

---

# What Was Built

- A complete point-cloud registration workflow combining preprocessing, global initialization, and local refinement.
- Open3D Point-to-Point and Point-to-Plane ICP baselines.
- A custom Point-to-Point ICP implementation using NumPy and SciPy.
- Reusable rigid transformation estimation using SVD.
- KD-tree-based nearest-neighbor correspondence search.
- Reflection correction for valid rotation matrices.
- Global registration using FPFH features and RANSAC.
- Experiments covering rotation robustness, ICP method behaviour, and voxel-size trade-offs.
- Real scan-pair comparisons using Fitness and Inlier RMSE.
- Export of aligned point clouds, metrics, and visual results.
- An optional CIFAR-10 CNN training and evaluation pipeline.

---

# How to Run

All commands should be executed from the **repository root** (`computer-vision-edu/`).

The scripts use relative paths and should not require machine-specific absolute paths.

## 1. Install Dependencies

Install the registration dependencies:

```bash
pip install open3d numpy scipy matplotlib imageio
```

For the optional CNN experiment:

```bash
pip install torch torchvision
```

Complete installation:

```bash
pip install open3d numpy scipy matplotlib imageio torch torchvision
```

**Note:** PyTorch installation may depend on the operating system and hardware configuration. CPU execution is supported.

## 2. Day 1 — ICP Tutorial

```powershell
python week4/day1/day1_icp_tutorial.py
```

Optional CIFAR-10 training:

```powershell
python week4/day1/day1_cifar10.py
```

Open3D downloads its demonstration dataset automatically when required.

Torchvision downloads CIFAR-10 automatically when it is not already available locally.

## 3. Day 2 — Custom ICP

```powershell
python week4/day2/main.py
```

The script imports the reusable implementation from:

```text
week4/src/my_icp.py
```

The import is configured using the Week 4 directory relative to `__file__`, allowing execution from the repository root.

To verify the shared module independently:

```powershell
python -c "from week4.src.my_icp import icp, best_fit_transform; print('ICP import successful')"
```

## 4. Day 3 — Global Registration Experiments

```powershell
python week4/day3/day3_global_registration.py
```

Optional CIFAR-10 experiment:

```powershell
python week4/day3/day3_cifar10.py
```

Experiment results are stored under:

```text
week4/day3/results/day3/
```

## 5. Day 4 — Download Scan Data

Before running the registration script, download the required point clouds:

```powershell
python week4/day4/day4_data_download.py
```

Expected data directory:

```text
week4/day4/data/
```

Expected files:

```text
scan1.ply
scan2.ply
scan3.ply
```

Large point cloud datasets are not stored in Git and must be downloaded separately.

### Register Two Scans

```powershell
python week4/day4/day4_phone_scans.py --source week4/day4/data/scan1.ply --target week4/day4/data/scan2.ply
```

The script requires explicit source and target arguments.

Results are saved under the repository-level:

```text
results/day4/
```

## 6. Day 5 — Full Registration Pipeline

Example using Point-to-Plane ICP:

```powershell
python week4/day5/register.py --source week4/day4/data/scan1.ply --target week4/day4/data/scan2.ply --method p2l --make-gif
```

Example using the custom ICP implementation:

```powershell
python week4/day5/register.py --source week4/day4/data/scan1.ply --target week4/day4/data/scan2.ply --method my_icp --no-global
```

Supported methods:

- `p2p`
- `p2l`
- `my_icp`

Use `--no-global` to skip coarse RANSAC initialization.

Use `--make-gif` to generate a registration animation.

Check the script's help output for available options:

```powershell
python week4/day5/register.py --help
```

---

# Project Structure

The following structure represents the Week 4 project organization, including the shared ICP module and the five daily experiments.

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
│   │           ├── rotation_robustness.csv
│   │           ├── voxel_experiment.csv
│   │           └── *.png
│   │
│   ├── day4/
│   │   ├── __init__.py
│   │   ├── day4_data_download.py
│   │   ├── day4_phone_scans.py
│   │   ├── fix_pointcloud.py
│   │   └── data/                  # Downloaded separately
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
│       ├── before.png
│       ├── after.png
│       └── metrics.json
│
└── README.md
```

**Note:** The tree describes the expected project organization. Optional files and generated outputs should only be listed as actual deliverables after confirming that they exist.

Large datasets, generated point clouds, and model checkpoints should generally be stored locally rather than committed to Git.

---

# Design Choices

| Choice | Reason |
|---|---|
| FPFH + RANSAC before ICP | Provides a coarse pose when the initial alignment is poor. |
| Point-to-Plane ICP | Can converge efficiently on surfaces when normals are reliable. |
| Point-to-Point ICP | Provides a straightforward registration baseline without requiring normals. |
| Voxel downsampling | Reduces computational cost and controls preprocessing scale. |
| KD-tree correspondence search | Provides efficient nearest-neighbor lookup. |
| SVD transformation estimation | Calculates the optimal rigid transformation for corresponding points. |
| Shared custom ICP module | Avoids duplicated implementations and makes the algorithm reusable. |
| Fitness + Inlier RMSE | Gives a more useful view of alignment quality than either metric alone. |
| Separate validation dataset | Helps monitor CNN generalization and detect overfitting. |

---

# Limitations

- The registration workflow performs rigid registration; it does not model non-rigid or deformable motion.
- Registration quality depends on overlap, noise, point density, scale, and correspondence distance thresholds.
- ICP is sensitive to initialization and can converge to a local minimum.
- Global registration can fail when feature correspondences are insufficient or ambiguous.
- The custom ICP implementation is Point-to-Point; Point-to-Plane refinement is provided by Open3D.
- Results from one scan pair should not be generalized to other datasets without retuning and evaluation.
- Synthetic tests validate controlled cases but do not replace evaluation on partial, noisy real-world scans.
- Large source datasets and model checkpoints should be downloaded or generated locally rather than committed to Git.
- CIFAR-10 is an optional image-classification exercise and is independent of the 3D registration pipeline.

---

# Optional: CIFAR-10 CNN

The Week 4 project also includes a separate image-classification exercise using PyTorch.

The experiment trains a CNN on CIFAR-10 and evaluates generalization using separate training, validation, and test datasets.

Recorded results from the Day 3 experiment:

| Metric | Result |
|---|---:|
| Best Validation Accuracy | 93.00% |
| Reloaded Model Test Accuracy | 92.01% |
| Training Epochs | 50 |
| Training Time | 5,970 s |
| Target Accuracy | ≥70% |

The experiment successfully exceeded the target accuracy.

The dataset is downloaded through Torchvision rather than committed to Git.

---

# Next Steps

- Extend pairwise registration to multiple fragments using a pose graph.
- Evaluate against known ground-truth transformations where available.
- Investigate robust correspondence rejection and alternative registration metrics.
- Test custom ICP on additional partial and noisy point clouds.
- Compare registration performance across different voxel sizes and initialization strategies.
- Feed point clouds produced by the Week 3 preprocessing workflow directly into the Week 4 registration pipeline.
- Complete Day 5 experiments and document their actual metrics and visual outputs.