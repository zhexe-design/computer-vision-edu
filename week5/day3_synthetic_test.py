"""
WEEK 5 — DAY 3: SYNTHETIC ESSENTIAL MATRIX TEST

Tests Essential Matrix estimation and camera pose recovery
using synthetic 3D points with known camera motion.

Ground truth:
    Rotation: 15 degrees around Y-axis
    Translation: [-0.5, 0.0, 0.1]

Noise:
    0.0 px and 0.5 px

Expected:
    Rotation error < 1 degree (with 0.5 px noise)
"""

from pathlib import Path

import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 0
NUM_POINTS = 200
NOISE_LEVELS = [0.0, 0.5]

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "results"
    / "essential"
    / "synthetic"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(SEED)

K = np.array([
    [1000.0, 0.0, 640.0],
    [0.0, 1000.0, 360.0],
    [0.0, 0.0, 1.0]
])

R_TRUE = cv2.Rodrigues(
    np.array([0.0, np.radians(15.0), 0.0])
)[0]

T_TRUE = np.array([
    [-0.5],
    [0.0],
    [0.1]
])


# ============================================================
# GEOMETRY FUNCTIONS
# ============================================================

def project(X, K, R, t):
    """
    Project 3D points into image coordinates.

    X: Nx3 points in world coordinates
    K: Camera intrinsic matrix
    R: Camera rotation
    t: Camera translation
    """

    X_camera = (R @ X.T + t).T

    projected = (K @ X_camera.T).T

    return projected[:, :2] / projected[:, 2:3]


def rotation_error_deg(R_est, R_true):
    """Calculate angular rotation error in degrees."""

    relative_R = R_est.T @ R_true

    cos_angle = (
        np.trace(relative_R) - 1.0
    ) / 2.0

    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    return np.degrees(np.arccos(cos_angle))


def direction_error_deg(t_est, t_true):
    """Calculate angular difference between translation directions."""

    a = t_est.ravel()
    b = t_true.ravel()

    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)

    cos_angle = np.clip(a @ b, -1.0, 1.0)

    return np.degrees(np.arccos(cos_angle))


def estimate_pose(points1, points2, K):
    """Estimate Essential Matrix and recover relative pose."""

    E, mask_E = cv2.findEssentialMat(
        points1,
        points2,
        K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0
    )

    if E is None:
        raise RuntimeError("Essential Matrix estimation failed.")

    if E.shape[0] > 3:
        E = E[:3, :]

    _, R, t, mask_pose = cv2.recoverPose(
        E,
        points1,
        points2,
        K,
        mask=mask_E
    )

    return E, R, t, mask_E, mask_pose


# ============================================================
# SYNTHETIC SCENE
# ============================================================

def generate_scene():
    """Generate random 3D points in front of the first camera."""

    X = rng.uniform(
        low=[-1.0, -1.0, 4.0],
        high=[1.0, 1.0, 6.0],
        size=(NUM_POINTS, 3)
    )

    return X


# ============================================================
# TEST
# ============================================================

def run_test(noise_level):
    print("\n" + "=" * 60)
    print(f"SYNTHETIC TEST — NOISE {noise_level} PX")
    print("=" * 60)

    X = generate_scene()

    R1 = np.eye(3)
    T1 = np.zeros((3, 1))

    # Project into both cameras
    points1 = project(X, K, R1, T1)
    points2 = project(X, K, R_TRUE, T_TRUE)

    # Add image noise
    points1 += rng.normal(
        0, noise_level, points1.shape
    )

    points2 += rng.normal(
        0, noise_level, points2.shape
    )

    points1 = points1.astype(np.float64)
    points2 = points2.astype(np.float64)

    # Estimate Essential Matrix and pose
    E, R_est, t_est, mask_E, mask_pose = estimate_pose(
        points1, points2, K
    )

    # Calculate errors
    rot_error = rotation_error_deg(
        R_est, R_TRUE
    )

    trans_error = direction_error_deg(
        t_est, T_TRUE
    )

    inliers_E = int(mask_E.sum() / 255)
    inliers_pose = int(mask_pose.sum() / 255)

    estimated_angle = np.degrees(
        np.linalg.norm(cv2.Rodrigues(R_est)[0])
    )

    true_angle = np.degrees(
        np.linalg.norm(cv2.Rodrigues(R_TRUE)[0])
    )

    # Print results
    print(f"3D points:              {NUM_POINTS}")
    print(f"Essential inliers:      {inliers_E}")
    print(f"Pose inliers:           {inliers_pose}")

    print("\nGROUND TRUTH")
    print(f"Rotation angle:         {true_angle:.4f} deg")
    print(f"Translation:            {T_TRUE.ravel()}")

    print("\nESTIMATED POSE")
    print(f"Rotation angle:         {estimated_angle:.4f} deg")
    print(f"Translation direction:  {t_est.ravel()}")

    print("\nERROR")
    print(f"Rotation error:         {rot_error:.4f} deg")
    print(f"Translation error:      {trans_error:.4f} deg")

    print("\nEstimated E:")
    print(E)

    # Save results
    np.savez(
        OUTPUT_DIR / f"noise_{noise_level:.1f}.npz",
        E=E,
        R_est=R_est,
        t_est=t_est,
        R_true=R_TRUE,
        t_true=T_TRUE,
        rotation_error=rot_error,
        translation_error=trans_error,
        points1=points1,
        points2=points2
    )

    return rot_error, trans_error


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("WEEK 5 — DAY 3: ESSENTIAL MATRIX SYNTHETIC TEST")
    print("=" * 60)

    results = []

    for noise in NOISE_LEVELS:
        rotation_error, translation_error = run_test(noise)

        results.append({
            "noise": noise,
            "rotation": rotation_error,
            "translation": translation_error
        })

    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)

    print(
        f"{'Noise':<12}"
        f"{'Rotation error':<22}"
        f"{'Translation error':<22}"
    )

    for result in results:
        print(
            f"{result['noise']:<12.1f}"
            f"{result['rotation']:<22.4f}"
            f"{result['translation']:<22.4f}"
        )

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()