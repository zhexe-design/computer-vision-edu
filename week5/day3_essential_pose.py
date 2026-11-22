"""
WEEK 5 — DAY 3: ESSENTIAL MATRIX AND CAMERA POSE

Estimates relative camera pose from Pair A.

Outputs:
    Essential Matrix E
    Rotation Matrix R
    Translation direction t
    Rotation angle
    Camera center
    E = K.T @ F @ K verification

Input:
    Matched keypoints from Day 1
    Fundamental Matrix from Day 2
    Camera intrinsics from Week 2
"""

from pathlib import Path

import cv2
import numpy as np


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

MATCHES_DIR = RESULTS_DIR / "matches"
FUNDAMENTAL_DIR = RESULTS_DIR / "fundamental"

OUTPUT_DIR = RESULTS_DIR / "essential" / "pair_A"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

PAIR_NAME = "A"

CALIBRATION_FILE = DATA_DIR / "calib.yaml"

# These are default candidates.
# Adjust them to match the actual filenames produced by Day 1 and Day 2.
MATCH_FILE = MATCHES_DIR / "pair_A_matches.npz"
F_FILE = FUNDAMENTAL_DIR / "pair_A_F.npy"

RANSAC_THRESHOLD = 1.0


# ============================================================
# LOAD CALIBRATION
# ============================================================

def load_calibration(path):
    """Load camera matrix from OpenCV YAML calibration file."""

    if not path.exists():
        raise FileNotFoundError(
            f"Calibration file not found: {path}"
        )

    fs = cv2.FileStorage(
        str(path),
        cv2.FILE_STORAGE_READ
    )

    if not fs.isOpened():
        raise RuntimeError(
            f"Cannot open calibration file: {path}"
        )

    K = None

    for key in ("camera_matrix", "K", "cameraMatrix", "mtx"):
        node = fs.getNode(key)

        if not node.empty():
            K = node.mat()
            if K is not None:
                break

    fs.release()

    if K is None:
        raise RuntimeError(
            "Camera matrix not found in calibration YAML."
        )

    return K.astype(np.float64)


# ============================================================
# LOAD MATCHES
# ============================================================

def load_matches(path):
    """Load matched point coordinates from NPZ."""

    if not path.exists():
        raise FileNotFoundError(
            f"Match file not found: {path}\n"
            "Check the output filename from Day 1."
        )

    data = np.load(path)

    possible_keys = [
        ("pts1", "pts2"),
        ("points1", "points2"),
        ("src_pts", "dst_pts"),
        ("keypoints1", "keypoints2")
    ]

    for key1, key2 in possible_keys:
        if key1 in data and key2 in data:
            pts1 = data[key1]
            pts2 = data[key2]
            return (
                np.asarray(pts1, dtype=np.float64).reshape(-1, 2),
                np.asarray(pts2, dtype=np.float64).reshape(-1, 2)
            )

    raise KeyError(
        f"Cannot find matched point arrays in {path}. "
        f"Available keys: {list(data.keys())}"
    )


# ============================================================
# LOAD FUNDAMENTAL MATRIX
# ============================================================

def load_fundamental(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Fundamental Matrix not found: {path}\n"
            "Check the output filename from Day 2."
        )

    F = np.load(path)

    if F.shape != (3, 3):
        raise ValueError(
            f"Expected F shape (3, 3), got {F.shape}"
        )

    return F.astype(np.float64)


# ============================================================
# MATRIX NORMALIZATION
# ============================================================

def normalize_matrix(M):
    """Normalize matrix for scale-independent comparison."""

    norm = np.linalg.norm(M)

    if norm < 1e-12:
        raise ValueError("Cannot normalize a zero matrix.")

    return M / norm


def matrix_difference(M1, M2):
    """
    Compare matrices up to an arbitrary scale and sign.
    """

    A = normalize_matrix(M1)
    B = normalize_matrix(M2)

    return min(
        np.linalg.norm(A - B),
        np.linalg.norm(A + B)
    )


# ============================================================
# POSE FUNCTIONS
# ============================================================

def rotation_angle_deg(R):
    """Calculate the magnitude of camera rotation."""

    rvec = cv2.Rodrigues(R)[0]

    return np.degrees(
        np.linalg.norm(rvec)
    )


def camera_center(R, t):
    """
    Convert world-to-camera translation into camera center.

    C = -R.T @ t
    """

    return -R.T @ t


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("WEEK 5 — DAY 3: ESSENTIAL MATRIX AND CAMERA POSE")
    print("=" * 65)

    # --------------------------------------------------------
    # Load inputs
    # --------------------------------------------------------

    print("\n[1] Loading calibration...")

    K = load_calibration(CALIBRATION_FILE)

    print("Camera matrix K:")
    print(K)

    print("\n[2] Loading matched keypoints...")

    pts1, pts2 = load_matches(MATCH_FILE)

    print(f"Matched points: {len(pts1)}")

    if len(pts1) < 5:
        raise RuntimeError(
            "At least 5 correspondences are required."
        )

    print("\n[3] Loading Fundamental Matrix...")

    F = load_fundamental(F_FILE)

    print("Fundamental Matrix F:")
    print(F)

    # --------------------------------------------------------
    # Essential Matrix from Fundamental Matrix
    # --------------------------------------------------------

    print("\n[4] Computing E from F...")

    E_from_F = K.T @ F @ K

    # Enforce rank-2 essential matrix constraint.
    U, S, Vt = np.linalg.svd(E_from_F)

    mean_singular = (S[0] + S[1]) / 2.0

    E_from_F = (
        U @ np.diag([
            mean_singular,
            mean_singular,
            0.0
        ]) @ Vt
    )

    print("E from F:")
    print(E_from_F)

    # --------------------------------------------------------
    # Essential Matrix directly from correspondences
    # --------------------------------------------------------

    print("\n[5] Estimating E directly from correspondences...")

    E, mask_E = cv2.findEssentialMat(
        pts1,
        pts2,
        K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=RANSAC_THRESHOLD
    )

    if E is None:
        raise RuntimeError(
            "Essential Matrix estimation failed."
        )

    # OpenCV may return multiple candidate 3x3 matrices.
    if E.shape[0] > 3:
        print(
            "Multiple Essential Matrix candidates detected. "
            "Using the first candidate."
        )
        E = E[:3, :]

    print("Essential Matrix E:")
    print(E)

    # --------------------------------------------------------
    # Recover camera pose
    # --------------------------------------------------------

    print("\n[6] Recovering camera pose...")

    inlier_count = int(mask_E.sum() / 255)

    _, R, t, mask_pose = cv2.recoverPose(
        E,
        pts1,
        pts2,
        K,
        mask=mask_E
    )

    pose_inliers = int(mask_pose.sum() / 255)

    # --------------------------------------------------------
    # Calculate camera parameters
    # --------------------------------------------------------

    angle = rotation_angle_deg(R)

    C = camera_center(R, t)

    # --------------------------------------------------------
    # Compare E matrices
    # --------------------------------------------------------

    print("\n[7] Comparing E matrices...")

    difference = matrix_difference(
        E,
        E_from_F
    )

    print(
        f"Normalized matrix difference: {difference:.6f}"
    )

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("CAMERA POSE RESULTS")
    print("=" * 65)

    print(f"Input correspondences: {len(pts1)}")
    print(f"Essential inliers:     {inlier_count}")
    print(f"Pose inliers:          {pose_inliers}")

    print("\nRotation matrix R:")
    print(R)

    print("\nTranslation direction t:")
    print(t.ravel())

    print(f"\nRotation angle: {angle:.4f} degrees")

    print("\nSecond camera center:")
    print(C.ravel())

    print("\nIMPORTANT:")
    print("Translation is known only up to scale.")
    print("Its magnitude does NOT represent real distance.")

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    np.savez(
        OUTPUT_DIR / "pair_A_pose.npz",
        K=K,
        F=F,
        E=E,
        E_from_F=E_from_F,
        R=R,
        t=t,
        camera_center=C,
        rotation_angle=angle,
        essential_inliers=inlier_count,
        pose_inliers=pose_inliers,
        points1=pts1,
        points2=pts2
    )

    np.savetxt(
        OUTPUT_DIR / "rotation_matrix.txt",
        R,
        fmt="%.8f"
    )

    np.savetxt(
        OUTPUT_DIR / "essential_matrix.txt",
        E,
        fmt="%.8f"
    )

    np.savetxt(
        OUTPUT_DIR / "translation_direction.txt",
        t,
        fmt="%.8f"
    )

    print(f"\nResults saved to: {OUTPUT_DIR}")

    print("\nDAY 3 POSE ESTIMATION COMPLETED")


if __name__ == "__main__":
    main()