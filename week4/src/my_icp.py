"""
Custom ICP Implementation
Week 4 - Point Cloud Registration

Features:
1. Best-fit rigid transformation using SVD.
2. Reflection correction.
3. Custom Point-to-Point ICP algorithm.
4. KD-tree nearest-neighbor search.
5. RMSE convergence tracking.

Dependencies:
    numpy
    scipy
"""

import numpy as np
from scipy.spatial import cKDTree


# ============================================================
# 1. TRANSFORMATION UTILITIES
# ============================================================

def create_rotation_matrix(angle_degrees, axis="z"):
    """
    Create a 3D rotation matrix.

    Parameters
    ----------
    angle_degrees : float
        Rotation angle in degrees.
    axis : str
        Rotation axis: x, y or z.

    Returns
    -------
    np.ndarray
        3x3 rotation matrix.
    """

    angle = np.radians(angle_degrees)

    c = np.cos(angle)
    s = np.sin(angle)

    if axis == "x":
        return np.array([
            [1, 0, 0],
            [0, c, -s],
            [0, s, c]
        ], dtype=np.float64)

    elif axis == "y":
        return np.array([
            [c, 0, s],
            [0, 1, 0],
            [-s, 0, c]
        ], dtype=np.float64)

    elif axis == "z":
        return np.array([
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ], dtype=np.float64)

    raise ValueError("Axis must be x, y or z.")


def apply_transformation(points, R, t):
    """
    Apply rigid transformation to a point cloud.

    Convention:
        points_new = points @ R.T + t

    Parameters
    ----------
    points : np.ndarray
        Point cloud (N, 3).
    R : np.ndarray
        Rotation matrix (3, 3).
    t : np.ndarray
        Translation vector (3,).

    Returns
    -------
    np.ndarray
        Transformed point cloud.
    """

    points = np.asarray(points, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)

    if R.shape != (3, 3):
        raise ValueError("Rotation matrix must have shape (3, 3).")

    if t.shape != (3,):
        raise ValueError("Translation must have shape (3,).")

    return points @ R.T + t


# ============================================================
# 2. BEST-FIT TRANSFORMATION USING SVD
# ============================================================

def best_fit_transform(A, B):
    """
    Calculate optimal rigid transformation between
    two corresponding point sets using SVD.

    Finds R and t such that:

        B = A @ R.T + t

    Parameters
    ----------
    A : np.ndarray
        Source points (N, 3).
    B : np.ndarray
        Target points (N, 3).

    Returns
    -------
    R : np.ndarray
        Rotation matrix (3, 3).
    t : np.ndarray
        Translation vector (3,).
    """

    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)

    if A.ndim != 2 or A.shape[1] != 3:
        raise ValueError("A must have shape (N, 3).")

    if B.ndim != 2 or B.shape[1] != 3:
        raise ValueError("B must have shape (N, 3).")

    if A.shape != B.shape:
        raise ValueError("A and B must have identical shapes.")

    if len(A) < 3:
        raise ValueError("At least 3 corresponding points are required.")

    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(B)):
        raise ValueError("Point coordinates must be finite.")

    # Step 1: Calculate centroids
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)

    # Step 2: Center point clouds
    AA = A - centroid_A
    BB = B - centroid_B

    # Step 3: Covariance matrix
    H = AA.T @ BB

    # Step 4: Singular Value Decomposition
    U, S, Vt = np.linalg.svd(H)

    # Step 5: Calculate rotation
    R = Vt.T @ U.T

    # Step 6: Reflection correction
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Step 7: Calculate translation
    t = centroid_B - R @ centroid_A

    return R, t


# ============================================================
# 3. CUSTOM POINT-TO-POINT ICP
# ============================================================

def icp(
    source,
    target,
    max_iter=50,
    tol=1e-6,
    max_correspondence_distance=np.inf,
    verbose=True
):
    """
    Iterative Closest Point (Point-to-Point).

    Aligns source point cloud to target point cloud.

    Parameters
    ----------
    source : np.ndarray
        Source point cloud (N, 3).
    target : np.ndarray
        Target point cloud (M, 3).
    max_iter : int
        Maximum number of iterations.
    tol : float
        Convergence tolerance for RMSE improvement.
    max_correspondence_distance : float
        Maximum allowed nearest-neighbor distance.
    verbose : bool
        Print iteration information.

    Returns
    -------
    T : np.ndarray
        Final 4x4 transformation matrix.
    aligned : np.ndarray
        Transformed source point cloud.
    rmse_history : list
        RMSE at each iteration.
    """

    # --------------------------------------------------------
    # Input validation
    # --------------------------------------------------------

    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    if source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("Source must have shape (N, 3).")

    if target.ndim != 2 or target.shape[1] != 3:
        raise ValueError("Target must have shape (M, 3).")

    if len(source) < 3 or len(target) < 3:
        raise ValueError(
            "Point clouds must contain at least 3 points."
        )

    if not np.all(np.isfinite(source)):
        raise ValueError("Source contains non-finite coordinates.")

    if not np.all(np.isfinite(target)):
        raise ValueError("Target contains non-finite coordinates.")

    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")

    if tol < 0:
        raise ValueError("tol must be non-negative.")

    if max_correspondence_distance <= 0:
        raise ValueError(
            "max_correspondence_distance must be positive."
        )

    # --------------------------------------------------------
    # Initialization
    # --------------------------------------------------------

    aligned = source.copy()

    # Total transformation
    T = np.eye(4, dtype=np.float64)

    # Build KD-tree ONCE because target is static
    tree = cKDTree(target)

    rmse_history = []

    if verbose:
        print("\nStarting custom ICP...")

    # --------------------------------------------------------
    # ICP ITERATIONS
    # --------------------------------------------------------

    for iteration in range(max_iter):

        # Step 1: Find nearest neighbors
        distances, indices = tree.query(
            aligned,
            k=1
        )

        # Step 2: Filter correspondences
        mask = distances < max_correspondence_distance

        if np.count_nonzero(mask) < 3:
            raise RuntimeError(
                "Not enough valid correspondences."
            )

        matched_source = aligned[mask]
        matched_target = target[indices[mask]]

        # Step 3: Estimate incremental transformation
        R, t = best_fit_transform(
            matched_source,
            matched_target
        )

        # Step 4: Apply transformation
        aligned = apply_transformation(
            aligned,
            R,
            t
        )

        # Step 5: Update total transformation
        delta_T = np.eye(4, dtype=np.float64)

        delta_T[:3, :3] = R
        delta_T[:3, 3] = t

        T = delta_T @ T

        # Step 6: Calculate RMSE after alignment
        new_distances, _ = tree.query(
            aligned,
            k=1
        )

        valid_distances = new_distances[
            new_distances < max_correspondence_distance
        ]

        if len(valid_distances) < 3:
            raise RuntimeError(
                "Not enough valid correspondences after alignment."
            )

        rmse = np.sqrt(
            np.mean(valid_distances ** 2)
        )

        rmse_history.append(rmse)

        if verbose:
            print(
                f"Iteration {iteration + 1:02d} | "
                f"RMSE: {rmse:.8f} | "
                f"Inliers: {len(valid_distances)}"
            )

        # Step 7: Check convergence
        if len(rmse_history) > 1:

            improvement = abs(
                rmse_history[-2] - rmse_history[-1]
            )

            if improvement < tol:

                if verbose:
                    print(
                        f"\nConverged after "
                        f"{iteration + 1} iterations."
                    )

                break

    if verbose:
        print("\nICP finished.")

    return T, aligned, rmse_history