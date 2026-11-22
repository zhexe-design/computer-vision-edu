"""
WEEK 5 — DAY 4: TRIANGULATION AND 3D RECONSTRUCTION

Reconstructs a sparse colored 3D point cloud from two images.

Pipeline:
    1. Load camera calibration and estimated pose.
    2. Load matched keypoints from Day 3.
    3. Recover valid pose inliers.
    4. Build projection matrices.
    5. Triangulate 3D points using OpenCV.
    6. Filter by positive depth and reprojection error.
    7. Assign RGB colors from the first undistorted image.
    8. Apply Statistical Outlier Removal.
    9. Visualize the point cloud and both cameras.
    10. Save three visualization views.

Dependencies:
    opencv-python
    numpy
    open3d
    Pillow

Run from repository root:
    python week5/day4_triangulation.py
"""

from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

PAIR_DIR = DATA_DIR / "pairs" / "A"

POSE_FILE = (
    RESULTS_DIR
    / "essential"
    / "pair_A"
    / "pair_A_pose.npz"
)

CALIBRATION_FILE = DATA_DIR / "calib.yaml"

IMAGE1_PATH = PAIR_DIR / "image1.jpg"
IMAGE2_PATH = PAIR_DIR / "image2.jpg"

OUTPUT_DIR = RESULTS_DIR / "clouds"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Filtering parameters
# ------------------------------------------------------------

MAX_REPROJECTION_ERROR = 2.0

# Week 3 Statistical Outlier Removal
NB_NEIGHBORS = 20
STD_RATIO = 2.0

# Camera visualization
CAMERA_SCALE = 0.3

# Set True if Day 1 feature coordinates were calculated
# on undistorted images.
POINTS_ARE_UNDISTORTED = True


# ============================================================
# UTILITIES
# ============================================================

def print_section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def validate_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )


# ============================================================
# LOAD CALIBRATION
# ============================================================

def load_calibration(path):
    """
    Load camera intrinsics and distortion coefficients
    from OpenCV YAML.
    """

    validate_file(path)

    fs = cv2.FileStorage(
        str(path),
        cv2.FILE_STORAGE_READ
    )

    if not fs.isOpened():
        raise RuntimeError(
            f"Cannot open calibration file: {path}"
        )

    K = None
    dist = None

    for key in (
        "camera_matrix",
        "K",
        "cameraMatrix",
        "mtx"
    ):
        node = fs.getNode(key)

        if not node.empty():
            K = node.mat()

            if K is not None:
                break

    for key in (
        "dist_coeffs",
        "distortion_coefficients",
        "dist",
        "distCoeffs"
    ):
        node = fs.getNode(key)

        if not node.empty():
            dist = node.mat()

            if dist is not None:
                break

    fs.release()

    if K is None:
        raise RuntimeError(
            "Camera matrix not found in calibration YAML."
        )

    if dist is None:
        raise RuntimeError(
            "Distortion coefficients not found in calibration YAML."
        )

    return (
        K.astype(np.float64),
        dist.astype(np.float64)
    )


# ============================================================
# LOAD DAY 3 RESULTS
# ============================================================

def load_pose(path):
    """
    Load Essential Matrix, camera pose and matched points
    from Day 3.
    """

    validate_file(path)

    data = np.load(path)

    required = [
        "K",
        "E",
        "R",
        "t"
    ]

    for key in required:
        if key not in data:
            raise KeyError(
                f"Missing '{key}' in pose file."
            )

    K = data["K"].astype(np.float64)
    E = data["E"].astype(np.float64)

    R = data["R"].astype(np.float64)
    t = data["t"].astype(np.float64).reshape(3, 1)

    # Previous Day 3 script saves these as points1/points2.
    if "points1" in data and "points2" in data:
        pts1 = data["points1"]
        pts2 = data["points2"]

    elif "pts1" in data and "pts2" in data:
        pts1 = data["pts1"]
        pts2 = data["pts2"]

    else:
        raise KeyError(
            "Matched points not found in Day 3 results."
        )

    pts1 = np.asarray(
        pts1, dtype=np.float64
    ).reshape(-1, 2)

    pts2 = np.asarray(
        pts2, dtype=np.float64
    ).reshape(-1, 2)

    if len(pts1) != len(pts2):
        raise ValueError(
            "Matched point arrays have different lengths."
        )

    # Load masks if saved by Day 3.
    mask_E = (
        data["mask_E"].astype(np.uint8)
        if "mask_E" in data
        else None
    )

    mask_pose = (
        data["mask_pose"].astype(np.uint8)
        if "mask_pose" in data
        else None
    )

    return (
        K,
        E,
        R,
        t,
        pts1,
        pts2,
        mask_E,
        mask_pose
    )


# ============================================================
# LOAD AND UNDISTORT IMAGES
# ============================================================

def load_undistorted_image(path, K, dist):
    """
    Load image and remove lens distortion.

    The output keeps the original image dimensions.
    """

    validate_file(path)

    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(
            f"Could not read image: {path}"
        )

    h, w = image.shape[:2]

    undistorted = cv2.undistort(
        image,
        K,
        dist,
        None,
        K
    )

    print(
        f"{path.name}: {w}x{h}"
    )

    return undistorted


# ============================================================
# RECOVER POSE INLIERS
# ============================================================

def recover_pose_inliers(
    E,
    pts1,
    pts2,
    K,
    R_saved,
    t_saved,
    mask_E=None,
    mask_pose=None
):
    """
    Obtain correspondences that passed recoverPose.

    If the previous script saved the pose mask, use it.
    Otherwise, reconstruct the mask using recoverPose.

    Also verify that recovered pose agrees with Day 3.
    """

    print_section("POSE INLIERS")

    if mask_pose is not None:
        mask = mask_pose.reshape(-1) > 0

        print("Using saved recoverPose mask.")

    else:
        print(
            "Pose mask not found in Day 3 results."
        )

        print(
            "Reconstructing mask with cv2.recoverPose..."
        )

        input_mask = (
            mask_E.reshape(-1, 1).astype(np.uint8)
            if mask_E is not None
            else None
        )

        _, R_check, t_check, mask_recovered = (
            cv2.recoverPose(
                E,
                pts1,
                pts2,
                K,
                mask=input_mask
            )
        )

        # Compare the newly recovered pose with Day 3.
        rotation_difference = np.degrees(
            np.arccos(
                np.clip(
                    (np.trace(R_saved.T @ R_check) - 1) / 2,
                    -1.0,
                    1.0
                )
            )
        )

        translation_similarity = abs(
            float(
                (
                    t_saved.ravel()
                    @ t_check.ravel()
                )
                /
                (
                    np.linalg.norm(t_saved)
                    * np.linalg.norm(t_check)
                )
            )
        )

        print(
            f"Pose rotation difference: "
            f"{rotation_difference:.6f} deg"
        )

        print(
            f"Translation direction similarity: "
            f"{translation_similarity:.6f}"
        )

        mask = mask_recovered.reshape(-1) > 0

    if len(mask) != len(pts1):
        raise ValueError(
            "Pose mask size does not match keypoints."
        )

    inlier_pts1 = pts1[mask]
    inlier_pts2 = pts2[mask]

    print(f"Original matches: {len(pts1)}")
    print(f"Pose inliers:     {len(inlier_pts1)}")
    print(f"Rejected:         {len(pts1) - len(inlier_pts1)}")

    if len(inlier_pts1) < 5:
        raise RuntimeError(
            "Not enough pose inliers for triangulation."
        )

    return inlier_pts1, inlier_pts2


# ============================================================
# PROJECTION
# ============================================================

def create_projection_matrices(K, R, t):
    """
    P1 = K [I | 0]
    P2 = K [R | t]
    """

    I = np.eye(3)
    zero = np.zeros((3, 1))

    P1 = K @ np.hstack([I, zero])
    P2 = K @ np.hstack([R, t])

    return P1, P2


# ============================================================
# TRIANGULATION
# ============================================================

def triangulate_points(P1, P2, pts1, pts2):
    """
    Linear triangulation using cv2.triangulatePoints.

    Input point arrays must have shape 2xN.
    """

    print_section("TRIANGULATION")

    X_h = cv2.triangulatePoints(
        P1,
        P2,
        pts1.T.astype(np.float64),
        pts2.T.astype(np.float64)
    )

    # Convert homogeneous coordinates to Euclidean.
    w = X_h[3]

    valid_w = np.abs(w) > 1e-12

    X = np.full(
        (X_h.shape[1], 3),
        np.nan,
        dtype=np.float64
    )

    X[valid_w] = (
        X_h[:3, valid_w] / w[valid_w]
    ).T

    print(f"Triangulated points: {len(X)}")
    print(f"Invalid homogeneous coordinates: {(~valid_w).sum()}")

    return X


# ============================================================
# REPROJECTION
# ============================================================

def project_points(X, K, R, t):
    """
    Project 3D points into an image.

    Returns:
        Nx2 pixel coordinates
        Nx1 camera-space depths
    """

    X_camera = (
        R @ X.T + t
    ).T

    projected_h = (
        K @ X_camera.T
    ).T

    depths = X_camera[:, 2]

    projected = np.full(
        (len(X), 2),
        np.nan,
        dtype=np.float64
    )

    valid = np.abs(projected_h[:, 2]) > 1e-12

    projected[valid] = (
        projected_h[valid, :2]
        / projected_h[valid, 2:3]
    )

    return projected, depths


def calculate_reprojection_errors(
    X,
    K,
    R,
    t,
    pts1,
    pts2
):
    """
    Calculate reprojection errors in both images.
    """

    I = np.eye(3)
    zero = np.zeros((3, 1))

    projected1, depth1 = project_points(
        X, K, I, zero
    )

    projected2, depth2 = project_points(
        X, K, R, t
    )

    error1 = np.linalg.norm(
        projected1 - pts1,
        axis=1
    )

    error2 = np.linalg.norm(
        projected2 - pts2,
        axis=1
    )

    return (
        error1,
        error2,
        depth1,
        depth2
    )


# ============================================================
# GEOMETRIC FILTERING
# ============================================================

def filter_points(
    X,
    error1,
    error2,
    depth1,
    depth2
):
    """
    Keep points satisfying:

        1. Valid 3D coordinates
        2. Positive depth in camera 1
        3. Positive depth in camera 2
        4. Reprojection error < 2 px in image 1
        5. Reprojection error < 2 px in image 2
    """

    print_section("GEOMETRIC FILTERING")

    valid_coordinates = np.isfinite(X).all(axis=1)

    positive_depth = (
        (depth1 > 0)
        & (depth2 > 0)
    )

    low_reprojection_error = (
        (error1 < MAX_REPROJECTION_ERROR)
        & (error2 < MAX_REPROJECTION_ERROR)
    )

    keep = (
        valid_coordinates
        & positive_depth
        & low_reprojection_error
    )

    total = len(X)
    kept = int(keep.sum())

    rejected = total - kept

    print(f"Points before filtering: {total}")
    print(f"Valid coordinates:       {valid_coordinates.sum()}")
    print(f"Positive depth:           {positive_depth.sum()}")
    print(f"Low reprojection error:   {low_reprojection_error.sum()}")

    print("-" * 45)

    print(f"Kept points:              {kept}")
    print(f"Rejected points:          {rejected}")

    rejection_percentage = (
        rejected / total * 100
        if total > 0
        else 0
    )

    print(
        f"Rejected percentage:     "
        f"{rejection_percentage:.2f}%"
    )

    if kept == 0:
        raise RuntimeError(
            "No points survived geometric filtering."
        )

    mean_error1 = error1[keep].mean()
    mean_error2 = error2[keep].mean()

    mean_error = (
        mean_error1 + mean_error2
    ) / 2.0

    print(f"\nMean error image 1:       {mean_error1:.4f} px")
    print(f"Mean error image 2:       {mean_error2:.4f} px")
    print(f"Mean reprojection error:  {mean_error:.4f} px")

    return keep


# ============================================================
# COLOR ASSIGNMENT
# ============================================================

def assign_colors(image, points):
    """
    Assign RGB colors using the first undistorted image.

    OpenCV image format: BGR
    Open3D color format: RGB, normalized to [0, 1]
    """

    h, w = image.shape[:2]

    x = np.rint(points[:, 0]).astype(int)
    y = np.rint(points[:, 1]).astype(int)

    valid = (
        (x >= 0)
        & (x < w)
        & (y >= 0)
        & (y < h)
    )

    if not valid.all():
        raise RuntimeError(
            "Some keypoints are outside image boundaries."
        )

    colors = image[y, x]

    colors = cv2.cvtColor(
        colors.reshape(-1, 1, 3),
        cv2.COLOR_BGR2RGB
    ).reshape(-1, 3)

    return colors.astype(np.float64) / 255.0


# ============================================================
# CREATE OPEN3D POINT CLOUD
# ============================================================

def create_point_cloud(points, colors):
    pcd = o3d.geometry.PointCloud()

    pcd.points = o3d.utility.Vector3dVector(
        points
    )

    pcd.colors = o3d.utility.Vector3dVector(
        colors
    )

    return pcd


# ============================================================
# STATISTICAL OUTLIER REMOVAL
# ============================================================

def clean_point_cloud(pcd):
    """
    Apply Week 3 Statistical Outlier Removal.
    """

    print_section("STATISTICAL OUTLIER REMOVAL")

    before = len(pcd.points)

    cleaned, indices = pcd.remove_statistical_outlier(
        nb_neighbors=NB_NEIGHBORS,
        std_ratio=STD_RATIO
    )

    after = len(cleaned.points)

    print(f"Before cleaning: {before}")
    print(f"After cleaning:  {after}")
    print(f"Removed:         {before - after}")

    if before > 0:
        print(
            f"Removal rate:    "
            f"{(before - after) / before * 100:.2f}%"
        )

    return cleaned


# ============================================================
# CAMERA VISUALIZATION
# ============================================================

def create_camera_geometry(
    K,
    R,
    t,
    width,
    height,
    scale=0.3
):
    """
    Create two camera frustums.

    Camera 1:
        R = I
        t = 0

    Camera 2:
        R = estimated rotation
        t = estimated translation

    Open3D expects world-to-camera extrinsics.
    """

    I = np.eye(3)
    zero = np.zeros((3, 1))

    ext1 = np.eye(4)

    ext2 = np.eye(4)
    ext2[:3, :3] = R
    ext2[:3, 3] = t.ravel()

    cam1 = (
        o3d.geometry.LineSet
        .create_camera_visualization(
            width,
            height,
            K,
            ext1,
            scale=scale
        )
    )

    cam2 = (
        o3d.geometry.LineSet
        .create_camera_visualization(
            width,
            height,
            K,
            ext2,
            scale=scale
        )
    )

    return cam1, cam2


# ============================================================
# SAVE THREE VISUALIZATION VIEWS
# ============================================================

def save_visualizations(
    pcd,
    cam1,
    cam2
):
    """
    Save three screenshots from different viewpoints.
    """

    print_section("VISUALIZATION")

    views = [
        {
            "name": "view1",
            "front": [0.0, 0.0, -1.0],
            "up": [0.0, -1.0, 0.0],
            "zoom": 0.7
        },
        {
            "name": "view2",
            "front": [1.0, 0.0, -1.0],
            "up": [0.0, -1.0, 0.0],
            "zoom": 0.7
        },
        {
            "name": "view3",
            "front": [0.0, -1.0, -0.5],
            "up": [0.0, 0.0, -1.0],
            "zoom": 0.7
        }
    ]

    geometries = [
        pcd,
        cam1,
        cam2,
        o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.5
        )
    ]

    for view in views:

        visualizer = o3d.visualization.Visualizer()

        visualizer.create_window(
            window_name=f"Pair A — {view['name']}",
            width=1280,
            height=900,
            visible=True
        )

        for geometry in geometries:
            visualizer.add_geometry(geometry)

        view_control = visualizer.get_view_control()

        view_control.set_front(view["front"])
        view_control.set_up(view["up"])
        view_control.set_lookat(
            np.asarray(pcd.get_center())
        )
        view_control.set_zoom(view["zoom"])

        visualizer.poll_events()
        visualizer.update_renderer()

        output_path = (
            OUTPUT_DIR
            / f"cloud_A_{view['name']}.png"
        )

        visualizer.capture_screen_image(
            str(output_path),
            do_render=True
        )

        visualizer.destroy_window()

        print(f"Saved: {output_path.name}")


# ============================================================
# SVD NOTE
# ============================================================

def save_svd_note():
    """
    Save a short explanation of SVD applications
    during the first five weeks.
    """

    note = """
SVD IN COMPUTER VISION
======================

SVD (Singular Value Decomposition):

    A = U @ S @ V.T

It decomposes a matrix into singular vectors
and singular values.

1. WEEK 5 DAY 2 — FUNDAMENTAL MATRIX

   In the 8-point algorithm:

       A @ f = 0

   SVD is used to find the vector corresponding
   to the smallest singular value.

   The resulting vector is reshaped into F.

   A rank-2 constraint is enforced using SVD.

2. WEEK 5 DAY 3 — ESSENTIAL MATRIX

   Essential Matrix decomposition:

       E = U @ S @ V.T

   SVD provides the candidate rotation matrices
   and translation direction.

   Four possible camera poses are generated.
   Cheirality selects the physically valid solution.

3. WEEK 5 DAY 4 — TRIANGULATION

   Triangulation creates a homogeneous linear system:

       A @ X = 0

   The 3D point is obtained from the right singular
   vector corresponding to the smallest singular value.

   OpenCV's triangulatePoints implements linear
   triangulation internally.

4. WEEK 4 — ICP

   For point-to-point ICP, corresponding point sets
   are aligned using SVD.

   The covariance matrix is decomposed to estimate
   the optimal rotation.

5. WEEK 3 — POINT CLOUD PROCESSING

   SVD can also be used for PCA-based analysis
   of point clouds, including estimating principal
   directions and local surface geometry.

CONCLUSION:

SVD is a fundamental numerical tool used in
camera geometry, pose estimation, triangulation,
registration and dimensionality reduction.
"""

    path = OUTPUT_DIR / "svd_notes.txt"

    path.write_text(
        note.strip(),
        encoding="utf-8"
    )

    print(f"SVD note saved: {path}")


# ============================================================
# SAVE SUMMARY
# ============================================================

def save_summary(
    total,
    pose_inliers,
    triangulated,
    geometrically_filtered,
    cleaned,
    mean_error,
    mean_error1,
    mean_error2
):
    rejection = (
        100 * (triangulated - geometrically_filtered)
        / triangulated
        if triangulated > 0
        else 0
    )

    cleaning_rejection = (
        100 * (geometrically_filtered - cleaned)
        / geometrically_filtered
        if geometrically_filtered > 0
        else 0
    )

    summary = f"""
WEEK 5 — DAY 4
TRIANGULATION SUMMARY
=====================

Pair: A

INPUT
-----
Original correspondences: {total}
recoverPose inliers: {pose_inliers}

TRIANGULATION
-------------
Triangulated points: {triangulated}

GEOMETRIC FILTERING
-------------------
Points after filtering: {geometrically_filtered}
Rejected: {triangulated - geometrically_filtered}
Rejected percentage: {rejection:.2f}%

REPROJECTION ERROR
------------------
Image 1 mean: {mean_error1:.6f} px
Image 2 mean: {mean_error2:.6f} px
Overall mean: {mean_error:.6f} px

STATISTICAL OUTLIER REMOVAL
---------------------------
Points after cleaning: {cleaned}
Additional removed: {geometrically_filtered - cleaned}
Additional removal percentage: {cleaning_rejection:.2f}%

FILTERING PARAMETERS
--------------------
Maximum reprojection error: {MAX_REPROJECTION_ERROR} px
Positive depth: required in both cameras
Statistical neighbors: {NB_NEIGHBORS}
Statistical std_ratio: {STD_RATIO}

OUTPUT
------
cloud_A.ply
cloud_A_filtered.ply
cloud_A_view1.png
cloud_A_view2.png
cloud_A_view3.png

NOTE
----
Translation is known only up to scale.
The reconstructed cloud is a sparse representation
of the scene, not a metrically scaled reconstruction.
"""

    path = OUTPUT_DIR / "day4_summary.txt"

    path.write_text(
        summary.strip(),
        encoding="utf-8"
    )

    print(f"\nSummary saved: {path}")


# ============================================================
# MAIN
# ============================================================

def main():

    print_section(
        "WEEK 5 — DAY 4: TRIANGULATION AND 3D RECONSTRUCTION"
    )

    # --------------------------------------------------------
    # 1. Load calibration
    # --------------------------------------------------------

    print_section("1. CAMERA CALIBRATION")

    K_calib, dist = load_calibration(
        CALIBRATION_FILE
    )

    print("Calibration matrix:")
    print(K_calib)

    # --------------------------------------------------------
    # 2. Load Day 3 results
    # --------------------------------------------------------

    print_section("2. LOADING DAY 3 RESULTS")

    (
        K,
        E,
        R,
        t,
        pts1,
        pts2,
        mask_E,
        mask_pose
    ) = load_pose(POSE_FILE)

    print(f"Matched points: {len(pts1)}")

    print("\nRotation matrix:")
    print(R)

    print("\nTranslation direction:")
    print(t.ravel())

    # Ensure that calibration matrices agree.
    if not np.allclose(
        K,
        K_calib,
        rtol=1e-4,
        atol=1e-4
    ):
        raise ValueError(
            "K in Day 3 results does not match "
            "the calibration YAML."
        )

    # --------------------------------------------------------
    # 3. Load images
    # --------------------------------------------------------

    print_section("3. LOADING IMAGES")

    img1 = cv2.imread(str(IMAGE1_PATH))
    img2 = cv2.imread(str(IMAGE2_PATH))

    if img1 is None or img2 is None:
        raise RuntimeError(
            "Could not load Pair A images."
        )

    h, w = img1.shape[:2]

    if img2.shape[:2] != img1.shape[:2]:
        raise ValueError(
            "Pair A images have different resolutions."
        )

    if (w, h) != (2528, 1284):
        print(
            f"WARNING: Expected calibration resolution "
            f"2528x1284, got {w}x{h}."
        )

    # --------------------------------------------------------
    # 4. Undistort images
    # --------------------------------------------------------

    if POINTS_ARE_UNDISTORTED:

        img1_undist = load_undistorted_image(
            IMAGE1_PATH,
            K,
            dist
        )

        img2_undist = load_undistorted_image(
            IMAGE2_PATH,
            K,
            dist
        )

    else:
        raise RuntimeError(
            "Day 1 points are marked as distorted. "
            "Undistort the keypoint coordinates consistently "
            "before running triangulation."
        )

    # --------------------------------------------------------
    # 5. Recover pose inliers
    # --------------------------------------------------------

    pts1_in, pts2_in = recover_pose_inliers(
        E,
        pts1,
        pts2,
        K,
        R,
        t,
        mask_E,
        mask_pose
    )

    pose_inlier_count = len(pts1_in)

    # --------------------------------------------------------
    # 6. Projection matrices
    # --------------------------------------------------------

    print_section("4. PROJECTION MATRICES")

    P1, P2 = create_projection_matrices(
        K,
        R,
        t
    )

    print("P1:")
    print(P1)

    print("\nP2:")
    print(P2)

    # --------------------------------------------------------
    # 7. Triangulation
    # --------------------------------------------------------

    X = triangulate_points(
        P1,
        P2,
        pts1_in,
        pts2_in
    )

    # --------------------------------------------------------
    # 8. Reprojection errors
    # --------------------------------------------------------

    print_section("5. REPROJECTION ERRORS")

    (
        error1,
        error2,
        depth1,
        depth2
    ) = calculate_reprojection_errors(
        X,
        K,
        R,
        t,
        pts1_in,
        pts2_in
    )

    # --------------------------------------------------------
    # 9. Geometric filtering
    # --------------------------------------------------------

    keep = filter_points(
        X,
        error1,
        error2,
        depth1,
        depth2
    )

    X_filtered = X[keep]

    pts1_filtered = pts1_in[keep]

    mean_error1 = float(error1[keep].mean())
    mean_error2 = float(error2[keep].mean())

    mean_error = (
        mean_error1 + mean_error2
    ) / 2.0

    # --------------------------------------------------------
    # 10. Assign colors
    # --------------------------------------------------------

    print_section("6. COLOR ASSIGNMENT")

    colors = assign_colors(
        img1_undist,
        pts1_filtered
    )

    print(f"Assigned RGB colors: {len(colors)}")

    # --------------------------------------------------------
    # 11. Create point cloud
    # --------------------------------------------------------

    print_section("7. CREATE POINT CLOUD")

    pcd = create_point_cloud(
        X_filtered,
        colors
    )

    cloud_path = OUTPUT_DIR / "cloud_A.ply"

    o3d.io.write_point_cloud(
        str(cloud_path),
        pcd
    )

    print(f"Saved: {cloud_path}")

    # --------------------------------------------------------
    # 12. Statistical Outlier Removal
    # --------------------------------------------------------

    cleaned = clean_point_cloud(pcd)

    filtered_path = (
        OUTPUT_DIR / "cloud_A_filtered.ply"
    )

    o3d.io.write_point_cloud(
        str(filtered_path),
        cleaned
    )

    print(f"Saved: {filtered_path}")

    # --------------------------------------------------------
    # 13. Camera visualization
    # --------------------------------------------------------

    print_section("8. CAMERA VISUALIZATION")

    cam1, cam2 = create_camera_geometry(
        K,
        R,
        t,
        w,
        h,
        CAMERA_SCALE
    )

    save_visualizations(
        cleaned,
        cam1,
        cam2
    )

    # --------------------------------------------------------
    # 14. SVD notes
    # --------------------------------------------------------

    save_svd_note()

    # --------------------------------------------------------
    # 15. Summary
    # --------------------------------------------------------

    save_summary(
        total=len(pts1),
        pose_inliers=pose_inlier_count,
        triangulated=len(X),
        geometrically_filtered=len(X_filtered),
        cleaned=len(cleaned.points),
        mean_error=mean_error,
        mean_error1=mean_error1,
        mean_error2=mean_error2
    )

    # --------------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------------

    print_section(
        "DAY 4 — FINAL RESULTS"
    )

    print(f"Original matches:       {len(pts1)}")
    print(f"Pose inliers:            {pose_inlier_count}")
    print(f"Triangulated:            {len(X)}")
    print(f"After geometric filter:  {len(X_filtered)}")
    print(f"After SOR:               {len(cleaned.points)}")

    print(
        f"\nMean reprojection error: "
        f"{mean_error:.4f} px"
    )

    print(f"\nCloud saved: {cloud_path}")

    print("\nWEEK 5 DAY 4 COMPLETED")


if __name__ == "__main__":
    main()