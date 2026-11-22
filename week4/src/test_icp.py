import numpy as np

from week4.src.my_icp import (
    best_fit_transform,
    create_rotation_matrix,
    apply_transformation
)


# Generate random 3D points
np.random.seed(42)

source = np.random.randn(500, 3)

# Ground truth transformation
true_R = create_rotation_matrix(35, axis="z")
true_t = np.array([0.5, -0.3, 0.8])

target = apply_transformation(source, true_R, true_t)

# Recover transformation
estimated_R, estimated_t = best_fit_transform(
    source,
    target
)

# Calculate errors
relative_R = estimated_R @ true_R.T

cos_angle = np.clip(
    (np.trace(relative_R) - 1) / 2,
    -1,
    1
)

rotation_error = np.degrees(np.arccos(cos_angle))

translation_error = np.linalg.norm(
    estimated_t - true_t
)

# Check determinant
det_R = np.linalg.det(estimated_R)

print("SVD TEST")
print("=" * 40)

print(f"Rotation error: {rotation_error:.10f} degrees")
print(f"Translation error: {translation_error:.10f}")
print(f"Determinant: {det_R:.10f}")

assert rotation_error < 0.001
assert translation_error < 1e-10
assert np.isclose(det_R, 1.0)

print("\nSVD TEST PASSED")

# Reflection test
reflected = source.copy()
reflected[:, 0] *= -1

R_reflection, t_reflection = best_fit_transform(
    source,
    reflected
)  

det_reflection = np.linalg.det(R_reflection)

print("\nREFLECTION TEST")
print(f"Determinant: {det_reflection:.10f}")

assert np.isclose(det_reflection, 1.0)

print("REFLECTION CORRECTION PASSED")  