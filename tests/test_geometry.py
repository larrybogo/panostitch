import numpy as np
import pytest

from panostitch2.geometry import (angular_distance_deg, exp_so3, log_so3,
                                 make_K, project_to_so3, skew)


def test_skew_matches_cross_product():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = rng.normal(size=3), rng.normal(size=3)
        assert np.allclose(skew(a) @ b, np.cross(a, b))


def test_exp_so3_is_a_rotation():
    rng = np.random.default_rng(1)
    for _ in range(50):
        R = exp_so3(rng.normal(scale=2.0, size=3))
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0)


@pytest.mark.parametrize("angle", [0.0, 1e-12, 1e-6, 0.3, 1.5, np.pi - 1e-6,
                                   np.pi - 1e-9])
def test_log_inverts_exp_across_the_angle_range(angle):
    rng = np.random.default_rng(2)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    w = angle * axis
    recovered = log_so3(exp_so3(w))
    assert min(np.linalg.norm(recovered - w),
               np.linalg.norm(recovered + w)) < 1e-5


def test_project_to_so3_recovers_a_perturbed_rotation():
    rng = np.random.default_rng(3)
    R = exp_so3(rng.normal(size=3))
    noisy = R + rng.normal(scale=1e-3, size=(3, 3))
    assert angular_distance_deg(project_to_so3(noisy), R) < 0.2


def test_project_to_so3_never_returns_a_reflection():
    R = project_to_so3(np.diag([1.0, 1.0, -1.0]))
    assert np.linalg.det(R) > 0


def test_make_K_puts_the_principal_point_at_the_centre():
    K = make_K(800.0, 640, 480)
    assert np.allclose(K @ np.array([0.0, 0.0, 1.0]), [319.5, 239.5, 1.0])


def test_angular_distance_is_the_rotation_angle():
    axis = np.array([0.0, 1.0, 0.0])
    for deg in (0.0, 17.0, 90.0, 179.0):
        R = exp_so3(np.radians(deg) * axis)
        assert np.isclose(angular_distance_deg(np.eye(3), R), deg, atol=1e-8)
