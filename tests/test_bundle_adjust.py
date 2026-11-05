import numpy as np
import pytest

from panostitch2.bundle_adjust import _EdgeObs, _Problem, bundle_adjust
from panostitch2.camera import Camera
from panostitch2.config import StitchConfig
from panostitch2.geometry import angular_distance_deg, exp_so3
from panostitch2.match_graph import PanoramaTopology
from panostitch2.matcher import PairMatch

SIZE = (800, 600)
FOCAL = 750.0


def _true_cameras(angles_deg):
    return [Camera(index=k, size=SIZE, focal=FOCAL,
                   R=exp_so3(np.radians(a) * np.array([0.0, 1.0, 0.0])))
            for k, a in enumerate(angles_deg)]


def _project(cam, rays):
    p = rays @ (cam.K @ cam.R.T).T
    return p[:, :2] / p[:, 2:3]


def _observations(cams, rng, n_points=60):
    obs = []
    for a in range(len(cams) - 1):
        b = a + 1
        pix = np.column_stack([rng.uniform(0, SIZE[0], n_points),
                               rng.uniform(0, SIZE[1], n_points),
                               np.ones(n_points)])
        rays = pix @ (cams[a].R @ np.linalg.inv(cams[a].K)).T
        x_a, x_b = _project(cams[a], rays), _project(cams[b], rays)
        obs.append(_EdgeObs(t=a, s=b, x_t=x_a, x_s=x_b))
        obs.append(_EdgeObs(t=b, s=a, x_t=x_b, x_s=x_a))
    return obs


def _perturbed(cams, rng, rot_sigma_deg=1.5, focal_sigma=25.0):
    out = []
    for c in cams:
        dR = exp_so3(np.radians(rng.normal(0, rot_sigma_deg, 3)))
        out.append(Camera(index=c.index, size=c.size,
                          focal=c.focal + rng.normal(0, focal_sigma),
                          R=c.R @ dR))
    return out


@pytest.mark.parametrize("shared_focal", [False, True])
def test_analytic_jacobian_matches_finite_differences(shared_focal):
    rng = np.random.default_rng(4)
    truth = _true_cameras([-20.0, 0.0, 20.0])
    obs = _observations(truth, rng)
    cams = _perturbed(truth, rng, focal_sigma=0.0 if shared_focal else 25.0)
    cfg = StitchConfig(shared_focal=shared_focal)
    prob = _Problem(cams, reference_slot=1, obs=obs, cfg=cfg)

    analytic = prob.jacobian()
    numeric = np.zeros_like(analytic)
    eps = 1e-6
    for i in range(prob.n_params):
        step = np.zeros(prob.n_params)
        step[i] = eps
        snap = prob.snapshot()
        prob.retract(step)
        plus = prob.residuals().reshape(-1)
        prob.restore(snap)
        prob.retract(-step)
        minus = prob.residuals().reshape(-1)
        prob.restore(snap)
        numeric[:, i] = (plus - minus) / (2 * eps)

    scale = max(np.abs(analytic).max(), 1.0)
    assert np.abs(analytic - numeric).max() / scale < 1e-5


def test_reference_camera_has_no_rotation_parameters():
    rng = np.random.default_rng(5)
    truth = _true_cameras([-20.0, 0.0, 20.0])
    prob = _Problem(_perturbed(truth, rng), 1, _observations(truth, rng),
                    StitchConfig())
    assert 1 not in prob.rot_off
    assert prob.n_params == 2 * 3 + 3


def _topology(cams, obs_rng, n_points=80):
    edges = {}
    for a in range(len(cams) - 1):
        b = a + 1
        pix = np.column_stack([obs_rng.uniform(0, SIZE[0], n_points),
                               obs_rng.uniform(0, SIZE[1], n_points),
                               np.ones(n_points)])
        rays = pix @ (cams[a].R @ np.linalg.inv(cams[a].K)).T
        edges[(a, b)] = PairMatch(
            i=a, j=b, H=np.eye(3),
            pts_i=_project(cams[a], rays).astype(np.float32),
            pts_j=_project(cams[b], rays).astype(np.float32),
            num_raw=n_points, confidence=5.0)
    tree = [(a, a + 1) for a in range(len(cams) - 1)]
    return PanoramaTopology(kept=list(range(len(cams))), rejected=[],
                            reference=0, tree_edges=tree, edges=edges)


def test_bundle_adjustment_recovers_the_true_cameras():
    rng = np.random.default_rng(6)
    truth = _true_cameras([-30.0, -10.0, 10.0, 30.0])
    topo = _topology(truth, rng)
    cams = {c.index: c for c in _perturbed(truth, rng)}

    report = bundle_adjust(cams, topo, StitchConfig())

    assert report.rms_after < report.rms_before
    assert report.rms_after < 0.05
    for k, c in cams.items():
        relative = cams[0].R.T @ c.R
        assert angular_distance_deg(relative, truth[0].R.T @ truth[k].R) < 0.05
        assert abs(c.focal - FOCAL) / FOCAL < 0.01


def test_huber_weights_downweight_gross_outliers():
    cfg = StitchConfig(ba_huber_delta_px=2.0)
    prob = _Problem(_true_cameras([0.0, 10.0]), 0,
                    _observations(_true_cameras([0.0, 10.0]),
                                  np.random.default_rng(7)), cfg)
    residuals = np.array([[0.5, 0.0], [100.0, 0.0]])
    weights = prob.weights(residuals)
    assert weights[0] == pytest.approx(1.0)
    assert weights[1] == pytest.approx(0.02)
