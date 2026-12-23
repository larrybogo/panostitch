from __future__ import annotations

import dataclasses
from typing import Dict, List, Tuple

import numpy as np

from .camera import (Camera, _rot_y, known_ring_layout, layout_rotation)
from .config import StitchConfig
from .geometry import exp_so3, log_so3
from .fisheye import kabsch_rotation, pixels_to_rays
from .match_graph import PanoramaTopology


@dataclasses.dataclass
class _EdgeObs:
    t: int
    s: int
    x_t: np.ndarray
    x_s: np.ndarray
    weights: np.ndarray | None = None


@dataclasses.dataclass
class BAReport:
    rms_before: float
    rms_after: float
    mean_before: float
    mean_after: float
    iterations: int
    residual_norms_before: np.ndarray
    residual_norms_after: np.ndarray
    cost_history: List[float]
    converged: bool


def _collect_observations(topo: PanoramaTopology, slot: Dict[int, int],
                          cfg: StitchConfig) -> List[_EdgeObs]:
    rng = np.random.default_rng(cfg.seed)
    obs: List[_EdgeObs] = []
    for (a, b), pm in sorted(topo.edges.items()):
        pi, pj = pm.pts_i.astype(np.float64), pm.pts_j.astype(np.float64)
        if len(pi) > cfg.max_matches_per_edge:
            sel = rng.choice(len(pi), cfg.max_matches_per_edge, replace=False)
            pi, pj = pi[sel], pj[sel]
        manual_count = min(int(getattr(pm, "manual_count", 0)), len(pi))
        weights = np.ones(len(pi), dtype=np.float64)
        if manual_count:
            weights[:manual_count] = max(1.0, float(cfg.manual_observation_weight))
        obs.append(_EdgeObs(t=slot[a], s=slot[b], x_t=pi, x_s=pj,
                            weights=weights))
        obs.append(_EdgeObs(t=slot[b], s=slot[a], x_t=pj, x_s=pi,
                            weights=weights.copy()))
    return obs


def _skew_batch(V: np.ndarray) -> np.ndarray:
    M = V.shape[0]
    S = np.zeros((M, 3, 3))
    S[:, 0, 1], S[:, 0, 2] = -V[:, 2], V[:, 1]
    S[:, 1, 0], S[:, 1, 2] = V[:, 2], -V[:, 0]
    S[:, 2, 0], S[:, 2, 1] = -V[:, 1], V[:, 0]
    return S


class _Problem:
    def __init__(self, cams: List[Camera], reference_slot: int,
                 obs: List[_EdgeObs], cfg: StitchConfig):
        self.cams = cams
        self.ref = reference_slot
        self.obs = obs
        self.cfg = cfg
        self.n = len(cams)

        self.rot_off: Dict[int, int] = {}
        off = 0
        for k in range(self.n):
            if k != self.ref:
                self.rot_off[k] = off
                off += 3
        self.focal_off: Dict[int, int] = {}
        if cfg.shared_focal:
            for k in range(self.n):
                self.focal_off[k] = off
            off += 1
        else:
            for k in range(self.n):
                self.focal_off[k] = off
                off += 1
        self.n_params = off
        self.n_points = sum(len(o.x_t) for o in obs)

    def snapshot(self) -> Tuple[List[np.ndarray], np.ndarray]:
        return ([c.R.copy() for c in self.cams],
                np.array([c.focal for c in self.cams]))

    def restore(self, snap) -> None:
        Rs, fs = snap
        for c, R, f in zip(self.cams, Rs, fs):
            c.R, c.focal = R.copy(), float(f)

    def retract(self, step: np.ndarray) -> None:
        for k, off in self.rot_off.items():
            self.cams[k].R = self.cams[k].R @ exp_so3(step[off:off + 3])
        seen = set()
        for k, off in self.focal_off.items():
            if off in seen:
                continue
            seen.add(off)
            f_new = self.cams[k].focal + step[off]

            diag = float(np.hypot(*self.cams[k].size))
            f_new = float(np.clip(f_new, 0.05 * diag, 20.0 * diag))
            if self.cfg.shared_focal:
                for c in self.cams:
                    c.focal = f_new
            else:
                self.cams[k].focal = f_new

    def residuals(self) -> np.ndarray:
        chunks = []
        for o in self.obs:
            ct, cs = self.cams[o.t], self.cams[o.s]
            cxs, cys = (cs.size[0] - 1) * 0.5, (cs.size[1] - 1) * 0.5
            V = np.empty((len(o.x_s), 3))
            V[:, 0] = (o.x_s[:, 0] - cxs) / cs.focal
            V[:, 1] = (o.x_s[:, 1] - cys) / cs.focal
            V[:, 2] = 1.0
            U = V @ (ct.R.T @ cs.R).T
            P = U @ ct.K.T
            z = P[:, 2:3]
            z = np.where(np.abs(z) < 1e-9, np.sign(z + 1e-30) * 1e-9, z)
            chunks.append(P[:, :2] / z - o.x_t)
        return np.concatenate(chunks, axis=0)

    def robust_cost(self, r: np.ndarray) -> float:
        e = np.linalg.norm(r, axis=1)
        d = self.cfg.ba_huber_delta_px
        return float(np.sum(np.where(e <= d, e ** 2, d * (2.0 * e - d))))

    def weights(self, r: np.ndarray) -> np.ndarray:
        e = np.linalg.norm(r, axis=1)
        d = self.cfg.ba_huber_delta_px
        return np.minimum(1.0, d / np.maximum(e, 1e-12))

    def jacobian(self) -> np.ndarray:
        J = np.zeros((2 * self.n_points, self.n_params))
        row = 0
        for o in self.obs:
            ct, cs = self.cams[o.t], self.cams[o.s]
            M = len(o.x_s)
            cxs, cys = (cs.size[0] - 1) * 0.5, (cs.size[1] - 1) * 0.5

            V = np.empty((M, 3))
            V[:, 0] = (o.x_s[:, 0] - cxs) / cs.focal
            V[:, 1] = (o.x_s[:, 1] - cys) / cs.focal
            V[:, 2] = 1.0
            Rts = ct.R.T @ cs.R
            U = V @ Rts.T
            Kt = ct.K
            P = U @ Kt.T
            z = P[:, 2]
            z = np.where(np.abs(z) < 1e-9, np.sign(z + 1e-30) * 1e-9, z)

            A = np.zeros((M, 2, 3))
            A[:, 0, 0] = 1.0 / z
            A[:, 1, 1] = 1.0 / z
            A[:, 0, 2] = -P[:, 0] / z ** 2
            A[:, 1, 2] = -P[:, 1] / z ** 2

            B = Kt @ Rts

            if o.s != self.ref:
                T = np.einsum("ab,mbc->mac", B, _skew_batch(V))
                Js = -np.einsum("mij,mjk->mik", A, T)
                J[row:row + 2 * M, self.rot_off[o.s]:self.rot_off[o.s] + 3] += \
                    Js.reshape(2 * M, 3)

            if o.t != self.ref:
                T = np.einsum("ab,mbc->mac", Kt, _skew_batch(U))
                Jt = np.einsum("mij,mjk->mik", A, T)
                J[row:row + 2 * M, self.rot_off[o.t]:self.rot_off[o.t] + 3] += \
                    Jt.reshape(2 * M, 3)

            dv = np.zeros((M, 3))
            dv[:, 0] = -V[:, 0] / cs.focal
            dv[:, 1] = -V[:, 1] / cs.focal
            Jfs = np.einsum("mij,mj->mi", A, dv @ B.T)
            J[row:row + 2 * M, self.focal_off[o.s]] += Jfs.reshape(2 * M)

            du = U.copy()
            du[:, 2] = 0.0
            Jft = np.einsum("mij,mj->mi", A, du)
            J[row:row + 2 * M, self.focal_off[o.t]] += Jft.reshape(2 * M)

            row += 2 * M
        return J


def refine_lens_distortion(cameras: Dict[int, Camera],
                           topo: PanoramaTopology,
                           cfg: StitchConfig,
                           iterations: int = 5) -> np.ndarray:
    """Fit the global radial distortion with every pose frozen.

    The ring sees the lens centre; the pole frames and the hand-held patch
    see its edge.  A single fixed (a,b,c) cannot serve both, and a reference optimizer does
    optimise them.  Rebuilding the rays for each evaluation is cheap at a few
    hundred control points, so this is a small robust Gauss-Newton around the
    solved cameras.
    """
    order = sorted(cameras)
    slot = {image: position for position, image in enumerate(order)}
    cams = [cameras[image] for image in order]
    radii = [float(c.fisheye_crop_radius or 0.0) for c in cams]
    centers = [c.center for c in cams if c.center is not None]
    # The crop radius stays fixed: changing it changes how many observations
    # are valid and makes the residual vector change length mid-fit.
    base_radius = float(np.median([r for r in radii if r > 0] or [1.0]))
    for camera in cameras.values():
        camera.fisheye_crop_radius = base_radius
    base = np.array([cfg.fisheye_a, cfg.fisheye_b, cfg.fisheye_c,
                     cfg.fisheye_factor,
                     float(np.median([c.focal for c in cams])),
                     float(np.median([p[0] for p in centers] or [cams[0].size[0] * 0.5])),
                     float(np.median([p[1] for p in centers] or [cams[0].size[1] * 0.5]))],
                    dtype=np.float64)
    x = np.zeros(7, dtype=np.float64)

    def evaluate(delta: np.ndarray) -> np.ndarray:
        values = base + delta
        for camera in cameras.values():
            camera.fisheye_distortion = tuple(float(v) for v in values[:3])
            camera.fisheye_factor = float(values[3])
            camera.focal = float(values[4])
            camera.center = (float(values[5]), float(values[6]))
        observations = _fisheye_observations(
            cameras, topo, cfg.manual_observation_weight)
        if known_ring_layout(cameras.keys(), cfg):
            # Fit the ring's lens from the ring observations only: the pole
            # and patch observations sit at the lens edge and, while their
            # viewpoint/pose is unresolved, dominate the robust cost and stop
            # the fit from taking any step.
            observations = [o for o in observations
                            if o.target < 6 and o.source < 6]
        return _fisheye_residuals(cams, observations, slot, weighted=False)

    residual = evaluate(x)
    initial_scale = max(1.0, float(np.median([c.focal for c in cams])))
    huber = max(0.5, cfg.ba_huber_delta_px) / initial_scale
    for _ in range(iterations):
        norms = np.linalg.norm(residual.reshape(-1, 3), axis=1)
        weights = np.minimum(1.0, huber / np.maximum(norms, 1e-12))
        sqrt_weights = np.sqrt(np.repeat(weights, 3))
        jacobian = np.zeros((len(residual), 7), dtype=np.float64)
        epsilon = 1e-5
        for parameter in range(7):
            step = np.zeros(7, dtype=np.float64)
            step[parameter] = epsilon
            jacobian[:, parameter] = (
                evaluate(x + step) - residual) / epsilon
        try:
            step, *_ = np.linalg.lstsq(
                jacobian * sqrt_weights[:, None], -residual * sqrt_weights,
                rcond=None)
        except np.linalg.LinAlgError:
            break
        accepted = False
        for _ in range(8):
            candidate = evaluate(x + step)
            if (np.linalg.norm(candidate * sqrt_weights)
                    < np.linalg.norm(residual * sqrt_weights)):
                x = x + step
                residual = candidate
                accepted = True
                break
            step *= 0.5
        if not accepted or np.linalg.norm(step) < 1e-7:
            break
    evaluate(x)
    return x


def bundle_adjust(cameras: Dict[int, Camera], topo: PanoramaTopology,
                  cfg: StitchConfig) -> BAReport:
    if cameras and next(iter(cameras.values())).projection == "circular_fisheye":
        if known_ring_layout(cameras.keys(), cfg):
            report = _bundle_adjust_known_layout(cameras, topo, cfg)
        else:
            report = _bundle_adjust_fisheye(cameras, topo, cfg)
        if cfg.fisheye_optimize_distortion:
            refine_lens_distortion(cameras, topo, cfg)
        return report
    order = sorted(cameras.keys())
    slot = {img: k for k, img in enumerate(order)}
    cams = [cameras[i] for i in order]
    obs = _collect_observations(topo, slot, cfg)
    prob = _Problem(cams, slot[topo.reference], obs, cfg)

    r = prob.residuals()
    norms_before = np.linalg.norm(r, axis=1)
    cost = prob.robust_cost(r)
    history = [cost]

    lam = 1e-3
    converged = False
    it = 0
    for it in range(1, cfg.ba_max_iters + 1):
        w = prob.weights(r)
        sw = np.sqrt(np.repeat(w, 2))
        J = prob.jacobian() * sw[:, None]
        rw = r.reshape(-1) * sw
        g = J.T @ rw
        JTJ = J.T @ J
        diag = np.diag(JTJ).copy()
        diag[diag < 1e-12] = 1e-12

        accepted = False
        for _ in range(12):
            try:
                step = np.linalg.solve(JTJ + lam * np.diag(diag), -g)
            except np.linalg.LinAlgError:
                lam *= 4.0
                continue
            snap = prob.snapshot()
            prob.retract(step)
            r_new = prob.residuals()
            cost_new = prob.robust_cost(r_new)
            if cost_new < cost:
                accepted = True
                rel = (cost - cost_new) / max(cost, 1e-30)
                r, cost = r_new, cost_new
                lam = max(lam / 3.0, 1e-12)
                history.append(cost)
                if rel < cfg.ba_ftol or np.linalg.norm(step) < cfg.ba_xtol:
                    converged = True
                break
            prob.restore(snap)
            lam *= 4.0
            if lam > 1e12:
                break
        if not accepted or converged:
            converged = converged or not accepted
            break

    norms_after = np.linalg.norm(prob.residuals(), axis=1)
    return BAReport(
        rms_before=float(np.sqrt(np.mean(norms_before ** 2))),
        rms_after=float(np.sqrt(np.mean(norms_after ** 2))),
        mean_before=float(np.mean(norms_before)),
        mean_after=float(np.mean(norms_after)),
        iterations=it,
        residual_norms_before=norms_before,
        residual_norms_after=norms_after,
        cost_history=history,
        converged=converged,
    )


@dataclasses.dataclass
class _FisheyeObs:
    target: int
    source: int
    target_rays: np.ndarray
    source_rays: np.ndarray
    weights: np.ndarray | None = None


def _fisheye_observations(cameras: Dict[int, Camera],
                          topo: PanoramaTopology,
                          manual_weight: float = 1.0) -> List[_FisheyeObs]:
    observations: List[_FisheyeObs] = []
    for (a, b), pm in sorted(topo.edges.items()):
        camera_a, camera_b = cameras[a], cameras[b]
        rays_a, valid_a = pixels_to_rays(
            pm.pts_i, camera_a.size, camera_a.focal, camera_a.center,
            camera_a.fisheye_factor, camera_a.fisheye_distortion,
            camera_a.fisheye_crop_radius)
        rays_b, valid_b = pixels_to_rays(
            pm.pts_j, camera_b.size, camera_b.focal, camera_b.center,
            camera_b.fisheye_factor, camera_b.fisheye_distortion,
            camera_b.fisheye_crop_radius)
        valid = valid_a & valid_b
        if valid.sum() < 3:
            continue
        manual_source_count = min(int(getattr(pm, "manual_count", 0)), len(valid))
        manual_count = int(valid[:manual_source_count].sum())
        weights = np.ones(int(valid.sum()), dtype=np.float64)
        if manual_count:
            weights[:manual_count] = max(1.0, float(manual_weight))
        observations.append(_FisheyeObs(a, b, rays_a[valid], rays_b[valid], weights))
        observations.append(_FisheyeObs(b, a, rays_b[valid], rays_a[valid], weights.copy()))
    return observations


def _fisheye_residuals(cameras: List[Camera], observations: List[_FisheyeObs],
                       slot: Dict[int, int], weighted: bool = True) -> np.ndarray:
    chunks = []
    for observation in observations:
        target = cameras[slot[observation.target]]
        source = cameras[slot[observation.source]]
        predicted = observation.source_rays @ (
            target.R.T @ source.R).T
        residual = predicted - observation.target_rays
        if weighted and observation.weights is not None:
            residual = residual * np.sqrt(observation.weights)[:, None]
        chunks.append(residual.reshape(-1))
    return (np.concatenate(chunks) if chunks else
            np.zeros(0, dtype=np.float64))


def _wrap_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def _bounded_rotation(rotation: np.ndarray, reference: np.ndarray,
                      max_angle_rad: float) -> np.ndarray:
    """Limit how far a fitted rotation may move from its reference pose.

    A pole frame owns the coverage of the whole cap, so its pose cannot be
    left completely free: a few degrees of tilt walks the lens circle off the
    pole and leaves a black hole that no blender can fill.  The fitted
    rotation is slerped toward the reference just enough to respect the
    bound, which keeps the yaw -- where the registration error actually lives
    -- while limiting the tilt.
    """
    delta = reference.T @ rotation
    vector = log_so3(delta)
    angle = float(np.linalg.norm(vector))
    if angle <= max_angle_rad or angle <= 1e-12:
        return rotation
    return reference @ exp_so3(vector * (max_angle_rad / angle))


def _fit_free_rotations(cameras_by_id: Dict[int, Camera],
                        topo: PanoramaTopology,
                        indices: List[int],
                        max_tilt_deg: float | None = None) -> None:
    """Fit full 3-DOF rotations for cameras against already-solved neighbours.

    The ring is solved under the panohead constraint (yaw plus a bounded
    tilt), which is right for six level frames.  The zenith, nadir and patch
    frames are not on that schedule: their tilt relative to the ring is a real
    unknown, and a yaw-only model cannot absorb it.  Fitting each of them
    freely against the fixed ring, using every correspondence it has, is both
    closed form and immune to the conditioning problems a numeric optimiser
    has when it is handed three loosely constrained parameters.
    """
    free = set(indices)
    for index in indices:
        camera = cameras_by_id.get(index)
        if camera is None:
            continue
        sources, targets = [], []
        for (a, b), pair in sorted(topo.edges.items()):
            if index not in (a, b):
                continue
            other = b if a == index else a
            if other in free or other not in cameras_by_id:
                continue
            self_points = pair.pts_i if a == index else pair.pts_j
            other_points = pair.pts_j if a == index else pair.pts_i
            self_rays, ok_self = pixels_to_rays(
                self_points, camera.size, camera.focal, camera.center,
                camera.fisheye_factor, camera.fisheye_distortion,
                camera.fisheye_crop_radius)
            other_camera = cameras_by_id[other]
            other_rays, ok_other = pixels_to_rays(
                other_points, other_camera.size, other_camera.focal,
                other_camera.center, other_camera.fisheye_factor,
                other_camera.fisheye_distortion,
                other_camera.fisheye_crop_radius)
            keep = ok_self & ok_other
            if int(keep.sum()) < 4:
                continue
            self_kept = self_rays[keep]
            other_kept = other_rays[keep]
            # Manual points are the photographer's evidence: on a nadir patch
            # they are usually the coin markers that say exactly where the
            # tripod stood.  Repeating them gives them a decisive say in the
            # fit without needing a weighted Kabsch implementation.
            manual = min(int(getattr(pair, "manual_count", 0)), len(self_kept))
            if manual:
                repeats = 12
                self_kept = np.vstack([self_kept]
                                      + [self_kept[:manual]] * repeats)
                other_kept = np.vstack([other_kept]
                                       + [other_kept[:manual]] * repeats)
            sources.append(self_kept)
            # Bring the neighbour's rays into the world frame with its own
            # solved rotation, so correspondences from several ring frames
            # can be stacked into one fit.
            targets.append(other_kept @ other_camera.R.T)
        if not sources:
            continue
        source = np.vstack(sources)
        target = np.vstack(targets)
        if len(source) < 6:
            continue
        fitted = kabsch_rotation(source, target)
        if max_tilt_deg is not None:
            fitted = _bounded_rotation(
                fitted, camera.R, np.radians(max_tilt_deg))
        camera.R = fitted


def _fit_patch_rotations(cameras_by_id: Dict[int, Camera],
                         topo: PanoramaTopology,
                         patch_start: int = 9) -> None:
    """Register handheld "correction" images against the solved panorama.

    A patch frame is not part of the capture rig: it is off the panohead, so
    its rotation about the vertical is arbitrary, and it may even be shot in
    the other sensor orientation.  Giving it parameters inside the global
    solve would let a single hand-held frame drag the ring.  Instead its
    rotation is fitted directly to a camera that is already solved, using the
    verified correspondences between them.
    """
    patches = [index for index in cameras_by_id if index >= patch_start]
    for index in patches:
        camera = cameras_by_id[index]
        best = None
        for (a, b), pair in sorted(topo.edges.items()):
            if index not in (a, b):
                continue
            other = b if a == index else a
            if other >= patch_start or other not in cameras_by_id:
                continue
            patch_points = pair.pts_i if a == index else pair.pts_j
            other_points = pair.pts_j if a == index else pair.pts_i
            patch_rays, valid_patch = pixels_to_rays(
                patch_points, camera.size, camera.focal, camera.center,
                camera.fisheye_factor, camera.fisheye_distortion,
                camera.fisheye_crop_radius)
            other_camera = cameras_by_id[other]
            other_rays, valid_other = pixels_to_rays(
                other_points, other_camera.size, other_camera.focal,
                other_camera.center, other_camera.fisheye_factor,
                other_camera.fisheye_distortion,
                other_camera.fisheye_crop_radius)
            keep = valid_patch & valid_other
            if int(keep.sum()) < 8:
                continue
            if best is None or int(keep.sum()) > best[0]:
                best = (int(keep.sum()), other, patch_rays[keep],
                        other_rays[keep])
        if best is None:
            continue
        _, other, patch_rays, other_rays = best
        relative = kabsch_rotation(patch_rays, other_rays)
        camera.R = cameras_by_id[other].R @ relative


def _bundle_adjust_known_layout(cameras_by_id: Dict[int, Camera],
                                topo: PanoramaTopology,
                                cfg: StitchConfig) -> BAReport:
    """Optimize the known portrait panohead capture without free 3-D drift.

    The generic fisheye optimizer has three rotation parameters per camera.
    That is mathematically too flexible for this capture: the six horizontal
    views are level and evenly spaced, while the last two views are deliberately
    polar.  The known-layout solve therefore keeps the six-image ring anchored
    to the capture schedule, while allowing each ring image a small bounded
    pitch/roll correction.  This is the same kind of small per-image correction
    finds even on a level panohead and prevents a residual lens or mount
    error from becoming sofa, planter, or roof ghosting.  Zenith/nadir keep
    their fixed polar axes and can rotate around those axes only when enabled.
    """
    order = sorted(cameras_by_id)
    slot = {image: index for index, image in enumerate(order)}
    cameras = [cameras_by_id[index] for index in order]
    all_observations = _fisheye_observations(
        cameras_by_id, topo, cfg.manual_observation_weight)
    observations = all_observations
    # Image 1 is the stable gauge for the explicit capture layout.  The
    # topology score can otherwise select a polar image as its reference and
    # let weak pole matches rotate the otherwise-good six-image baseline.
    reference = slot[0] if 0 in slot else slot[topo.reference]
    if any(image >= 6 for image in order):
        # The ring is the primary panorama.  Pole observations must not enter
        # this solve: they are patch images, and their weak/ambiguous matches
        # should never bend the sofa, doors, or floor in the six-image result.
        observations = [observation for observation in all_observations
                        if observation.target < 6
                        and observation.source < 6]
        yaw_slots = [slot[image] for image in order
                     if image < 6 and slot[image] != reference]
    else:
        yaw_slots = [index for index in range(len(cameras))
                     if index != reference]
    manual_tilt = any(
        int(getattr(pair, "manual_count", 0)) > 0
        for pair in topo.edges.values())
    complete_ring = set(order) >= set(range(6))
    # Do not wait for manual points before correcting the small, repeatable
    # pitch/roll residuals visible in the automatic baseline.  Image 1 remains
    # the rotation gauge; only images 2--6 are free to move relative to it.
    tilt_images = ([image for image in order
                    if image < 6 and slot[image] != reference]
                   if complete_ring else [])
    tilts = {image: [0.0, 0.0] for image in tilt_images}
    tilt_limit_deg = (cfg.manual_tilt_limit_deg if manual_tilt
                      else cfg.auto_tilt_limit_deg)
    tilt_prior_weight = (cfg.manual_tilt_prior_weight if manual_tilt
                         else cfg.auto_tilt_prior_weight)
    tilt_limit = np.radians(max(0.0, tilt_limit_deg))
    step_angle = np.radians(cfg.ring_step_deg)
    expected_yaws = {
        image: (step_angle * image
                + np.radians(cfg.ring_yaw_offsets_deg[image]))
        if image < 6 else (
            np.radians(cfg.polar_yaw_deg[0]) if image == 6 else
            np.radians(cfg.polar_yaw_deg[1]) if image == 7 else
            np.radians(cfg.polar_yaw_deg[1]) + np.pi if image == 8 else 0.0)
        for image in order
    }
    # The initializer already uses the known layout.  Keeping the state in
    # yaw form avoids reintroducing pitch/roll through finite-difference
    # updates, and gives the pole views a stable starting orientation.
    yaws = dict(expected_yaws)
    initial_scale = float(np.median([camera.focal for camera in cameras]))
    delta = max(0.5, cfg.ba_huber_delta_px) / max(initial_scale, 1.0)
    focal_parameter = bool(cfg.fisheye_optimize_focal)

    # Images from index 9 on are photographed off the panohead (the handheld
    # floor patch).  Their full orientation comes from their own matches, and
    # only a rotation about the world vertical is refined here.
    patch_start = 7 if cfg.capture_layout == "ring6_zenith_patch" else 9
    patch_images = [image for image in order if image >= patch_start]
    patch_basis = {image: cameras_by_id[image].R.copy() for image in patch_images}

    def set_poses() -> None:
        for image, camera in zip(order, cameras):
            if image in patch_basis:
                camera.R = _rot_y(yaws.get(image, 0.0)) @ patch_basis[image]
                continue
            pitch, roll = tilts.get(image, (0.0, 0.0))
            camera.R = layout_rotation(image, yaws[image], cfg, pitch, roll)

    def snapshot():
        return dict(yaws), {image: list(value) for image, value in tilts.items()}, [(camera.R.copy(), camera.focal)
                            for camera in cameras]

    def restore(saved) -> None:
        saved_yaws, saved_tilts, saved_cameras = saved
        yaws.clear()
        yaws.update(saved_yaws)
        tilts.clear()
        tilts.update({image: list(value) for image, value in saved_tilts.items()})
        for camera, (rotation, focal) in zip(cameras, saved_cameras):
            camera.R = rotation.copy()
            camera.focal = focal

    def retract(update: np.ndarray) -> None:
        for index, slot_index in enumerate(yaw_slots):
            image = order[slot_index]
            yaws[image] = _wrap_angle(yaws[image] + update[index])
        tilt_offset = len(yaw_slots)
        for index, image in enumerate(tilt_images):
            tilts[image][0] = float(np.clip(
                tilts[image][0] + update[tilt_offset + index * 2],
                -tilt_limit, tilt_limit))
            tilts[image][1] = float(np.clip(
                tilts[image][1] + update[tilt_offset + index * 2 + 1],
                -tilt_limit, tilt_limit))
        if focal_parameter:
            focal_index = len(yaw_slots) + 2 * len(tilt_images)
            focal = float(np.clip(
                cameras[0].focal + update[focal_index],
                initial_scale * 0.75, initial_scale * 1.25))
            for camera in cameras:
                camera.focal = focal
        set_poses()

    def prior_residuals() -> np.ndarray:
        if cfg.layout_yaw_prior_weight <= 0.0:
            return np.zeros(0, dtype=np.float64)
        # Keep the prior in the same unit (ray residual) as the image
        # observations.  It prevents a weak foliage match from changing a
        # known 60-degree panohead step by several degrees, without pretending
        # that every seam must have zero pixel noise.
        values = []
        for image in order:
            if image >= 6:
                continue
            error = _wrap_angle(yaws[image] - expected_yaws[image])
            values.extend((error * cfg.layout_yaw_prior_weight, 0.0, 0.0))
        for image in tilt_images:
            pitch, roll = tilts[image]
            values.extend((pitch * tilt_prior_weight, 0.0, 0.0))
            values.extend((roll * tilt_prior_weight, 0.0, 0.0))
        return np.asarray(values, dtype=np.float64)

    def image_residuals() -> np.ndarray:
        return _fisheye_residuals(cameras, observations, slot)

    def objective_residuals() -> np.ndarray:
        base = image_residuals()
        prior = prior_residuals()
        if not len(prior):
            return base
        return np.concatenate([base, prior])

    def robust_cost(residuals: np.ndarray) -> float:
        if not len(residuals):
            return 0.0
        norms = np.linalg.norm(residuals.reshape(-1, 3), axis=1)
        return float(np.sum(np.where(norms <= delta, norms ** 2,
                                     delta * (2.0 * norms - delta))))

    set_poses()
    # Keep the report honest for the complete layout: it includes the pole
    # observations, even though those observations are deliberately excluded
    # from the primary six-image ring solve below.
    base_before = _fisheye_residuals(
        cameras, all_observations, slot, weighted=False)
    residuals = objective_residuals()
    current_cost = robust_cost(residuals)
    history = [current_cost]
    converged = False
    iterations = 0
    if len(observations):
        for iterations in range(1, cfg.ba_max_iters + 1):
            norms = np.linalg.norm(residuals.reshape(-1, 3), axis=1)
            weights = np.minimum(1.0, delta / np.maximum(norms, 1e-12))
            weighted = np.sqrt(np.repeat(weights, 3))
            parameter_count = (len(yaw_slots) + 2 * len(tilt_images)
                               + int(focal_parameter))
            jacobian = np.zeros((len(residuals), parameter_count),
                                dtype=np.float64)
            epsilon = 1e-6
            for parameter in range(parameter_count):
                update = np.zeros(parameter_count, dtype=np.float64)
                update[parameter] = epsilon
                saved = snapshot()
                retract(update)
                plus = objective_residuals()
                restore(saved)
                retract(-update)
                minus = objective_residuals()
                restore(saved)
                jacobian[:, parameter] = (plus - minus) / (2.0 * epsilon)
            weighted_jacobian = jacobian * weighted[:, None]
            weighted_residuals = residuals * weighted
            normal = weighted_jacobian.T @ weighted_jacobian
            gradient = weighted_jacobian.T @ weighted_residuals
            damping = 1e-3
            accepted = False
            for _ in range(10):
                try:
                    step = np.linalg.solve(
                        normal + damping * np.diag(
                            np.maximum(np.diag(normal), 1e-9)),
                        -gradient)
                except np.linalg.LinAlgError:
                    damping *= 4.0
                    continue
                saved = snapshot()
                retract(step)
                candidate = objective_residuals()
                candidate_cost = robust_cost(candidate)
                if candidate_cost < current_cost:
                    relative = (current_cost - candidate_cost) / max(
                        current_cost, 1e-30)
                    residuals, current_cost = candidate, candidate_cost
                    history.append(current_cost)
                    accepted = True
                    if (relative < cfg.ba_ftol
                            or np.linalg.norm(step) < cfg.ba_xtol):
                        converged = True
                    break
                restore(saved)
                damping *= 4.0
            if not accepted or converged:
                converged = converged or not accepted
                break

    # Once the ring is stable, solve only the rotational phase of the two
    # polar images.  Their pitch/tilt remains the known zenith/nadir pose and
    # the ring cameras are never moved by these observations.
    polar_iterations = 0
    polar_converged = True
    polar_history: List[float] = []
    if (any(image >= 6 for image in order) and cfg.polar_optimize_yaw):
        polar_images = [image for image in order if image >= 6]
        polar_slots = [slot[image] for image in polar_images
                       if slot[image] != reference]
        # Any observation touching a polar camera belongs to this phase,
        # including polar-to-polar pairs.  The two nadir frames see the same
        # floor from opposite sides, and the photographer's coin control
        # points live exactly there; filtering to ring-polar only would throw
        # that evidence away.
        polar_observations = [observation for observation in all_observations
                              if (observation.target >= 6
                                  or observation.source >= 6)
                              and observation.target < patch_start
                              and observation.source < patch_start]
        if polar_slots and polar_observations:
            def polar_retract(update: np.ndarray) -> None:
                for parameter, slot_index in enumerate(polar_slots):
                    image = order[slot_index]
                    yaws[image] = _wrap_angle(
                        yaws[image] + update[parameter])
                set_poses()

            def polar_residuals() -> np.ndarray:
                return _fisheye_residuals(
                    cameras, polar_observations, slot)

            polar_residual = polar_residuals()
            polar_cost = robust_cost(polar_residual)
            polar_history = [polar_cost]
            polar_converged = False
            for polar_iterations in range(1, cfg.ba_max_iters + 1):
                norms = np.linalg.norm(
                    polar_residual.reshape(-1, 3), axis=1)
                weights = np.minimum(
                    1.0, delta / np.maximum(norms, 1e-12))
                weighted = np.sqrt(np.repeat(weights, 3))
                jacobian = np.zeros(
                    (len(polar_residual), len(polar_slots)),
                    dtype=np.float64)
                epsilon = 1e-6
                for parameter in range(len(polar_slots)):
                    update = np.zeros(len(polar_slots), dtype=np.float64)
                    update[parameter] = epsilon
                    saved = snapshot()
                    polar_retract(update)
                    plus = polar_residuals()
                    restore(saved)
                    polar_retract(-update)
                    minus = polar_residuals()
                    restore(saved)
                    jacobian[:, parameter] = (
                        plus - minus) / (2.0 * epsilon)
                weighted_jacobian = jacobian * weighted[:, None]
                weighted_residual = polar_residual * weighted
                normal = weighted_jacobian.T @ weighted_jacobian
                gradient = weighted_jacobian.T @ weighted_residual
                damping = 1e-3
                accepted = False
                for _ in range(10):
                    try:
                        step = np.linalg.solve(
                            normal + damping * np.diag(
                                np.maximum(np.diag(normal), 1e-9)),
                            -gradient)
                    except np.linalg.LinAlgError:
                        damping *= 4.0
                        continue
                    saved = snapshot()
                    polar_retract(step)
                    candidate = polar_residuals()
                    candidate_cost = robust_cost(candidate)
                    if candidate_cost < polar_cost:
                        relative = (polar_cost - candidate_cost) / max(
                            polar_cost, 1e-30)
                        polar_residual, polar_cost = candidate, candidate_cost
                        polar_history.append(polar_cost)
                        accepted = True
                        if (relative < cfg.ba_ftol
                                or np.linalg.norm(step) < cfg.ba_xtol):
                            polar_converged = True
                        break
                    restore(saved)
                    damping *= 4.0
                if not accepted or polar_converged:
                    polar_converged = polar_converged or not accepted
                    break
            history.extend(polar_history)
            iterations = max(iterations, polar_iterations)
            converged = converged and polar_converged

    _fit_patch_rotations(cameras_by_id, topo, patch_start)
    # set_poses() rebuilds every pose from its basis, so the fitted patch
    # rotations have to become the new basis before it runs; otherwise the
    # registration is silently thrown away and the patch keeps the seed pose.
    for image in patch_images:
        patch_basis[image] = cameras_by_id[image].R.copy()
    set_poses()
    # The pole frames and the patch are then fitted freely against the solved
    # ring.  A yaw-only pole model leaves 33 px of median residual on the
    # house-terrace set; a free 3-DOF fit against the same correspondences
    # reports 5.7 px, with the ring unchanged.
    # All three pole frames are fitted freely.  The zenith was previously left
    # on its constrained pose because freeing it opened a hole in the cap.
    # Measured again with 2 MP detection and working masks, the constraint was
    # costing far more than coverage: the zenith's own pairs sat at 51.3 px
    # median, which is what put a step across every rafter, and freeing it
    # brings them to 3.8 px.  The cost is a hairline of uncovered pixels in the
    # top rows, which the pole closure now absorbs, so the ceiling registers
    # and the cap closes.
    # The reference project for this capture puts the second nadir frame at pitch
    # -85.0 degrees, five degrees off the pole, with a large roll.  A 3-degree
    # allowance cannot represent that, so the pole stays misregistered and its
    # floor/ceiling patch is soft.  The bound is only a guard against a false
    # match taking the frame for a walk; the free fit still minimises all of
    # its observations.
    _fit_free_rotations(cameras_by_id, topo,
                        [image for image in order if 6 <= image < patch_start],
                        max_tilt_deg=10.0)
    # Patches are fitted afterwards so they can use the pole frames as well as
    # the ring; fitting them together with the poles would hide one free
    # camera behind another and lose the nadir-to-patch correspondences.
    _fit_free_rotations(cameras_by_id, topo,
                        [image for image in order if image >= patch_start])
    base_after = _fisheye_residuals(
        cameras, all_observations, slot, weighted=False)
    before_px = (np.linalg.norm(base_before.reshape(-1, 3), axis=1)
                 * initial_scale)
    after_px = (np.linalg.norm(base_after.reshape(-1, 3), axis=1)
                * float(np.median([camera.focal for camera in cameras])))
    return BAReport(
        rms_before=float(np.sqrt(np.mean(before_px ** 2)))
        if len(before_px) else 0.0,
        rms_after=float(np.sqrt(np.mean(after_px ** 2)))
        if len(after_px) else 0.0,
        mean_before=float(np.mean(before_px)) if len(before_px) else 0.0,
        mean_after=float(np.mean(after_px)) if len(after_px) else 0.0,
        iterations=iterations,
        residual_norms_before=before_px,
        residual_norms_after=after_px,
        cost_history=history,
        converged=converged,
    )


def _bundle_adjust_fisheye(cameras_by_id: Dict[int, Camera],
                           topo: PanoramaTopology,
                           cfg: StitchConfig) -> BAReport:
    order = sorted(cameras_by_id)
    slot = {image: index for index, image in enumerate(order)}
    cameras = [cameras_by_id[index] for index in order]
    observations = _fisheye_observations(
        cameras_by_id, topo, cfg.manual_observation_weight)
    reference = slot[topo.reference]
    rot_slots = [index for index in range(len(cameras)) if index != reference]
    initial_scale = float(np.median([camera.focal for camera in cameras]))
    delta = max(0.5, cfg.ba_huber_delta_px) / max(initial_scale, 1.0)
    focal_parameter = True

    def snapshot():
        return [(camera.R.copy(), camera.focal) for camera in cameras]

    def restore(saved):
        for camera, (rotation, focal) in zip(cameras, saved):
            camera.R = rotation.copy()
            camera.focal = focal

    def retract(step):
        for index, slot_index in enumerate(rot_slots):
            cameras[slot_index].R = cameras[slot_index].R @ exp_so3(
                step[index * 3:index * 3 + 3])
        if focal_parameter:
            focal = float(np.clip(
                cameras[0].focal + step[-1],
                initial_scale * 0.5, initial_scale * 2.0))
            for camera in cameras:
                camera.focal = focal

    def robust_cost(residuals):
        norms = np.linalg.norm(residuals.reshape(-1, 3), axis=1)
        return float(np.sum(np.where(norms <= delta, norms ** 2,
                                     delta * (2.0 * norms - delta))))

    residuals = _fisheye_residuals(cameras, observations, slot)
    unweighted_before = _fisheye_residuals(
        cameras, observations, slot, weighted=False)
    norms_before = np.linalg.norm(unweighted_before.reshape(-1, 3), axis=1)
    current_cost = robust_cost(residuals)
    history = [current_cost]
    converged = False
    iterations = 0
    for iterations in range(1, cfg.ba_max_iters + 1):
        norms = np.linalg.norm(residuals.reshape(-1, 3), axis=1)
        weights = np.minimum(1.0, delta / np.maximum(norms, 1e-12))
        weighted = np.sqrt(np.repeat(weights, 3))
        parameter_count = len(rot_slots) * 3 + int(focal_parameter)
        jacobian = np.zeros((len(residuals), parameter_count), dtype=np.float64)
        epsilon = 1e-6
        for parameter in range(parameter_count):
            step = np.zeros(parameter_count, dtype=np.float64)
            step[parameter] = epsilon
            saved = snapshot()
            retract(step)
            plus = _fisheye_residuals(cameras, observations, slot)
            restore(saved)
            retract(-step)
            minus = _fisheye_residuals(cameras, observations, slot)
            restore(saved)
            jacobian[:, parameter] = (plus - minus) / (2.0 * epsilon)
        weighted_jacobian = jacobian * weighted[:, None]
        weighted_residuals = residuals * weighted
        normal = weighted_jacobian.T @ weighted_jacobian
        gradient = weighted_jacobian.T @ weighted_residuals
        damping = 1e-3
        accepted = False
        for _ in range(10):
            try:
                step = np.linalg.solve(
                    normal + damping * np.diag(
                        np.maximum(np.diag(normal), 1e-9)),
                    -gradient)
            except np.linalg.LinAlgError:
                damping *= 4.0
                continue
            saved = snapshot()
            retract(step)
            candidate = _fisheye_residuals(cameras, observations, slot)
            candidate_cost = robust_cost(candidate)
            if candidate_cost < current_cost:
                relative = (current_cost - candidate_cost) / max(
                    current_cost, 1e-30)
                residuals, current_cost = candidate, candidate_cost
                history.append(current_cost)
                accepted = True
                if relative < cfg.ba_ftol or np.linalg.norm(step) < cfg.ba_xtol:
                    converged = True
                break
            restore(saved)
            damping *= 4.0
        if not accepted or converged:
            converged = converged or not accepted
            break

    unweighted_after = _fisheye_residuals(
        cameras, observations, slot, weighted=False)
    norms_after = np.linalg.norm(unweighted_after.reshape(-1, 3), axis=1)
    scale = float(np.median([camera.focal for camera in cameras]))
    before_px = norms_before * initial_scale
    after_px = norms_after * scale
    return BAReport(
        rms_before=float(np.sqrt(np.mean(before_px ** 2)))
        if len(before_px) else 0.0,
        rms_after=float(np.sqrt(np.mean(after_px ** 2)))
        if len(after_px) else 0.0,
        mean_before=float(np.mean(before_px)) if len(before_px) else 0.0,
        mean_after=float(np.mean(after_px)) if len(after_px) else 0.0,
        iterations=iterations,
        residual_norms_before=before_px,
        residual_norms_after=after_px,
        cost_history=history,
        converged=converged,
    )
