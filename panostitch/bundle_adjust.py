from __future__ import annotations

import dataclasses
from typing import Dict, List, Tuple

import numpy as np

from .camera import Camera
from .config import StitchConfig
from .geometry import exp_so3
from .fisheye import pixels_to_rays
from .match_graph import PanoramaTopology


@dataclasses.dataclass
class _EdgeObs:
    t: int
    s: int
    x_t: np.ndarray
    x_s: np.ndarray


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
        obs.append(_EdgeObs(t=slot[a], s=slot[b], x_t=pi, x_s=pj))
        obs.append(_EdgeObs(t=slot[b], s=slot[a], x_t=pj, x_s=pi))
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


def bundle_adjust(cameras: Dict[int, Camera], topo: PanoramaTopology,
                  cfg: StitchConfig) -> BAReport:
    if cameras and next(iter(cameras.values())).projection == "circular_fisheye":
        return _bundle_adjust_fisheye(cameras, topo, cfg)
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


def _fisheye_observations(cameras: Dict[int, Camera],
                          topo: PanoramaTopology) -> List[_FisheyeObs]:
    observations: List[_FisheyeObs] = []
    for (a, b), pm in sorted(topo.edges.items()):
        camera_a, camera_b = cameras[a], cameras[b]
        rays_a, valid_a = pixels_to_rays(
            pm.pts_i, camera_a.size, camera_a.focal, camera_a.center,
            camera_a.fisheye_factor)
        rays_b, valid_b = pixels_to_rays(
            pm.pts_j, camera_b.size, camera_b.focal, camera_b.center,
            camera_b.fisheye_factor)
        valid = valid_a & valid_b
        if valid.sum() < 3:
            continue
        observations.append(_FisheyeObs(a, b, rays_a[valid], rays_b[valid]))
        observations.append(_FisheyeObs(b, a, rays_b[valid], rays_a[valid]))
    return observations


def _fisheye_residuals(cameras: List[Camera], observations: List[_FisheyeObs],
                       slot: Dict[int, int]) -> np.ndarray:
    chunks = []
    for observation in observations:
        target = cameras[slot[observation.target]]
        source = cameras[slot[observation.source]]
        predicted = observation.source_rays @ (
            target.R.T @ source.R).T
        chunks.append((predicted - observation.target_rays).reshape(-1))
    return (np.concatenate(chunks) if chunks else
            np.zeros(0, dtype=np.float64))


def _bundle_adjust_fisheye(cameras_by_id: Dict[int, Camera],
                           topo: PanoramaTopology,
                           cfg: StitchConfig) -> BAReport:
    order = sorted(cameras_by_id)
    slot = {image: index for index, image in enumerate(order)}
    cameras = [cameras_by_id[index] for index in order]
    observations = _fisheye_observations(cameras_by_id, topo)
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
    norms_before = np.linalg.norm(residuals.reshape(-1, 3), axis=1)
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

    norms_after = np.linalg.norm(residuals.reshape(-1, 3), axis=1)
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
