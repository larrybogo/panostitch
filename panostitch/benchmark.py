from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import StitchConfig
from .geometry import angular_distance_deg, project_to_so3
from .image_io import imwrite
from .match_graph import PanoramaTopology, edge_homography
from .metrics import image_gradient_level, seam_visibility, ssim
from .project import scaled_camera, uv_from_rays, warp_image
from .stitcher import PanoStitcher, StitchResult

MAX_CHAIN_CANVAS = 14000


def _pano_consistency(result: StitchResult, surface: str) -> Tuple[float, float]:
    errs = []
    s = result.surface_scale
    for (a, b), pm in result.topology.edges.items():
        ca, cb = result.cameras[a], result.cameras[b]
        da = (ca.R @ np.linalg.inv(ca.K) @ np.hstack(
            [pm.pts_i, np.ones((len(pm.pts_i), 1))]).T).T
        db = (cb.R @ np.linalg.inv(cb.K) @ np.hstack(
            [pm.pts_j, np.ones((len(pm.pts_j), 1))]).T).T
        tc = float(np.arctan2(ca.R[0, 2], ca.R[2, 2]))
        ua, va = uv_from_rays(da, s, surface, tc)
        ub, vb = uv_from_rays(db, s, surface, tc)
        errs.append(np.hypot(ua - ub, va - vb))
    e = np.concatenate(errs)
    return float(e.mean()), float(np.sqrt((e ** 2).mean()))


def _overlap_ssim_ours(result: StitchResult, images: List[np.ndarray],
                       surface: str, megapix: float = 0.3) -> float:
    vals = []
    warps = {}
    med_f = result.surface_scale
    for idx, cam in result.cameras.items():
        img = images[idx]
        sf = min(1.0, np.sqrt(megapix * 1e6 / (img.shape[0] * img.shape[1])))
        small = cv2.resize(img, None, fx=sf, fy=sf) if sf < 1 else img
        c = scaled_camera(cam, small.shape[1] / img.shape[1])
        warps[idx] = warp_image(small, c, med_f * sf, surface)
    for (a, b) in result.topology.edges:
        wa, wb = warps[a], warps[b]
        ov = _overlap(wa.corner, wa.mask, wb.corner, wb.mask)
        if ov is None:
            continue
        sa, sb, both = ov
        if both.sum() < 400:
            continue
        ga = cv2.cvtColor(wa.image[sa], cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(wb.image[sb], cv2.COLOR_BGR2GRAY)
        vals.append(ssim(ga, gb, both.astype(np.uint8)))
    return float(np.mean(vals)) if vals else float("nan")


def _overlap(ca, ma, cb, mb):
    ax, ay = ca
    bx, by = cb
    ah, aw = ma.shape
    bh, bw = mb.shape
    x0, x1 = max(ax, bx), min(ax + aw, bx + bw)
    y0, y1 = max(ay, by), min(ay + ah, by + bh)
    if x0 >= x1 or y0 >= y1:
        return None
    sa = (slice(y0 - ay, y1 - ay), slice(x0 - ax, x1 - ax))
    sb = (slice(y0 - by, y1 - by), slice(x0 - bx, x1 - bx))
    both = (ma[sa] > 0) & (mb[sb] > 0)
    return sa, sb, both


def run_chain_baseline(images: List[np.ndarray], topo: PanoramaTopology
                       ) -> Optional[dict]:
    M: Dict[int, np.ndarray] = {topo.reference: np.eye(3)}
    for parent, child in topo.tree_edges:
        M[child] = M[parent] @ edge_homography(topo, parent, child)

    all_pts = []
    for idx, Mi in M.items():
        h, w = images[idx].shape[:2]
        c = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
        p = cv2.perspectiveTransform(c.reshape(-1, 1, 2), Mi).reshape(-1, 2)
        all_pts.append(p)
    all_pts = np.concatenate(all_pts)
    x0, y0 = np.floor(all_pts.min(axis=0)).astype(int)
    x1, y1 = np.ceil(all_pts.max(axis=0)).astype(int)
    W, H = x1 - x0, y1 - y0
    if W > MAX_CHAIN_CANVAS or H > MAX_CHAIN_CANVAS or W <= 0 or H <= 0:
        return dict(failed=True, canvas=(int(W), int(H)))

    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W), np.float32)
    best_w = np.zeros((H, W), np.float32)
    label = np.full((H, W), -1, np.int32)
    for idx, Mi in M.items():
        img = images[idx]
        warped = cv2.warpPerspective(img, T @ Mi, (W, H))
        mask = cv2.warpPerspective(
            np.full(img.shape[:2], 255, np.uint8), T @ Mi, (W, H),
            flags=cv2.INTER_NEAREST)

        dist = cv2.distanceTransform((mask > 0).astype(np.uint8),
                                     cv2.DIST_L2, 3)
        acc += warped.astype(np.float32) * dist[..., None]
        wsum += dist
        better = dist > best_w
        label[better] = idx
        best_w = np.maximum(best_w, dist)
    pano = (acc / np.maximum(wsum[..., None], 1e-6)).astype(np.uint8)
    label[wsum <= 0] = -1

    errs = []
    for (a, b), pm in topo.edges.items():
        pa = cv2.perspectiveTransform(
            pm.pts_i.astype(np.float64).reshape(-1, 1, 2), M[a]).reshape(-1, 2)
        pb = cv2.perspectiveTransform(
            pm.pts_j.astype(np.float64).reshape(-1, 1, 2), M[b]).reshape(-1, 2)
        errs.append(np.linalg.norm(pa - pb, axis=1))
    e = np.concatenate(errs)

    sf = min(1.0, 1500.0 / max(W, H))
    vals = []
    small = {idx: cv2.warpPerspective(
        images[idx], np.diag([sf, sf, 1.0]) @ T @ M[idx],
        (int(W * sf), int(H * sf))) for idx in M}
    smask = {idx: cv2.warpPerspective(
        np.full(images[idx].shape[:2], 255, np.uint8),
        np.diag([sf, sf, 1.0]) @ T @ M[idx],
        (int(W * sf), int(H * sf)), flags=cv2.INTER_NEAREST) for idx in M}
    for (a, b) in topo.edges:
        both = (smask[a] > 0) & (smask[b] > 0)
        if both.sum() < 400:
            continue
        ga = cv2.cvtColor(small[a], cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(small[b], cv2.COLOR_BGR2GRAY)
        vals.append(ssim(ga, gb, both.astype(np.uint8)))

    return dict(
        failed=False, pano=pano, label=label, canvas=(int(W), int(H)),
        consistency_mean=float(e.mean()),
        consistency_rms=float(np.sqrt((e ** 2).mean())),
        overlap_ssim=float(np.mean(vals)) if vals else float("nan"),
    )


def score_against_gt(result: StitchResult, gt_path: str) -> Optional[dict]:
    if not os.path.exists(gt_path):
        return None
    with open(gt_path) as f:
        gt = json.load(f)
    R_gt = {k: np.array(im["R"]) for k, im in enumerate(gt["images"])}
    f_gt = float(gt["focal"])

    kept = [k for k in result.topology.kept if k in R_gt]
    if len(kept) < 2:
        return None

    S = sum(R_gt[k] @ result.cameras[k].R.T for k in kept)
    R_g = project_to_so3(S)
    rot_errs = [angular_distance_deg(R_g @ result.cameras[k].R, R_gt[k])
                for k in kept]
    f_errs = [abs(result.cameras[k].focal - f_gt) / f_gt * 100 for k in kept]

    alien = {k for k, im in enumerate(gt["images"]) if im.get("alien")}
    rejected_ok = alien.issubset(set(result.topology.rejected)) if alien else None
    return dict(
        mean_rot_err_deg=float(np.mean(rot_errs)),
        max_rot_err_deg=float(np.max(rot_errs)),
        mean_focal_err_pct=float(np.mean(f_errs)),
        outlier_rejected=rejected_ok,
    )


def _fmt(x, unit="") -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return ("nan" if np.isnan(x) else f"{x:.2f}{unit}")
    return f"{x}{unit}"


def run_benchmark(input_dir: str, out_dir: str, cfg: StitchConfig) -> None:
    from .cli import load_images

    os.makedirs(out_dir, exist_ok=True)
    images = load_images(input_dir)

    cfg_run = StitchConfig(**{**cfg.__dict__, "save_diagnostics": False})
    t0 = time.perf_counter()
    result = PanoStitcher(cfg_run).stitch(images)
    t_ours = time.perf_counter() - t0
    imwrite(os.path.join(out_dir, "pano_ours.png"), result.panorama)
    cons_mean, cons_rms = _pano_consistency(result, cfg_run.surface)
    seam_ours = seam_visibility(result.panorama, result.label_map)
    grad_ours = image_gradient_level(result.panorama, result.label_map)
    ssim_ours = _overlap_ssim_ours(result, images, cfg_run.surface)

    t0 = time.perf_counter()
    chain = run_chain_baseline(images, result.topology)
    t_chain = time.perf_counter() - t0
    chain_ok = chain is not None and not chain["failed"]
    if chain_ok:
        imwrite(os.path.join(out_dir, "pano_chain.png"), chain["pano"])
        seam_chain = seam_visibility(chain["pano"], chain["label"])
        grad_chain = image_gradient_level(chain["pano"], chain["label"])
    else:
        seam_chain = grad_chain = float("nan")

    t0 = time.perf_counter()
    st = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    status, cv_pano = st.stitch(images)
    t_cv = time.perf_counter() - t0
    cv_ok = status == cv2.Stitcher_OK
    if cv_ok:
        imwrite(os.path.join(out_dir, "pano_cv2.png"), cv_pano)

    gt = score_against_gt(result, os.path.join(input_dir, "ground_truth.json"))
    r = result.ba_report

    from_chain = (lambda key: chain[key]) if chain_ok else (lambda key: None)
    if chain_ok:
        chain_status = "yes"
    elif chain is not None:
        chain_status = f"no (canvas {chain['canvas']})"
    else:
        chain_status = "no"
    cv_status = "yes" if cv_ok else f"no (status {status})"

    lines = [
        f"# Benchmark - {os.path.basename(os.path.abspath(input_dir))}",
        "",
        f"- images: {len(images)}, kept: {len(result.topology.kept)}, "
        f"rejected: {result.topology.rejected or 'none'}",
        f"- BA: rms {r.rms_before:.2f}px -> {r.rms_after:.2f}px "
        f"({r.iterations} LM iterations)",
        "",
        "| metric | ours | chain | cv2.Stitcher |",
        "|---|---|---|---|",
        f"| runtime (s) | {t_ours:.1f} | {t_chain:.1f} | {t_cv:.1f} |",
        f"| succeeded | yes | {chain_status} | {cv_status} |",
        f"| consistency mean (px) | {cons_mean:.2f} | "
        f"{_fmt(from_chain('consistency_mean'))} | n/a |",
        f"| consistency rms (px) | {cons_rms:.2f} | "
        f"{_fmt(from_chain('consistency_rms'))} | n/a |",
        f"| seam visibility | {_fmt(seam_ours)} | {_fmt(seam_chain)} | n/a |",
        f"| (scene gradient level) | {_fmt(grad_ours)} | {_fmt(grad_chain)} | n/a |",
        f"| overlap SSIM | {_fmt(ssim_ours)} | "
        f"{_fmt(from_chain('overlap_ssim'))} | n/a |",
    ]
    if gt:
        lines += [
            "",
            "## vs ground truth (synthetic)",
            f"- mean rotation error: {gt['mean_rot_err_deg']:.3f} deg "
            f"(max {gt['max_rot_err_deg']:.3f})",
            f"- mean focal error: {gt['mean_focal_err_pct']:.2f} %",
        ]
        if gt["outlier_rejected"] is not None:
            lines.append(
                f"- alien image rejected: {'YES' if gt['outlier_rejected'] else 'NO'}")
    lines += [
        "",
        "## notes",
        "- consistency: distance in output space between the two projections "
        "of each verified inlier match; cv2.Stitcher does not expose its "
        "cameras, so it cannot be computed there.",
        "- seam visibility: mean intensity step across seam pixels; compare "
        "against the scene gradient level line below it - equal means the "
        "seam is as invisible as the texture allows.",
        "- chain baseline uses the same features, matches and spanning tree "
        "as ours; only the geometry (plane vs rotation model) and blending "
        "(feather vs seam+multiband) differ.",
    ]
    report = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "REPORT.md"), "w") as f:
        f.write(report)
    print(report)
    print(f"outputs -> {out_dir}/")
