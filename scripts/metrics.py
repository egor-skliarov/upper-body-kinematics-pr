"""Position metrics for comparing predicted 3D joints with ground truth.

All functions take arrays of shape (frames, joints, 3) in METRES and return
errors in MILLIMETRES, the unit used in HSMR, Fast SAM 3D Body and OpenCapBench.

    mpjpe             Mean Per-Joint Position Error after lining up the pelvis (root)
    pa_mpjpe          the same after Procrustes alignment (best shift + rotation + scale)
    per_joint_error   the error of every joint separately, for finding which joints fail

Why two versions:
    Each model predicts the body in its own camera/world frame, so raw positions
    are never in the same place as the ground truth. MPJPE removes only the
    position offset (both skeletons are moved so their pelvis sits at 0); it still
    punishes a body that is leaning or turned the wrong way. PA-MPJPE also removes
    rotation and overall size, so it only measures whether the *pose* (the shape
    of the body) is right. Papers report both; PA-MPJPE is always the smaller one.
"""
from __future__ import annotations

import numpy as np


def _check(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    if pred.shape != gt.shape or pred.ndim != 3 or pred.shape[-1] != 3:
        raise ValueError(f"expected two (frames, joints, 3) arrays of the same shape, got {pred.shape} and {gt.shape}")
    return pred, gt


def root_align(pred: np.ndarray, gt: np.ndarray, root: int | list[int] = 0) -> tuple[np.ndarray, np.ndarray]:
    """Move both skeletons so their root joint sits at the origin in every frame.

    `root` can be one joint index (e.g. the pelvis) or a list whose mean is used
    (e.g. [left_hip, right_hip] when a model has no pelvis joint).
    """
    pred, gt = _check(pred, gt)
    idx = np.atleast_1d(root)
    return (pred - pred[:, idx].mean(axis=1, keepdims=True),
            gt - gt[:, idx].mean(axis=1, keepdims=True))


def procrustes_align(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Shift, rotate and scale `pred` (per frame) to fit `gt` as closely as possible.

    This is the standard similarity Procrustes / Umeyama solution: centre both
    point sets, find the best rotation with an SVD, then the best scale. A
    reflection is never allowed (a mirrored body is a wrong answer, not a fit).
    """
    pred, gt = _check(pred, gt)
    mu_p, mu_g = pred.mean(axis=1, keepdims=True), gt.mean(axis=1, keepdims=True)
    p, g = pred - mu_p, gt - mu_g
    h = np.einsum("nji,njk->nik", p, g)                    # 3x3 cross-covariance per frame
    u, s, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(np.einsum("nij,njk->nik", u, vt)))
    fix = np.ones_like(s)
    fix[:, -1] = d                                          # flip the last axis if SVD gave a reflection
    r = np.einsum("nij,nj,njk->nik", u, fix, vt)            # rotation such that p @ r ~ g
    scale = (s * fix).sum(axis=1) / np.clip((p ** 2).sum(axis=(1, 2)), 1e-12, None)
    return scale[:, None, None] * np.einsum("nji,nik->njk", p, r) + mu_g


def per_joint_error(pred: np.ndarray, gt: np.ndarray, root: int | list[int] = 0,
                    procrustes: bool = False) -> np.ndarray:
    """Distance in mm for every frame and joint, shape (frames, joints)."""
    if procrustes:
        pred, gt = _check(pred, gt)
        pred = procrustes_align(pred, gt)
    else:
        pred, gt = root_align(pred, gt, root)
    return 1000.0 * np.linalg.norm(pred - gt, axis=-1)


def mpjpe(pred: np.ndarray, gt: np.ndarray, root: int | list[int] = 0) -> float:
    """Mean Per-Joint Position Error in mm, after lining up the root joint."""
    return float(per_joint_error(pred, gt, root=root).mean())


def pa_mpjpe(pred: np.ndarray, gt: np.ndarray) -> float:
    """Procrustes-Aligned MPJPE in mm: error left after the best shift, rotation and scale."""
    return float(per_joint_error(pred, gt, procrustes=True).mean())
