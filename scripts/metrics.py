"""Position metrics for comparing predicted 3D joints with ground truth.

All functions take arrays of shape (frames, joints, 3) in METRES and return
errors in MILLIMETRES, the unit used in HSMR, Fast SAM 3D Body and OpenCapBench.

    mpjpe             Mean Per-Joint Position Error after lining up the pelvis (root)
    pa_mpjpe          the same after Procrustes alignment (best shift + rotation + scale)
    per_joint_error   the error of every joint separately, for finding which joints fail
    acceleration      second derivative over time of angles or joints (used by the two below)
    jitter            how much a signal shakes: mean size of its acceleration
    accel_error       jitter compared with the reference: mean |a_pred - a_ref|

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


# ----------------------------------------------------------------- temporal jitter
# A single-image model treats every frame on its own, so its output can shake from
# frame to frame even when the real movement is smooth. Shaking shows up as large
# ACCELERATION (second derivative over time). Real movement has some acceleration too,
# so the fair number is the acceleration ERROR: how far the predicted acceleration is
# from the reference's, frame by frame (the "Accel" metric of video pose papers).
#
# Units: angles in degrees -> deg/s^2; joints in METRES -> mm/s^2 (same mm as MPJPE).
# Frames do not have to be consecutive (e.g. every 5th frame was evaluated): only
# triplets of evenly spaced frames are used, with the real time step. Compare models
# only on the same frames, because a larger step smooths the acceleration.


def _times(n: int, fps: float, frame_idx) -> np.ndarray:
    idx = np.arange(n) if frame_idx is None else np.asarray(frame_idx, float)
    if len(idx) != n:
        raise ValueError(f"frame_idx has {len(idx)} entries for {n} frames")
    return idx / float(fps)


def acceleration(x: np.ndarray, fps: float, frame_idx=None) -> np.ndarray:
    """Second derivative over time along axis 0, for evenly spaced frame triplets.

    x: (frames,) angles, or (frames, joints, 3) positions. Returns the acceleration at
    every middle frame of an evenly spaced triplet (shape (k,) or (k, joints, 3)).
    NaN frames give NaN accelerations, which the metrics below ignore.
    """
    x = np.asarray(x, float)
    t = _times(len(x), fps, frame_idx)
    if len(x) < 3:
        return x[:0]
    dt1, dt2 = np.diff(t)[:-1], np.diff(t)[1:]
    even = np.isclose(dt1, dt2) & (dt1 > 0)
    dt = dt1[even].reshape((-1,) + (1,) * (x.ndim - 1))
    i = np.flatnonzero(even)
    return (x[i + 2] - 2 * x[i + 1] + x[i]) / dt ** 2


def _size(a: np.ndarray) -> np.ndarray:
    """Magnitude per sample: |a| for angles, vector length (in mm) for 3D joints."""
    return np.abs(a) if a.ndim == 1 else 1000.0 * np.linalg.norm(a, axis=-1)


def jitter(x: np.ndarray, fps: float, frame_idx=None) -> float:
    """Mean size of the acceleration (deg/s^2 for angles, mm/s^2 for joints in metres)."""
    return float(np.nanmean(_size(acceleration(x, fps, frame_idx))))


def accel_error(pred: np.ndarray, gt: np.ndarray, fps: float, frame_idx=None) -> float:
    """Mean |acceleration(pred) - acceleration(gt)|: 0 if the prediction moves like the reference.

    For angles, pass unwrapped degrees (no jumps between +180 and -180).
    """
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    if pred.shape != gt.shape:
        raise ValueError(f"shapes differ: {pred.shape} vs {gt.shape}")
    return float(np.nanmean(_size(acceleration(pred, fps, frame_idx) - acceleration(gt, fps, frame_idx))))
