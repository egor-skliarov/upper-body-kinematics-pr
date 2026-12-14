"""Sanity tests for scripts/metrics.py on made-up skeletons where the answer is known.

Run from the repo root:  python -m pytest tests/test_metrics.py -v
(or without pytest:      python tests/test_metrics.py)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import metrics  # noqa: E402

RNG = np.random.default_rng(0)
GT = RNG.normal(0, 0.3, size=(4, 17, 3))   # 4 frames, 17 joints, metres


def rot(axis, deg):
    a = np.radians(deg)
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def close(a, b, tol=1e-6):
    assert abs(a - b) < tol, f"got {a}, expected {b}"


def test_identical_is_zero():
    close(metrics.mpjpe(GT, GT), 0)
    close(metrics.pa_mpjpe(GT, GT), 0)


def test_one_joint_off_by_10mm():
    pred = GT.copy()
    pred[:, 5, 0] += 0.010                        # joint 5 moved 10 mm (root is joint 0)
    close(metrics.mpjpe(pred, GT), 10 / 17)       # one of 17 joints wrong by 10 mm
    err = metrics.per_joint_error(pred, GT)
    close(err[:, 5].mean(), 10)
    close(err[:, 0].mean(), 0)


def test_whole_body_shift_is_removed():
    pred = GT + np.array([0.5, -0.2, 3.0])        # different camera position
    close(metrics.mpjpe(pred, GT), 0)
    close(metrics.pa_mpjpe(pred, GT), 0)


def test_rotation_and_scale_only_removed_by_pa():
    pred = 1.1 * GT @ rot([1, 2, 3], 30).T + 0.4  # bigger, turned, moved
    assert metrics.mpjpe(pred, GT) > 50           # plain MPJPE sees a big error
    close(metrics.pa_mpjpe(pred, GT), 0)          # PA-MPJPE sees the pose is right


def test_mirror_is_not_fixed_by_pa():
    pred = GT * np.array([1, 1, -1])              # left-right mirrored body
    assert metrics.pa_mpjpe(pred, GT) > 10


def test_pa_never_worse_than_mpjpe():
    pred = GT + RNG.normal(0, 0.02, GT.shape)
    assert metrics.pa_mpjpe(pred, GT) <= metrics.mpjpe(pred, GT) + 1e-9


def test_root_as_mean_of_two_hips():
    pred = GT + 0.3
    close(metrics.mpjpe(pred, GT, root=[1, 4]), 0)


def test_shape_mismatch_raises():
    try:
        metrics.mpjpe(GT[:, :10], GT)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


# ----------------------------------------------------------------- temporal jitter
FPS = 50.0
T = np.arange(100) / FPS


def test_constant_speed_has_no_jitter():
    close(metrics.jitter(30 * T, FPS), 0)                     # 30 deg/s, no acceleration


def test_known_acceleration():
    close(metrics.jitter(0.5 * 40 * T ** 2, FPS), 40)        # x = a t^2 / 2 -> a = 40 deg/s^2


def test_identical_motion_has_zero_accel_error():
    angle = 60 * np.sin(2 * np.pi * T)
    close(metrics.accel_error(angle, angle, FPS), 0)
    close(metrics.accel_error(angle + 15, angle, FPS), 0)    # a constant offset is not jitter


def test_single_frame_spike_is_measured():
    gt = 60 * np.sin(2 * np.pi * T)
    pred = gt.copy()
    pred[50] += 2.0                                           # one frame 2 deg off
    # the spike enters 3 accelerations: +-2, -+4, +-2 deg/frame^2, over 98 triplets
    close(metrics.accel_error(pred, gt, FPS), (2 + 4 + 2) * FPS ** 2 / 98, tol=1e-6)


def test_joints_in_mm():
    gt = np.zeros((10, 2, 3))
    pred = gt.copy()
    pred[5, 1, 0] = 0.001                                     # one joint 1 mm off in one frame
    a = metrics.accel_error(pred, gt, fps=1.0)                # fps 1 -> mm per frame^2
    close(a, (1 + 2 + 1) / (8 * 2), tol=1e-9)                 # 8 triplets x 2 joints


def test_strided_frames_use_real_time_step():
    t5 = T[::5]
    x = 0.5 * 40 * t5 ** 2
    close(metrics.jitter(x, FPS, frame_idx=np.arange(0, 100, 5)), 40)


def test_uneven_gaps_are_skipped():
    idx = np.array([0, 1, 2, 4, 5, 6])                        # gap between 2 and 4
    x = 0.5 * 40 * (idx / FPS) ** 2
    assert len(metrics.acceleration(x, FPS, idx)) == 2        # only (0,1,2) and (4,5,6)
    close(metrics.jitter(x, FPS, idx), 40)


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"all {len(tests)} tests passed")
