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


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"all {len(tests)} tests passed")
