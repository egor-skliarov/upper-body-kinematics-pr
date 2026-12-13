"""Tests for scripts/filtering.py on made-up trials where the answer is known.

Run from the repo root:  python -m pytest tests/test_filtering.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import filtering  # noqa: E402

FPS = 100.0
T = np.arange(200) / FPS


def smooth_trial():
    # A fast but real arm swing: 150 deg amplitude at 1 Hz peaks near 940 deg/s.
    return pd.DataFrame({c: 75 * np.sin(2 * np.pi * T) for c in filtering.OPENCAP_UPPER_BODY})


def test_smooth_motion_is_kept():
    r = filtering.check_trial(smooth_trial(), FPS)
    assert r["keep"] and r["n_bad_columns"] == 0


def test_single_flip_is_excluded_and_named():
    df = smooth_trial()
    df.loc[100, "arm_rot_r"] += 90          # one-frame IK flip
    r = filtering.check_trial(df, FPS)
    assert not r["keep"]
    assert r["worst_column"] == "arm_rot_r"
    assert r["n_bad_columns"] == 1
    assert r["worst_jump_deg"] > 20


def test_threshold_is_a_velocity():
    # A 30 deg jump in one frame is 3000 deg/s at 100 Hz (excluded) but 1500 deg/s at 50 Hz (kept).
    df = pd.DataFrame({"elbow_flex_r": [0.0, 30.0, 30.0]})
    assert not filtering.check_trial(df, 100.0, columns=["elbow_flex_r"])["keep"]
    assert filtering.check_trial(df, 50.0, columns=["elbow_flex_r"])["keep"]


def test_nan_frames_are_ignored():
    df = smooth_trial()
    df.loc[50:55, "elbow_flex_l"] = np.nan
    assert filtering.check_trial(df, FPS)["keep"]


def test_trial_type():
    assert filtering.trial_type("DJAsym4") == "DJAsym"
    assert filtering.trial_type("walkingTS2") == "walkingTS"


def test_read_mot(tmp_path):
    mot = tmp_path / "x.mot"
    header = "Coordinates\nversion=1\nnRows=3\nnColumns=2\ninDegrees=yes\nendheader\n"
    mot.write_text(header + "time\telbow_flex_r\n0.00\t1\n0.01\t2\n0.02\t3\n")
    df, fps = filtering.read_mot(mot)
    assert abs(fps - 100) < 1e-6 and list(df["elbow_flex_r"]) == [1, 2, 3]
