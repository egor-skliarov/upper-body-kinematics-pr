"""Sanity tests for scripts/isb_angles.py on hand-built poses where the answer is known.

Run from the repo root:  python -m pytest tests/test_isb_angles.py -v
(or without pytest:      python tests/test_isb_angles.py)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import isb_angles as isb  # noqa: E402

X, Y, Z = np.eye(3)  # anterior, up, right


def rot(axis, deg):
    """Rotation matrix about a world axis by deg (right-hand rule)."""
    a = np.radians(deg)
    k = np.asarray(axis, float)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def body(trunk_rot=np.eye(3)):
    """Standing body, arms hanging, elbows bent 90 deg forward. Shapes (1, 3)."""
    up = lambda v: (trunk_rot @ np.asarray(v, float))[None]
    j = dict(
        l_hip=np.array([[0, 0, -0.1]]), r_hip=np.array([[0, 0, 0.1]]),
        spine=up([0, 0.2, 0]), neck=up([0, 0.5, 0]),
        l_shoulder=up([0, 0.45, -0.2]), r_shoulder=up([0, 0.45, 0.2]),
    )
    for s, sign in (("l", -1), ("r", 1)):
        sh = j[f"{s}_shoulder"][0]
        el = sh + trunk_rot @ np.array([0, -0.3, 0])
        wr = el + trunk_rot @ np.array([0.25, 0, 0])
        j[f"{s}_elbow"], j[f"{s}_wrist"] = el[None], wr[None]
        j[f"{s}_hand"] = (wr + trunk_rot @ np.array([0.08, 0, 0]))[None]
    return j


def arm(upper_dir, fore_dir, side="r"):
    """Body with one arm placed: upper arm along upper_dir, forearm along fore_dir."""
    j = body()
    sh = j[f"{side}_shoulder"][0]
    el = sh + 0.3 * isb.unit(np.asarray(upper_dir, float))
    wr = el + 0.25 * isb.unit(np.asarray(fore_dir, float))
    j[f"{side}_elbow"], j[f"{side}_wrist"] = el[None], wr[None]
    j[f"{side}_hand"] = (wr + 0.08 * isb.unit(np.asarray(fore_dir, float)))[None]
    return j


def approx(a, b, tol=0.5):
    assert abs(float(np.ravel(a)[0]) - b) < tol, f"got {float(np.ravel(a)[0]):.2f}, expected {b}"


def test_neutral_pose_is_zero():
    a = isb.all_angles(body())
    for k in ("trunk_flexion", "trunk_lateral_bending", "trunk_axial_rotation",
              "shoulder_elevation_r", "shoulder_elevation_l", "wrist_flexion_r"):
        approx(a[k], 0)
    approx(a["elbow_flexion_r"], 90)
    approx(a["elbow_flexion_l"], 90)


def test_trunk_forward_bend_30():
    a = isb.all_angles(body(rot(Z, -30)), up=Y)   # top of the trunk tips forward (+X)
    approx(a["trunk_flexion"], 30)
    approx(a["trunk_lateral_bending"], 0)
    approx(a["trunk_axial_rotation"], 0)


def test_trunk_right_bend_20():
    a = isb.all_angles(body(rot(X, 20)), up=Y)    # top of the trunk tips to the right (+Z)
    approx(a["trunk_lateral_bending"], 20)
    approx(a["trunk_flexion"], 0)


def test_trunk_twist_25():
    a = isb.all_angles(body(rot(Y, 25)), up=Y)
    approx(a["trunk_axial_rotation"], 25)
    approx(a["trunk_flexion"], 0)


def test_shoulder_abduction_90():
    for side, out in (("r", Z), ("l", -Z)):
        a = isb.all_angles(arm(out, X, side))       # arm straight out sideways, forearm forward
        approx(a[f"shoulder_elevation_{side}"], -90)
        approx(a[f"shoulder_plane_of_elevation_{side}"], 0)


def test_shoulder_forward_flexion_90():
    for side in ("r", "l"):
        a = isb.all_angles(arm(X, Y, side))         # arm straight forward, forearm pointing up
        approx(a[f"shoulder_elevation_{side}"], -90)
        approx(a[f"shoulder_plane_of_elevation_{side}"], 90)


def test_shoulder_axial_rotation_changes_by_90():
    # Arm out sideways; forearm forward vs forearm up = 90 deg of humeral twist.
    fwd = isb.all_angles(arm(Z, X))["shoulder_axial_rotation_r"]
    upw = isb.all_angles(arm(Z, Y))["shoulder_axial_rotation_r"]
    d = (float(upw[0]) - float(fwd[0]) + 180) % 360 - 180
    assert abs(abs(d) - 90) < 0.5, d


def test_left_right_symmetry():
    r = isb.all_angles(arm([1, -1, 1], [1, 1, 0], "r"))
    l = isb.all_angles(arm([1, -1, -1], [1, 1, 0], "l"))
    for k in ("shoulder_elevation", "shoulder_plane_of_elevation", "shoulder_axial_rotation", "elbow_flexion"):
        approx(r[f"{k}_r"], float(l[f"{k}_l"][0]))


def test_elbow_straight_and_bent():
    approx(isb.elbow_flexion(np.array([[0, 0, 0]]), np.array([[0, -1, 0]]), np.array([[0, -2, 0]])), 0)
    approx(isb.elbow_flexion(np.array([[0, 0, 0]]), np.array([[0, -1, 0]]), np.array([[0.7, -0.3, 0]])), 135)


def test_estimate_up_and_whole_body_rotation():
    # Rotating the whole body (e.g. a different camera frame) must not change any angle.
    j = arm([1, -1, 1], [1, 1, 0])
    R = rot(isb.unit(np.array([1.0, 2.0, 3.0])), 40)
    j_rot = {k: v @ R.T for k, v in j.items()}
    approx(isb.estimate_up(j_rot["l_hip"], j_rot["r_hip"], j_rot["neck"]) @ (R @ Y), 1.0, 1e-6)
    a, b = isb.all_angles(j, up=Y), isb.all_angles(j_rot)
    for k in a:
        approx(b[k], float(a[k][0]))


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"all {len(tests)} tests passed")
