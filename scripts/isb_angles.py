"""ISB joint angles from 3D joint positions.

Every model (HSMR, Fast SAM 3D Body, CameraHMR) and the Fit3D ground truth can
give us 3D joint *positions*, so this module turns positions into the angles
listed in notes/isb_angle_table.md. One function per angle, all vectorised:
each input is an array of shape (frames, 3), each output is (frames,) in degrees.

Coordinate frames follow ISB (Wu et al. 2002, 2005):
    X = anterior (forward), Y = superior (up), Z = right (lateral, right side).
Segment frames are built from joint centres only (no skin markers), which is
the best we can do with model output. ISB defines angles for the RIGHT side;
left-side angles are computed by mirroring left-arm points across the thorax's
sagittal plane, so left and right numbers mean the same thing.

What positions CAN'T give (see the Dec 8 Fit3D finding): forearm
pronation/supination needs segment orientation, not just positions. It is
therefore not here; take it from SKEL's pose parameters directly.

Angles provided
    trunk_angles          flexion, lateral bending, axial rotation (thorax vs a level pelvis, Z-X-Y)
    shoulder_angles       plane of elevation, elevation, axial rotation (thorax vs humerus, Y-X-Y)
    elbow_flexion         0 = straight arm
    wrist_flexion         0 = straight wrist (flexion and extension both positive; no deviation)
"""
from __future__ import annotations

import numpy as np

EPS = 1e-9


# ----------------------------------------------------------------- basics
def unit(v: np.ndarray) -> np.ndarray:
    """Scale vectors to length 1 (last axis)."""
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(n, EPS, None)


def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle in degrees between two batches of directions."""
    dot = np.clip(np.sum(unit(a) * unit(b), axis=-1), -1.0, 1.0)
    return np.degrees(np.arccos(dot))


def bend_deg(p_proximal, p_joint, p_distal) -> np.ndarray:
    """How far a joint has folded: 0 = the three points lie on a straight line."""
    return 180.0 - angle_between(p_proximal - p_joint, p_distal - p_joint)


def frame_from_yz(y: np.ndarray, z_hint: np.ndarray) -> np.ndarray:
    """Right-handed frame with exact Y axis and Z as close as possible to z_hint.

    Returns rotation matrices of shape (frames, 3, 3) whose COLUMNS are the
    X, Y, Z axes expressed in world coordinates.
    """
    y = unit(y)
    x = unit(np.cross(y, z_hint))        # X = Y x Z -> anterior
    z = np.cross(x, y)                   # re-orthogonalised Z
    return np.stack([x, y, z], axis=-1)


def relative_rotation(r_parent: np.ndarray, r_child: np.ndarray) -> np.ndarray:
    """Child orientation expressed in the parent's frame: R_parent^T @ R_child."""
    return np.einsum("nji,njk->nik", r_parent, r_child)


# ----------------------------------------------------------------- segment frames
def pelvis_frame(l_hip, r_hip, up) -> np.ndarray:
    """Pelvis: Z towards the right hip, Y as close to `up` (the vertical) as possible.

    Hip centres alone say which way the pelvis faces, but not how far it is
    tilted forwards (both hips lie on the tilt axis). So the pelvis is taken
    as level: trunk angles are measured against a level pelvis that faces the
    same way as the real one.
    """
    up = np.broadcast_to(up, l_hip.shape)
    return frame_from_yz(up, r_hip - l_hip)


def estimate_up(l_hip, r_hip, neck) -> np.ndarray:
    """Vertical direction of a sequence = median mid-hip -> neck direction.

    Works when the person is mostly upright over the sequence (true for Fit3D
    exercises and OpenCap trials). Each model has its own world/camera frame,
    so estimate it per sequence rather than assuming a fixed axis.
    """
    return unit(np.median(unit(neck - (l_hip + r_hip) / 2), axis=0))


def thorax_frame(lower, upper, l_shoulder, r_shoulder) -> np.ndarray:
    """Thorax: Y from `lower` (spine/pelvis) to `upper` (neck), Z towards the right shoulder."""
    return frame_from_yz(upper - lower, r_shoulder - l_shoulder)


# ----------------------------------------------------------------- Euler decompositions
def _euler_zxy(r: np.ndarray):
    """R = Rz(a) Rx(b) Ry(c)  -> (a, b, c) in degrees. Used for the trunk (ISB Part I)."""
    b = np.arcsin(np.clip(r[:, 2, 1], -1.0, 1.0))
    a = np.arctan2(-r[:, 0, 1], r[:, 1, 1])
    c = np.arctan2(-r[:, 2, 0], r[:, 2, 2])
    return np.degrees(a), np.degrees(b), np.degrees(c)


def _euler_yxy(r: np.ndarray):
    """R = Ry(a) Rx(b) Ry(c) -> (a, b, c) in degrees, with b <= 0 (ISB: elevation is negative).

    When the arm hangs straight down (b close to 0) plane of elevation and axial
    rotation can't be told apart (gimbal lock, the known weakness of the ISB
    Y-X-Y sequence). There we set a = 0 and put all the twist into c.
    """
    b = -np.arccos(np.clip(r[:, 1, 1], -1.0, 1.0))
    sb = np.sin(b)
    locked = np.abs(sb) < 1e-6
    sb_safe = np.where(locked, 1.0, sb)
    a = np.arctan2(r[:, 0, 1] / sb_safe, r[:, 2, 1] / sb_safe)
    c = np.arctan2(r[:, 1, 0] / sb_safe, -r[:, 1, 2] / sb_safe)
    a = np.where(locked, 0.0, a)
    c = np.where(locked, np.arctan2(r[:, 0, 2], r[:, 0, 0]), c)
    return np.degrees(a), np.degrees(b), np.degrees(c)


# ----------------------------------------------------------------- the angles
def trunk_angles(l_hip, r_hip, spine, neck, l_shoulder, r_shoulder, up) -> dict[str, np.ndarray]:
    """Thorax relative to pelvis, Z-X-Y sequence (ISB Part I).

    Returns flexion (+ = bending forward), lateral_bending (+ = bending to the
    right) and axial_rotation (+ = thorax turned to the left, right-hand rule about Y).
    Our sign for flexion is chosen so that a forward bend reads positive;
    check it against the ISB paper before quoting raw numbers.
    """
    r_pel = pelvis_frame(l_hip, r_hip, up)
    r_tho = thorax_frame(spine, neck, l_shoulder, r_shoulder)
    a, b, c = _euler_zxy(relative_rotation(r_pel, r_tho))
    return {"flexion": -a, "lateral_bending": b, "axial_rotation": c}


def shoulder_angles(spine, neck, l_shoulder, r_shoulder, shoulder, elbow, wrist, side: str) -> dict[str, np.ndarray]:
    """Humerus relative to thorax, Y-X-Y sequence (ISB Part II, thoracohumeral).

    plane_of_elevation: 0 = arm raised sideways (abduction), 90 = raised forwards
    elevation: ISB sign, so it is NEGATIVE when the arm is raised (0 = hanging, -90 = horizontal)
    axial_rotation: + = internal rotation. Needs a bent elbow to be well defined:
        the humerus frame uses the forearm to know which way the arm is twisted.
    """
    r_tho = thorax_frame(spine, neck, l_shoulder, r_shoulder)
    # Express the arm points in the thorax frame (thorax becomes the identity).
    to_local = lambda p: np.einsum("nji,nj->ni", r_tho, p - shoulder)
    el, wr = to_local(elbow), to_local(wrist)
    if side == "left":                      # mirror across the sagittal (X-Y) plane
        el = el * np.array([1, 1, -1])
        wr = wr * np.array([1, 1, -1])
    elif side != "right":
        raise ValueError("side must be 'left' or 'right'")
    # ISB humerus (option 2): Y from elbow to shoulder centre (origin here),
    # Z perpendicular to the plane of Y and the forearm, pointing right.
    y_h = unit(-el)
    z_h = unit(np.cross(y_h, el - wr))       # Y_humerus x Y_forearm (forearm axis points wrist -> elbow)
    x_h = np.cross(y_h, z_h)                 # X = Y x Z -> anterior
    r_hum = np.stack([x_h, y_h, z_h], axis=-1)
    a, b, c = _euler_yxy(r_hum)              # thorax frame is the identity now
    return {"plane_of_elevation": a, "elevation": b, "axial_rotation": c}


def elbow_flexion(shoulder, elbow, wrist) -> np.ndarray:
    """0 = straight arm, ~140-150 = fully bent. Same formula as the Fit3D notebook."""
    return bend_deg(shoulder, elbow, wrist)


def wrist_flexion(elbow, wrist, hand) -> np.ndarray:
    """0 = hand in line with the forearm. Unsigned (flexion and extension both positive)."""
    return bend_deg(elbow, wrist, hand)


# ----------------------------------------------------------------- dataset glue
# Fit3D joints3d_25 indices. Checked on s05 (Dec 13): in the Fit3D world frame
# (z up, subject facing +x) joints 1-3 lie on the subject's LEFT and 4-6 on the RIGHT,
# i.e. the legs are NOT in Human3.6M order (H3.6M: 1 = right hip); shoulders 11/14 are.
# 22/24 are the hand points in line with the forearm; 21/23 sit ~105 deg off it
# (thumbs), so they must not be used for wrist flexion.
FIT3D_J25 = dict(
    pelvis=0, l_hip=1, l_knee=2, l_ankle=3, r_hip=4, r_knee=5, r_ankle=6,
    spine=7, thorax=8, neck=9, head=10,
    l_shoulder=11, l_elbow=12, l_wrist=13, l_hand=22,
    r_shoulder=14, r_elbow=15, r_wrist=16, r_hand=24,
)


def all_angles(j: dict[str, np.ndarray], up: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Every angle for both sides from named joints, each array (frames, 3).

    Needed names: l_hip, r_hip, spine, neck, l/r_shoulder, l/r_elbow, l/r_wrist, l/r_hand.
    `up` is the vertical direction; if None it is estimated from the sequence.
    Returns flat keys like 'shoulder_elevation_r', 'elbow_flexion_l', 'trunk_flexion'.
    """
    if up is None:
        up = estimate_up(j["l_hip"], j["r_hip"], j["neck"])
    out = {f"trunk_{k}": v for k, v in trunk_angles(
        j["l_hip"], j["r_hip"], j["spine"], j["neck"], j["l_shoulder"], j["r_shoulder"], up).items()}
    for side, s in (("right", "r"), ("left", "l")):
        sh = shoulder_angles(j["spine"], j["neck"], j["l_shoulder"], j["r_shoulder"],
                             j[f"{s}_shoulder"], j[f"{s}_elbow"], j[f"{s}_wrist"], side)
        out.update({f"shoulder_{k}_{s}": v for k, v in sh.items()})
        out[f"elbow_flexion_{s}"] = elbow_flexion(j[f"{s}_shoulder"], j[f"{s}_elbow"], j[f"{s}_wrist"])
        out[f"wrist_flexion_{s}"] = wrist_flexion(j[f"{s}_elbow"], j[f"{s}_wrist"], j[f"{s}_hand"])
    return out


def fit3d_joints(j3d: np.ndarray) -> dict[str, np.ndarray]:
    """Turn a Fit3D joints3d_25 array (frames, 25, 3) into the named dict all_angles() needs."""
    return {name: j3d[:, idx] for name, idx in FIT3D_J25.items()}
