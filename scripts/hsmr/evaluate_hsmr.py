"""First HSMR results table: Fit3D s05 (positions + ISB angles) and OpenCap subject2 (OpenSim angles).

    python scripts/hsmr/evaluate_hsmr.py            # from the repo root, after run_hsmr.py

Reads outputs/hsmr/... and the ground truth in data/, writes
    results/hsmr/fit3d_s05_per_video.csv     one row per (camera, action)
    results/hsmr/opencap_subject2_per_video.csv
    results/hsmr/summary.md                  the tables to paste into notes / slides

Fit3D (ground truth = joints3d_25 positions, world frame)
  * GT is moved into each camera's frame (x_cam = R (x_world - T)), so MPJPE is
    measured in the same orientation as HSMR's camera-frame prediction.
  * 13 common joints: mid-hip-aligned MPJPE and PA-MPJPE (scripts/metrics.py), for
    two versions of HSMR's joints: SKEL's own joint centres and SMPL-style joints
    regressed from the SKEL skin mesh.
  * ISB angles from positions (scripts/isb_angles.py) for GT and prediction, using the
    SMPL-style joints (they have spine, neck and hand points). Error = mean absolute
    difference; "offset-removed" subtracts each video's mean difference first, which
    removes constant joint-definition offsets (notes/joint_conventions.md).

OpenCap (ground truth = OpenSim IK from marker mocap, .mot, 100 Hz, degrees)
  * SKEL and OpenCap's model share OpenSim coordinate names, so HSMR's native SKEL
    angles are compared directly: elbow flexion, pro/sup, and the trunk (SKEL splits it
    into lumbar + thorax, which are summed to match OpenCap's single lumbar joint).
    Hip flexion and knee angle are included as a sanity check.
  * Video frame k is at t = k / fps on the .mot clock (the drop-jump IK only covers a
    part of the video). A small residual time offset is still searched per video
    (+-0.5 s, by matching knee and hip angles) and reported.
  * Trials with the known shoulder IK artifact (DJ*, see README) are kept here because
    the shoulder is not evaluated on OpenCap.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import isb_angles as isb  # noqa: E402
from metrics import per_joint_error  # noqa: E402

DATA, OUT, RES = REPO / "data", REPO / "outputs" / "hsmr", REPO / "results" / "hsmr"

# ----------------------------------------------------------------- joint sets
COMMON = ["pelvis", "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle",
          "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist"]
FIT3D_IDX = isb.FIT3D_J25  # see the note there: Fit3D legs are left 1-3, right 4-6
SKEL_IDX = dict(pelvis=0, r_hip=1, r_knee=2, r_ankle=3, l_hip=6, l_knee=7, l_ankle=8,
                r_shoulder=15, r_elbow=16, r_wrist=18, l_shoulder=20, l_elbow=21, l_wrist=23)
SMPL_IDX = dict(pelvis=0, l_hip=1, r_hip=2, l_knee=4, r_knee=5, spine=6, l_ankle=7, r_ankle=8,
                neck=12, l_shoulder=16, r_shoulder=17, l_elbow=18, r_elbow=19,
                l_wrist=20, r_wrist=21, l_hand=22, r_hand=23)
ROOT = [COMMON.index("l_hip"), COMMON.index("r_hip")]       # mid-hip: pelvis centres differ by definition
UPPER = ["r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist"]
ANGLE_NAMES = None  # filled from the first evaluated video


def pick(j: np.ndarray, idx: dict, names) -> np.ndarray:
    return j[:, [idx[n] for n in names]]


def named(j: np.ndarray, idx: dict) -> dict:
    return {n: j[:, i] for n, i in idx.items()}


def wrap(d: np.ndarray) -> np.ndarray:
    return (d + 180.0) % 360.0 - 180.0


# ----------------------------------------------------------------- Fit3D
def fit3d_video(subj: str, cam: str, action: str, pred_fn: Path) -> dict:
    p = np.load(pred_fn)
    gt_w = np.asarray(json.load(open(DATA / "fit3d_full" / subj / "joints3d_25" / f"{action}.json"))["joints3d_25"])
    cp = json.load(open(DATA / "fit3d_full" / subj / "camera_parameters" / cam / f"{action}.json"))["extrinsics"]
    R, T = np.asarray(cp["R"]), np.asarray(cp["T"]).reshape(1, 1, 3)
    gt = np.einsum("ij,nkj->nki", R, gt_w - T)                   # world -> camera
    fi = p["frame_idx"]
    ok = fi < len(gt)
    fi = fi[ok]
    gt = gt[fi]
    row = dict(camera=cam, action=action, frames=len(fi), frames_video=int(p["n_frames"]))
    for tag, key, idx in (("skel", "skel_joints", SKEL_IDX), ("smpl", "smpl_joints", SMPL_IDX)):
        pr = p[key][ok]
        e = per_joint_error(pick(pr, idx, COMMON), pick(gt, FIT3D_IDX, COMMON), root=ROOT)
        ea = per_joint_error(pick(pr, idx, COMMON), pick(gt, FIT3D_IDX, COMMON), procrustes=True)
        row[f"mpjpe_{tag}"] = e.mean()
        row[f"pa_mpjpe_{tag}"] = ea.mean()
        row[f"mpjpe_upper_{tag}"] = e[:, [COMMON.index(n) for n in UPPER]].mean()
        row[f"pa_mpjpe_upper_{tag}"] = ea[:, [COMMON.index(n) for n in UPPER]].mean()
        for n in UPPER:
            row[f"joint_{n}_{tag}"] = e[:, COMMON.index(n)].mean()
    # ISB angles from positions (SMPL-style joints have spine/neck/hand points)
    a_gt = isb.all_angles(named(gt, FIT3D_IDX))
    a_pr = isb.all_angles(named(p["smpl_joints"][ok], SMPL_IDX))
    for k in a_gt:
        d = wrap(a_pr[k] - a_gt[k])
        d = d[np.isfinite(d)]
        row[f"angle_{k}_mae"] = np.abs(d).mean()
        row[f"angle_{k}_mae_offsetfree"] = np.abs(wrap(d - d.mean())).mean()
        row[f"angle_{k}_offset"] = d.mean()
    # SKEL's own (native) elbow flexion vs GT elbow flexion from positions
    names = list(p["pose_names"])
    for s in "rl":
        nat = np.degrees(p["poses"][ok][:, names.index(f"elbow_flexion_{s}")])
        d = nat - a_gt[f"elbow_flexion_{s}"]
        row[f"native_elbow_flexion_{s}_mae"] = np.abs(d).mean()
        row[f"native_elbow_flexion_{s}_mae_offsetfree"] = np.abs(d - d.mean()).mean()
    return row


# ----------------------------------------------------------------- OpenCap
OPENCAP_PAIRS = {  # OpenCap .mot column -> function of SKEL pose (degrees)
    "elbow_flex_r": lambda q: q["elbow_flexion_r"],
    "elbow_flex_l": lambda q: q["elbow_flexion_l"],
    "pro_sup_r": lambda q: q["pro_sup_r"],
    "pro_sup_l": lambda q: q["pro_sup_l"],
    "lumbar_extension": lambda q: q["lumbar_extension"] + q["thorax_extension"],
    "lumbar_bending": lambda q: q["lumbar_bending"] + q["thorax_bending"],
    "lumbar_rotation": lambda q: q["lumbar_twist"] + q["thorax_twist"],
    "hip_flexion_r": lambda q: q["hip_flexion_r"],
    "hip_flexion_l": lambda q: q["hip_flexion_l"],
    "knee_angle_r": lambda q: q["knee_angle_r"],
    "knee_angle_l": lambda q: q["knee_angle_l"],
}
SYNC_COLS = ["knee_angle_r", "knee_angle_l", "hip_flexion_r", "hip_flexion_l"]


def read_mot(fn: Path) -> pd.DataFrame:
    lines = fn.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == "endheader") + 1
    from io import StringIO
    return pd.read_csv(StringIO("\n".join(lines[start:])), sep=r"\s+")


def opencap_video(subj: str, session: str, cam: str, trial: str, pred_fn: Path) -> dict | None:
    mot_fn = DATA / "opencap_full" / subj / "OpenSimData" / "Mocap" / "IK" / f"{trial}.mot"
    if not mot_fn.exists():
        return None
    p = np.load(pred_fn)
    fps = float(p["fps"]) or 60.0
    names = list(p["pose_names"])
    q = {n: np.degrees(p["poses"][:, i]) for i, n in enumerate(names)}
    t_pred = p["frame_idx"] / fps
    mot = read_mot(mot_fn)
    # .mot time is on the same clock as the synced video (t = frame / fps); for the drop
    # jumps the IK only covers part of the video (e.g. DJ1 starts at 1.25 s), so do NOT
    # shift it to start at 0.
    t_gt = mot["time"].to_numpy()

    def residual(lag):
        errs = []
        for c in SYNC_COLS:
            g = np.interp(t_pred + lag, t_gt, mot[c].to_numpy(), left=np.nan, right=np.nan)
            m = np.isfinite(g)
            if m.sum() < 0.5 * min(len(g), (t_gt[-1] - t_gt[0]) * fps):  # most of the shorter series must overlap
                return np.inf
            d = OPENCAP_PAIRS[c](q)[m] - g[m]
            errs.append(np.mean((d - d.mean()) ** 2))
        return np.mean(errs)

    lags = np.arange(-0.5, 0.5001, 1.0 / fps)
    lag = float(lags[np.argmin([residual(l) for l in lags])])
    row = dict(session=session, camera=cam, trial=trial, frames=len(t_pred), lag_s=lag)
    for c, f in OPENCAP_PAIRS.items():
        g = np.interp(t_pred + lag, t_gt, mot[c].to_numpy(), left=np.nan, right=np.nan)
        m = np.isfinite(g)
        d = f(q)[m] - g[m]
        row[f"{c}_mae"] = np.abs(d).mean()
        row[f"{c}_mae_offsetfree"] = np.abs(d - d.mean()).mean()
        row[f"{c}_offset"] = d.mean()
        row[f"{c}_gt_range"] = np.ptp(g[m])
    return row


# ----------------------------------------------------------------- tables
def fmt_table(rows: list[tuple], header: tuple) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    md = ["# HSMR: first results (Fit3D s05, OpenCap subject2)", "",
          "Generated by `scripts/hsmr/evaluate_hsmr.py`. Errors in mm (positions) and degrees (angles).", ""]

    fit_rows = []
    for fn in sorted((OUT / "fit3d").glob("*/*/*.npz")):
        subj, cam, action = fn.parts[-3], fn.parts[-2], fn.stem
        try:
            fit_rows.append(fit3d_video(subj, cam, action, fn))
        except Exception as e:
            print(f"fit3d {cam}/{action}: {e}")
    if fit_rows:
        df = pd.DataFrame(fit_rows)
        df.to_csv(RES / "fit3d_s05_per_video.csv", index=False, float_format="%.2f")
        w = df["frames"]  # frame-weighted means
        wm = lambda c: float(np.average(df[c], weights=w))
        md += [f"## Fit3D s05: {len(df)} videos ({df['camera'].nunique()} cameras), {int(w.sum())} frames", "",
               "Mid-hip-aligned MPJPE and PA-MPJPE on 13 joints (hips, knees, ankles, shoulders, elbows, wrists, pelvis).", ""]
        md.append(fmt_table([
            ("SKEL joint centres", f"{wm('mpjpe_skel'):.1f}", f"{wm('pa_mpjpe_skel'):.1f}",
             f"{wm('mpjpe_upper_skel'):.1f}", f"{wm('pa_mpjpe_upper_skel'):.1f}"),
            ("SMPL-style joints from SKEL mesh", f"{wm('mpjpe_smpl'):.1f}", f"{wm('pa_mpjpe_smpl'):.1f}",
             f"{wm('mpjpe_upper_smpl'):.1f}", f"{wm('pa_mpjpe_upper_smpl'):.1f}"),
        ], ("HSMR joints", "MPJPE", "PA-MPJPE", "MPJPE upper body", "PA-MPJPE upper body")))
        md += ["", "Per upper-body joint (MPJPE, mm):", ""]
        md.append(fmt_table([(n, f"{wm(f'joint_{n}_skel'):.1f}", f"{wm(f'joint_{n}_smpl'):.1f}") for n in UPPER],
                            ("joint", "SKEL joints", "SMPL-style joints")))
        angle_keys = [c[len("angle_"):-len("_mae")] for c in df.columns if c.startswith("angle_") and c.endswith("_mae")]
        md += ["", "ISB angles from positions (SMPL-style joints vs Fit3D joints), degrees:", ""]
        md.append(fmt_table([(k, f"{wm(f'angle_{k}_mae'):.1f}", f"{wm(f'angle_{k}_mae_offsetfree'):.1f}",
                              f"{wm(f'angle_{k}_offset'):+.1f}") for k in angle_keys],
                            ("angle", "MAE", "MAE offset-removed", "mean offset")))
        md += ["", "SKEL native elbow flexion vs Fit3D elbow flexion (from positions):", ""]
        md.append(fmt_table([(f"elbow_flexion_{s}", f"{wm(f'native_elbow_flexion_{s}_mae'):.1f}",
                              f"{wm(f'native_elbow_flexion_{s}_mae_offsetfree'):.1f}") for s in "rl"],
                            ("angle", "MAE", "MAE offset-removed")))
        md.append("")

    oc_rows = []
    for fn in sorted((OUT / "opencap").glob("*/*/*/*.npz")):
        subj, session, cam, trial = fn.parts[-4], fn.parts[-3], fn.parts[-2], fn.stem
        try:
            r = opencap_video(subj, session, cam, trial, fn)
            if r:
                oc_rows.append(r)
        except Exception as e:
            print(f"opencap {session}/{cam}/{trial}: {e}")
    if oc_rows:
        df = pd.DataFrame(oc_rows)
        df.to_csv(RES / "opencap_subject2_per_video.csv", index=False, float_format="%.2f")
        w = df["frames"]
        wm = lambda c: float(np.average(df[c], weights=w))
        md += [f"## OpenCap subject2: {len(df)} videos ({df['trial'].nunique()} trials x {df['camera'].nunique()} cameras), {int(w.sum())} frames", "",
               "HSMR's native SKEL angles vs OpenSim IK from marker mocap, degrees. "
               f"Time offset found per video (median {df['lag_s'].median():+.2f} s).", ""]
        md.append(fmt_table([(c, f"{wm(f'{c}_mae'):.1f}", f"{wm(f'{c}_mae_offsetfree'):.1f}",
                              f"{wm(f'{c}_offset'):+.1f}", f"{wm(f'{c}_gt_range'):.1f}") for c in OPENCAP_PAIRS],
                            ("OpenCap coordinate", "MAE", "MAE offset-removed", "mean offset", "GT range in trial")))
        md.append("")
    (RES / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
