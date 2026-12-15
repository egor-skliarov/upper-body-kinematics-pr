"""Compare HSMR, Fast SAM 3D Body and CameraHMR on Fit3D s05 and OpenCap subject2.

    python scripts/evaluate_models.py          # from the repo root on student6 (hsmr env)

Same metrics as scripts/hsmr/evaluate_hsmr.py (see its docstring), for every model, on
the SAME frames: per video, only frames that all models with an output for that video
have (Fit3D: every 5th frame, since Fast SAM 3D Body and CameraHMR ran with stride 5).

Per model, the joints used are
  * "SMPL joints": HSMR = SMPL-style joints regressed from the SKEL skin (as before);
    SAM 3D Body = joints of the SMPL body fitted to its MHR mesh (official MHR tool);
    CameraHMR = joints of its predicted SMPL body.
  * "SKEL joints": HSMR = SKEL's own joint centres; SAM 3D Body / CameraHMR = SKEL joint
    centres after the SMPL -> SKEL alignment (scripts/sam3d/smpl_to_skel.py).
ISB angles on Fit3D come from the SMPL joints. SKEL angles (Fit3D native elbow flexion,
all OpenCap coordinates) come from HSMR's SKEL pose or from the aligned SKEL pose.

OpenCap trials whose IK reference has artifacts are excluded with the filter in
results/opencap_trial_filter.csv (column `keep`, rule in the Methods draft); the excluded
trials are listed in summary.md.

Writes results/model_comparison/{fit3d_s05,opencap_subject2}_per_video.csv and summary.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "hsmr"))
import isb_angles as isb  # noqa: E402
from metrics import accel_error, per_joint_error  # noqa: E402
from evaluate_hsmr import (COMMON, FIT3D_IDX, OPENCAP_PAIRS, ROOT, SKEL_IDX, SMPL_IDX, SYNC_COLS, UPPER,  # noqa: E402
                           fmt_table, named, pick, read_mot, wrap)

DATA, OUT, RES = REPO / "data", REPO / "outputs", REPO / "results" / "model_comparison"
MODELS = {"hsmr": "HSMR", "sam3d": "Fast SAM 3D Body", "camerahmr": "CameraHMR"}
FIT3D_STRIDE = 5


def load(model: str, rel: Path) -> dict | None:
    """Model output for one video as frame_idx, smpl_joints, skel_joints, poses (SKEL, rad), pose_names."""
    fn = OUT / model / rel
    if not fn.exists():
        return None
    p = np.load(fn)
    if model == "hsmr":
        return dict(frame_idx=p["frame_idx"], smpl_joints=p["smpl_joints"], skel_joints=p["skel_joints"],
                    poses=p["poses"], pose_names=list(p["pose_names"]), fps=float(p["fps"]))
    sk = fn.with_name(fn.stem + "_skel.npz")
    d = dict(frame_idx=p["frame_idx"], smpl_joints=p["smpl_joints"], fps=float(p["fps"]))
    if sk.exists():
        s = np.load(sk)
        assert np.array_equal(s["frame_idx"], p["frame_idx"])
        d.update(skel_joints=s["skel_joints"], poses=s["skel_poses"], pose_names=list(s["pose_names"]))
    return d


def unwrap_deg(a: np.ndarray) -> np.ndarray:
    """Unwrap an angle series in degrees (NaNs kept), so accelerations see no 360-degree jumps."""
    a = np.asarray(a, float).copy()
    ok = np.isfinite(a)
    a[ok] = np.degrees(np.unwrap(np.radians(a[ok])))
    return a


def mid_hip_rel(j: np.ndarray, idx: dict) -> np.ndarray:
    return j - 0.5 * (j[:, [idx["l_hip"]]] + j[:, [idx["r_hip"]]])


def common_frames(outs: dict, stride: int = 1) -> dict:
    """Restrict every model's output to the frames all of them have (and to frame % stride == 0)."""
    keep = None
    for d in outs.values():
        f = set(int(x) for x in d["frame_idx"] if x % stride == 0)
        keep = f if keep is None else keep & f
    keep = np.array(sorted(keep), dtype=int)
    res = {}
    for m, d in outs.items():
        pos = {int(f): i for i, f in enumerate(d["frame_idx"])}
        sel = np.array([pos[f] for f in keep], dtype=int)
        res[m] = {k: (v[sel] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(d["frame_idx"]) else v)
                  for k, v in d.items()}
    return res


# ----------------------------------------------------------------- Fit3D
def fit3d_eval(d: dict, gt_cam: np.ndarray, fps: float) -> dict:
    fi = d["frame_idx"]
    ok = fi < len(gt_cam)
    gt = gt_cam[fi[ok]]
    row = dict(frames=int(ok.sum()))
    variants = [("smpl", "smpl_joints", SMPL_IDX)]
    if "skel_joints" in d:
        variants.append(("skel", "skel_joints", SKEL_IDX))
    for tag, key, idx in variants:
        pr = d[key][ok]
        e = per_joint_error(pick(pr, idx, COMMON), pick(gt, FIT3D_IDX, COMMON), root=ROOT)
        ea = per_joint_error(pick(pr, idx, COMMON), pick(gt, FIT3D_IDX, COMMON), procrustes=True)
        up = [COMMON.index(n) for n in UPPER]
        row.update({f"mpjpe_{tag}": e.mean(), f"pa_mpjpe_{tag}": ea.mean(),
                    f"mpjpe_upper_{tag}": e[:, up].mean(), f"pa_mpjpe_upper_{tag}": ea[:, up].mean()})
        for n in UPPER:
            row[f"joint_{n}_{tag}"] = e[:, COMMON.index(n)].mean()
        # jitter: acceleration error of the mid-hip-relative joints (mm/s^2), on the evaluated frames
        row[f"accel_{tag}"] = accel_error(mid_hip_rel(pick(pr, idx, COMMON), {"l_hip": COMMON.index("l_hip"), "r_hip": COMMON.index("r_hip")}),
                                          mid_hip_rel(pick(gt, FIT3D_IDX, COMMON), {"l_hip": COMMON.index("l_hip"), "r_hip": COMMON.index("r_hip")}),
                                          fps, fi[ok])
    a_gt = isb.all_angles(named(gt, FIT3D_IDX))
    a_pr = isb.all_angles(named(d["smpl_joints"][ok], SMPL_IDX))
    for k in a_gt:
        df = wrap(a_pr[k] - a_gt[k])
        df = df[np.isfinite(df)]
        row[f"angle_{k}_mae"] = np.abs(df).mean()
        row[f"angle_{k}_mae_offsetfree"] = np.abs(wrap(df - df.mean())).mean()
        row[f"angle_{k}_offset"] = df.mean()
        row[f"angle_{k}_accel"] = accel_error(unwrap_deg(a_pr[k]), unwrap_deg(a_gt[k]), fps, fi[ok])
    if "poses" in d:
        for s in "rl":
            nat = np.degrees(d["poses"][ok][:, d["pose_names"].index(f"elbow_flexion_{s}")])
            df = nat - a_gt[f"elbow_flexion_{s}"]
            row[f"native_elbow_flexion_{s}_mae"] = np.abs(df).mean()
            row[f"native_elbow_flexion_{s}_mae_offsetfree"] = np.abs(df - df.mean()).mean()
    return row


def fit3d_rows():
    rows = []
    for fn in sorted((OUT / "hsmr" / "fit3d").glob("*/*/*.npz")):
        subj, cam, action = fn.parts[-3], fn.parts[-2], fn.stem
        rel = Path("fit3d") / subj / cam / f"{action}.npz"
        outs = {m: d for m in MODELS if (d := load(m, rel)) is not None}
        if len(outs) < 2:
            continue
        outs = common_frames(outs, FIT3D_STRIDE)
        gt_w = np.asarray(json.load(open(DATA / "fit3d_full" / subj / "joints3d_25" / f"{action}.json"))["joints3d_25"])
        cp = json.load(open(DATA / "fit3d_full" / subj / "camera_parameters" / cam / f"{action}.json"))["extrinsics"]
        gt = np.einsum("ij,nkj->nki", np.asarray(cp["R"]), gt_w - np.asarray(cp["T"]).reshape(1, 1, 3))
        for m, d in outs.items():
            try:
                rows.append(dict(model=m, camera=cam, action=action, n_models=len(outs),
                                 **fit3d_eval(d, gt, outs["hsmr"]["fps"] if "hsmr" in outs else 50.0)))
            except Exception as e:
                print(f"fit3d {m} {cam}/{action}: {e}")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- OpenCap
def opencap_eval(d: dict, mot: pd.DataFrame) -> dict:
    fps = d["fps"] or 60.0
    q = {n: np.degrees(d["poses"][:, i]) for i, n in enumerate(d["pose_names"])}
    t_pred, t_gt = d["frame_idx"] / fps, mot["time"].to_numpy()

    def residual(lag):
        errs = []
        for c in SYNC_COLS:
            g = np.interp(t_pred + lag, t_gt, mot[c].to_numpy(), left=np.nan, right=np.nan)
            m = np.isfinite(g)
            if m.sum() < 0.5 * min(len(g), (t_gt[-1] - t_gt[0]) * fps):
                return np.inf
            df = OPENCAP_PAIRS[c](q)[m] - g[m]
            errs.append(np.mean((df - df.mean()) ** 2))
        return np.mean(errs)

    lags = np.arange(-0.5, 0.5001, 1.0 / fps)
    lag = float(lags[np.argmin([residual(l) for l in lags])])
    row = dict(frames=len(t_pred), lag_s=lag)
    for c, f in OPENCAP_PAIRS.items():
        g = np.interp(t_pred + lag, t_gt, mot[c].to_numpy(), left=np.nan, right=np.nan)
        m = np.isfinite(g)
        df = f(q)[m] - g[m]
        row[f"{c}_mae"] = np.abs(df).mean()
        row[f"{c}_mae_offsetfree"] = np.abs(df - df.mean()).mean()
        row[f"{c}_offset"] = df.mean()
        row[f"{c}_gt_range"] = np.ptp(g[m])
        row[f"{c}_accel"] = accel_error(f(q), g, fps, d["frame_idx"])  # NaN where no mocap
    return row


def opencap_filter() -> dict:
    f = pd.read_csv(REPO / "results" / "opencap_trial_filter.csv")
    return {(r.subject, r.trial): bool(r.keep) for r in f.itertuples()}


def opencap_rows(keep: dict):
    rows = []
    for fn in sorted((OUT / "hsmr" / "opencap").glob("*/*/*/*.npz")):
        subj, session, cam, trial = fn.parts[-4], fn.parts[-3], fn.parts[-2], fn.stem
        mot_fn = DATA / "opencap_full" / subj / "OpenSimData" / "Mocap" / "IK" / f"{trial}.mot"
        if not mot_fn.exists() or not keep.get((subj, trial), True):
            continue
        rel = Path("opencap") / subj / session / cam / f"{trial}.npz"
        outs = {m: d for m in MODELS if (d := load(m, rel)) is not None and "poses" in d}
        if len(outs) < 2:
            continue
        outs = common_frames(outs)
        mot = read_mot(mot_fn)
        for m, d in outs.items():
            try:
                rows.append(dict(model=m, session=session, camera=cam, trial=trial, n_models=len(outs),
                                 **opencap_eval(d, mot)))
            except Exception as e:
                print(f"opencap {m} {session}/{cam}/{trial}: {e}")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- tables
def wmean(df: pd.DataFrame, col: str) -> str:
    if col not in df or df[col].isna().all():
        return "-"
    ok = df[col].notna()
    return f"{np.average(df.loc[ok, col], weights=df.loc[ok, 'frames']):.1f}"


def main():
    RES.mkdir(parents=True, exist_ok=True)
    md = ["# Model comparison: HSMR, Fast SAM 3D Body, CameraHMR", "",
          "Generated by `scripts/evaluate_models.py`. Errors in mm (positions) and degrees (angles), "
          "frame-weighted means over videos. All models are scored on the same frames of each video.", ""]
    fit = fit3d_rows()
    if len(fit):
        fit.to_csv(RES / "fit3d_s05_per_video.csv", index=False, float_format="%.2f")
        models = [m for m in MODELS if m in set(fit["model"])]
        full = fit.groupby(["camera", "action"])["model"].transform("nunique") == len(models)
        fit = fit[full]
        g = {m: fit[fit["model"] == m] for m in models}
        n_vid, n_fr = len(g[models[0]]), int(g[models[0]]["frames"].sum())
        md += [f"## Fit3D s05: {n_vid} videos with all {len(models)} models, {n_fr} frames each "
               f"(every {FIT3D_STRIDE}th frame)", "",
               "Mid-hip-aligned MPJPE and PA-MPJPE on 13 joints.", ""]
        rows = []
        for m in models:
            for tag, lab in (("smpl", "SMPL joints"), ("skel", "SKEL joints")):
                rows.append((MODELS[m], lab, wmean(g[m], f"mpjpe_{tag}"), wmean(g[m], f"pa_mpjpe_{tag}"),
                             wmean(g[m], f"mpjpe_upper_{tag}"), wmean(g[m], f"pa_mpjpe_upper_{tag}")))
        md.append(fmt_table(rows, ("model", "joints", "MPJPE", "PA-MPJPE", "MPJPE upper", "PA-MPJPE upper")))
        md += ["", "Jitter: acceleration error of the mid-hip-relative joints (mm/s^2, `metrics.accel_error`; "
               f"frames are {FIT3D_STRIDE / 50:.1f} s apart, so this is smoothed):", ""]
        md.append(fmt_table([(MODELS[m], wmean(g[m], "accel_smpl"), wmean(g[m], "accel_skel")) for m in models],
                            ("model", "SMPL joints", "SKEL joints")))
        md += ["", "Per upper-body joint, MPJPE of the SMPL joints:", ""]
        md.append(fmt_table([(n, *[wmean(g[m], f"joint_{n}_smpl") for m in models]) for n in UPPER],
                            ("joint", *[MODELS[m] for m in models])))
        keys = [c[len("angle_"):-len("_mae")] for c in fit.columns if c.startswith("angle_") and c.endswith("_mae")]
        md += ["", "ISB angles from the SMPL joints vs Fit3D joints: MAE / MAE after removing each video's "
               "mean offset (degrees):", ""]
        md.append(fmt_table([(k, *[f"{wmean(g[m], f'angle_{k}_mae')} / {wmean(g[m], f'angle_{k}_mae_offsetfree')}"
                                   for m in models]) for k in keys], ("angle", *[MODELS[m] for m in models])))
        md += ["", "Jitter of the ISB angles: acceleration error (deg/s^2):", ""]
        md.append(fmt_table([(k, *[wmean(g[m], f"angle_{k}_accel") for m in models]) for k in keys],
                            ("angle", *[MODELS[m] for m in models])))
        md += ["", "SKEL elbow flexion angle vs Fit3D elbow flexion from positions: MAE / offset-removed:", ""]
        md.append(fmt_table([(f"elbow_flexion_{s}", *[
            f"{wmean(g[m], f'native_elbow_flexion_{s}_mae')} / {wmean(g[m], f'native_elbow_flexion_{s}_mae_offsetfree')}"
            for m in models]) for s in "rl"], ("angle", *[MODELS[m] for m in models])))
        md.append("")

    keep = opencap_filter()
    oc = opencap_rows(keep)
    if len(oc):
        oc.to_csv(RES / "opencap_subject2_per_video.csv", index=False, float_format="%.2f")
        models = [m for m in MODELS if m in set(oc["model"])]
        full = oc.groupby(["session", "camera", "trial"])["model"].transform("nunique") == len(models)
        oc = oc[full]
        g = {m: oc[oc["model"] == m] for m in models}
        n_vid, n_fr = len(g[models[0]]), int(g[models[0]]["frames"].sum())
        md += [f"## OpenCap subject2: {n_vid} videos with all {len(models)} models, {n_fr} frames each", "",
               "SKEL angles (HSMR native, others after SMPL -> SKEL alignment) vs OpenSim IK from marker "
               "mocap: MAE / MAE after removing each video's mean offset / mean offset (degrees).", "",
               "Excluded by the IK-artifact filter (`results/opencap_trial_filter.csv`, keep = False): "
               + ", ".join(sorted(t for (sj, t), k in keep.items() if sj == "subject2" and not k)) + ".", ""]
        md.append(fmt_table([(c, f"{wmean(g[models[0]], f'{c}_gt_range')}", *[
            f"{wmean(g[m], f'{c}_mae')} / {wmean(g[m], f'{c}_mae_offsetfree')} / {wmean(g[m], f'{c}_offset')}"
            for m in models]) for c in OPENCAP_PAIRS], ("OpenCap coordinate", "GT range", *[MODELS[m] for m in models])))
        md += ["", "Jitter: acceleration error of each coordinate vs mocap IK (deg/s^2, every video frame, 60 fps):", ""]
        md.append(fmt_table([(c, *[wmean(g[m], f"{c}_accel") for m in models]) for c in OPENCAP_PAIRS],
                            ("OpenCap coordinate", *[MODELS[m] for m in models])))
        md.append("")
    (RES / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
