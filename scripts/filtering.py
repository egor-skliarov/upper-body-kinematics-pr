"""Objective quality filter for the reference (ground-truth) joint angles.

Rule (the same for every dataset and every model comparison):

    A trial is EXCLUDED if any upper-body reference angle changes faster than
    MAX_VELOCITY_DEG_S (2000 deg/s) between two neighbouring frames.

Why this rule:
    The reference angles come from inverse kinematics (IK) on marker data. When the
    IK solver briefly loses track (a marker gap, or a "flip" near a singular pose),
    one angle jumps by tens of degrees in a single frame. A real joint cannot do
    that: 2000 deg/s is 20 deg in one frame at OpenCap's 100 Hz (or 40 deg at
    Fit3D's 50 Hz), far above the peak angular velocities of the shoulder and elbow
    in arm swing or jumping. So such a jump measures a reference error, not motion,
    and every model would be punished for it. The threshold is a velocity, so the
    rule means the same at any frame rate.

The rule only looks at the reference data, never at a model's predictions, so it
cannot favour one model over another.

Run from the repo root to filter every OpenCap trial and save the result:

    python scripts/filtering.py                      # all subjects
    python scripts/filtering.py --subjects subject2  # one subject

Output: results/opencap_trial_filter.csv (one row per trial) and a summary per
trial type printed to the terminal.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

MAX_VELOCITY_DEG_S = 2000.0   # = 20 deg per frame at 100 Hz

# OpenCap (OpenSim) coordinates that describe the upper body and trunk.
OPENCAP_UPPER_BODY = [
    "lumbar_extension", "lumbar_bending", "lumbar_rotation",
    "arm_flex_r", "arm_add_r", "arm_rot_r", "elbow_flex_r", "pro_sup_r",
    "arm_flex_l", "arm_add_l", "arm_rot_l", "elbow_flex_l", "pro_sup_l",
]

REPO_ROOT = Path(__file__).resolve().parents[1]


def max_angular_velocity(angles: np.ndarray, fps: float) -> float:
    """Largest frame-to-frame change of one angle series, in deg/s (NaN frames ignored)."""
    a = np.asarray(angles, float)
    if a.size < 2:
        return 0.0
    jumps = np.abs(np.diff(a))
    return float(np.nanmax(jumps) * fps) if np.isfinite(jumps).any() else float("nan")


def check_trial(df: pd.DataFrame, fps: float, columns=OPENCAP_UPPER_BODY,
                max_velocity: float = MAX_VELOCITY_DEG_S) -> dict:
    """Apply the rule to one trial (a table with one column per angle, in degrees).

    Returns whether the trial is kept, and which angle was worst, so the reason for
    every exclusion can be reported.
    """
    vel = {c: max_angular_velocity(df[c].to_numpy(), fps) for c in columns if c in df.columns}
    if not vel:
        raise ValueError("none of the expected angle columns are in this trial")
    worst = max(vel, key=lambda c: -1 if np.isnan(vel[c]) else vel[c])
    n_bad = sum(v > max_velocity for v in vel.values())
    return dict(keep=n_bad == 0, worst_column=worst, worst_velocity_deg_s=vel[worst],
                worst_jump_deg=vel[worst] / fps, n_bad_columns=n_bad)


def read_mot(path: Path) -> tuple[pd.DataFrame, float]:
    """Read an OpenSim .mot file; returns the table (angles in degrees) and its frame rate."""
    lines = path.read_text(errors="replace").splitlines()
    end = next(i for i, ln in enumerate(lines) if ln.strip().lower() == "endheader")
    in_degrees = not any(ln.replace(" ", "").lower() == "indegrees=no" for ln in lines[:end])
    df = pd.read_csv(path, sep=r"\s+", skiprows=end + 1, header=0, engine="python")
    df = df.apply(pd.to_numeric, errors="coerce")
    if not in_degrees:
        cols = [c for c in df.columns if c in OPENCAP_UPPER_BODY]
        df[cols] = np.degrees(df[cols])
    fps = 1.0 / float(np.median(np.diff(df["time"].to_numpy())))
    return df, fps


def trial_type(trial: str) -> str:
    """'DJAsym4' -> 'DJAsym', 'walking1' -> 'walking'."""
    return re.sub(r"\d+$", "", trial)


def filter_opencap(data_root: Path, subjects=None) -> pd.DataFrame:
    rows = []
    subj_dirs = sorted(p for p in data_root.iterdir() if p.is_dir())
    if subjects:
        subj_dirs = [p for p in subj_dirs if p.name in subjects]
    for subj in subj_dirs:
        for mot in sorted((subj / "OpenSimData" / "Mocap" / "IK").glob("*.mot")):
            df, fps = read_mot(mot)
            rows.append(dict(subject=subj.name, trial=mot.stem, trial_type=trial_type(mot.stem),
                             fps=round(fps, 1), n_frames=len(df), **check_trial(df, fps)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "opencap_full")
    ap.add_argument("--subjects", nargs="*", help="e.g. subject2 subject3 (default: all)")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "opencap_trial_filter.csv")
    args = ap.parse_args()

    res = filter_opencap(args.data, args.subjects)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.round(2).to_csv(args.out, index=False)

    n_out = int((~res["keep"]).sum())
    print(f"Rule: exclude a trial if any upper-body angle moves faster than "
          f"{MAX_VELOCITY_DEG_S:.0f} deg/s between two frames.")
    print(f"Excluded {n_out} of {len(res)} trials ({res['subject'].nunique()} subjects).\n")
    summary = res.groupby("trial_type").agg(trials=("keep", "size"),
                                            excluded=("keep", lambda k: int((~k).sum())))
    print(summary.to_string())
    if n_out:
        print("\nWhich angle caused the exclusions:")
        print(res.loc[~res["keep"], "worst_column"].value_counts().to_string())
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
