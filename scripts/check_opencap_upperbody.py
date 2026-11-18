#!/usr/bin/env python
"""Check how much upper-body motion the OpenCap LabValidation IK data contains.

Reads every OpenSimData/Mocap/IK/*.mot file under data/opencap_full/<subject>/
(read-only), extracts upper-body joint-angle columns, and reports per-trial
min / max / range plus dataset-wide best-case ranges and a verdict.

Outputs:
  results/opencap_upperbody_check.csv          per subject x trial x column
  results/opencap_upperbody_max_range.csv      per column, best case over all trials

Usage:
  python scripts/check_opencap_upperbody.py [--data-root data/opencap_full] [--out-dir results]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Joint group -> regex patterns (case-insensitive, matched anywhere in the column name).
UPPER_BODY_PATTERNS: dict[str, list[str]] = {
    "shoulder": [r"arm_flex", r"arm_add", r"arm_rot", r"elv_angle", r"shoulder"],
    "elbow": [r"elbow_flex"],
    "forearm": [r"pro_sup", r"pronation", r"supination"],
    "wrist": [r"wrist_flex", r"wrist_dev"],
    "trunk": [r"lumbar_extension", r"lumbar_bending", r"lumbar_rotation", r"lumbar"],
}

TRIVIAL_DEG = 15.0      # below this range a DOF is treated as essentially static
MEANINGFUL_DEG = 30.0   # above this range a DOF has meaningful motion
FEW_TRIALS = 3          # "at least a few trials" for the >30 deg verdict
JUMP_DEG = 20.0         # frame-to-frame jump above this (at 100 Hz) = IK flip / gimbal artifact


def read_mot(path: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Parse an OpenSim .mot file; the header length is found by locating 'endheader'."""
    lines = path.read_text(errors="replace").splitlines()
    try:
        end_idx = next(i for i, ln in enumerate(lines) if ln.strip().lower() == "endheader")
    except StopIteration:
        raise ValueError(f"{path}: no 'endheader' line found")
    meta = {}
    for ln in lines[:end_idx]:
        if "=" in ln:
            k, v = ln.split("=", 1)
            meta[k.strip()] = v.strip()
    df = pd.read_csv(path, sep=r"\s+", skiprows=end_idx + 1, header=0, engine="python")
    df = df.apply(pd.to_numeric, errors="coerce")
    return df, meta


def classify_column(col: str) -> str | None:
    c = col.lower()
    for group, pats in UPPER_BODY_PATTERNS.items():
        if any(re.search(p, c) for p in pats):
            return group
    return None


def trial_type(trial: str) -> str:
    return re.sub(r"\d+$", "", trial)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="data/opencap_full")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def subj_key(p: Path):
        m = re.search(r"(\d+)$", p.name)
        return (int(m.group(1)) if m else 1e9, p.name)

    subjects = sorted([p for p in data_root.iterdir() if p.is_dir()], key=subj_key)

    # ---- 1. list files, 2. parse, 3. find upper-body columns -----------------
    loaded: list[tuple[str, str, pd.DataFrame]] = []
    print("=" * 80)
    print("1. .mot files per subject")
    print("=" * 80)
    for subj in subjects:
        ik_dir = subj / "OpenSimData" / "Mocap" / "IK"
        mots = sorted(ik_dir.glob("*.mot")) if ik_dir.is_dir() else []
        print(f"{subj.name:10s} ({len(mots):2d} files): {', '.join(m.stem for m in mots) or '-- none --'}")
        for m in mots:
            df, meta = read_mot(m)
            if meta.get("inDegrees", "yes").lower() != "yes":
                ang = [c for c in df.columns if classify_column(c)]
                df[ang] = np.degrees(df[ang])
            loaded.append((subj.name, m.stem, df))

    all_ub_cols = sorted({c for _, _, df in loaded for c in df.columns if classify_column(c)},
                         key=lambda c: (list(UPPER_BODY_PATTERNS).index(classify_column(c)), c))
    print(f"\nParsed {len(loaded)} files from {len(subjects)} subjects.")
    print("Upper-body columns found (union over all files):")
    for g in UPPER_BODY_PATTERNS:
        cols = [c for c in all_ub_cols if classify_column(c) == g]
        print(f"  {g:9s}: {', '.join(cols) if cols else '-- NONE --'}")

    # ---- 4./5. per subject x trial x column table -----------------------------
    rows = []
    for subj, trial, df in loaded:
        for col in all_ub_cols:
            if col in df.columns:
                s = df[col].dropna()
                rows.append(dict(subject=subj, trial=trial, column_name=col, present=True,
                                 min=s.min(), max=s.max(), range=s.max() - s.min(),
                                 robust_range=s.quantile(0.95) - s.quantile(0.05),
                                 max_frame_jump=s.diff().abs().max(), n_frames=len(s)))
            else:
                rows.append(dict(subject=subj, trial=trial, column_name=col, present=False,
                                 min=np.nan, max=np.nan, range=np.nan, robust_range=np.nan,
                                 max_frame_jump=np.nan, n_frames=0))
    detail = pd.DataFrame(rows)
    detail["trial_type"] = detail["trial"].map(trial_type)
    detail["group"] = detail["column_name"].map(classify_column)
    # A trial is flagged if ANY upper-body DOF jumps > JUMP_DEG between consecutive frames.
    bad = detail.groupby(["subject", "trial"])["max_frame_jump"].transform("max") > JUMP_DEG
    detail["trial_has_ik_artifact"] = bad
    detail_out = out_dir / "opencap_upperbody_check.csv"
    detail[["subject", "trial", "column_name", "min", "max", "range", "present", "robust_range", "max_frame_jump",
            "trial_has_ik_artifact", "n_frames"]] \
        .round(3).to_csv(detail_out, index=False)

    pd.set_option("display.width", 200, "display.max_rows", 2000, "display.max_columns", 20)
    print("\n" + "=" * 80)
    print("5. Per subject / trial / column summary (degrees)")
    print("=" * 80)
    print(detail[["subject", "trial", "column_name", "min", "max", "range"]].round(1).to_string(index=False))
    n_missing = (~detail["present"]).sum()
    print(f"\nMissing (column absent from a file): {n_missing} of {len(detail)} subject/trial/column combos")
    if n_missing:
        print(detail.loc[~detail["present"], ["subject", "trial", "column_name"]].to_string(index=False))
    print(f"Saved -> {detail_out}")

    # ---- 6. best-case range per column ---------------------------------------
    present = detail[detail["present"]]
    idx = present.groupby("column_name")["range"].idxmax()
    best = present.loc[idx, ["column_name", "group", "range", "subject", "trial"]] \
        .rename(columns={"range": "max_range", "subject": "best_subject", "trial": "best_trial"})
    agg = present.groupby("column_name").agg(
        median_range=("range", "median"),
        median_robust_range=("robust_range", "median"),
        n_trials=("range", "size"),
        n_trials_gt15=("range", lambda r: int((r > TRIVIAL_DEG).sum())),
        n_trials_gt30=("range", lambda r: int((r > MEANINGFUL_DEG).sum())),
    ).reset_index()
    best = best.merge(agg, on="column_name")
    best["_o"] = best["column_name"].map(all_ub_cols.index)
    best = best.sort_values("_o").drop(columns="_o")
    best_out = out_dir / "opencap_upperbody_max_range.csv"
    best.round(2).to_csv(best_out, index=False)
    print("\n" + "=" * 80)
    print("6. Best-case range per upper-body column across ALL subjects & trials (degrees)")
    print("=" * 80)
    print(best.round(1).to_string(index=False))
    print(f"Saved -> {best_out}")

    # ---- 6b. IK artifact check ---------------------------------------------------
    flagged = detail[detail["trial_has_ik_artifact"]].drop_duplicates(["subject", "trial"])
    n_tr = detail.drop_duplicates(["subject", "trial"])
    print(f"\nIK artifact check: {len(flagged)}/{len(n_tr)} trials have a frame-to-frame jump "
          f"> {JUMP_DEG:.0f} deg in some upper-body DOF (physically impossible at 100 Hz).")
    print("Flagged fraction by trial type:")
    print(n_tr.groupby("trial_type")["trial_has_ik_artifact"].mean().round(2).to_string())
    clean = present[~present["trial_has_ik_artifact"]]
    best_clean = clean.groupby("column_name").agg(
        max_range_clean=("range", "max"), median_range_clean=("range", "median"),
        n_clean_trials=("range", "size"),
        n_clean_gt30=("range", lambda r: int((r > MEANINGFUL_DEG).sum()))).reindex(all_ub_cols)
    print("\nBest-case ranges using ONLY artifact-free trials (degrees):")
    print(best_clean.round(1).to_string())

    # ---- 8. trial types: which have upper-body motion -------------------------
    print("\n" + "=" * 80)
    print("8. Median range per trial type x column (median over subjects & repetitions, degrees)")
    print("=" * 80)
    tt = present.pivot_table(index="trial_type", columns="column_name", values="range", aggfunc="median")
    tt = tt[[c for c in all_ub_cols if c in tt.columns]]
    print(tt.round(0).to_string())
    present = clean  # classify trial types on artifact-free trials only
    tt = present.pivot_table(index="trial_type", columns="column_name", values="range", aggfunc="median")
    tt = tt[[c for c in all_ub_cols if c in tt.columns]]
    print("\nSame table, artifact-free trials only:")
    print(tt.round(0).to_string())

    print(f"\nTrial-type classification (column is 'moving' if its median range > {MEANINGFUL_DEG:.0f} deg):")
    for t, r in tt.iterrows():
        moving = [f"{c} ({v:.0f})" for c, v in r.items() if v > MEANINGFUL_DEG]
        mid = [f"{c} ({v:.0f})" for c, v in r.items() if TRIVIAL_DEG < v <= MEANINGFUL_DEG]
        label = "NON-TRIVIAL" if moving else ("MODERATE" if mid else "STATIC")
        print(f"  {t:12s} {label:11s} >30: {', '.join(moving) or '-'}")
        if mid:
            print(f"  {'':12s} {'':11s} 15-30: {', '.join(mid)}")

    print("\nPer individual trial name (max range over upper-body columns, median across subjects):")
    per_trial = present.groupby(["trial", "subject"])["range"].max().groupby("trial").median().sort_values(ascending=False)
    print(per_trial.round(1).to_string())

    # ---- 7. verdict ------------------------------------------------------------
    print("\n" + "=" * 80)
    print("7. VERDICT")
    print("=" * 80)
    if not all_ub_cols:
        print("OpenCap's model does not include these joints; this dataset cannot be used for "
              "upper-body evaluation as-is.")
    else:
        missing_groups = [g for g in UPPER_BODY_PATTERNS if not any(classify_column(c) == g for c in all_ub_cols)]
        # Verdict uses artifact-free trials only (`present` was re-bound to `clean` above).
        qualifying = best_clean.reset_index().rename(columns={"n_clean_gt30": "n_trials_gt30",
                                                              "n_clean_trials": "n_trials"})
        qualifying = qualifying[qualifying["n_trials_gt30"] >= FEW_TRIALS]
        if (best["max_range"] < TRIVIAL_DEG).all():
            print("Upper-body motion is present but minimal (below 15° range everywhere) — OpenCap is NOT "
                  "sufficient on its own; Fit3D or another dataset should be added.")
        elif len(qualifying):
            print("OpenCap has meaningful upper-body motion in at least some trials — likely sufficient, "
                  "but note which trials/columns qualify so I know which subset of the data to actually use.")
            print(f"\nQualifying columns (range > {MEANINGFUL_DEG:.0f} deg in >= {FEW_TRIALS} "
                  f"artifact-free trials):")
            for _, r in qualifying.iterrows():
                tr = present[(present["column_name"] == r["column_name"]) & (present["range"] > MEANINGFUL_DEG)]
                by_type = tr.groupby("trial_type").size().sort_values(ascending=False)
                print(f"  {r['column_name']:17s} {int(r['n_trials_gt30']):3d}/{int(r['n_trials'])} trials; "
                      f"by type: {', '.join(f'{k}={v}' for k, v in by_type.items())}")
        else:
            print("Mixed result — no column exceeds 30 deg in enough trials, but not everything is under 15 deg:")
            print(best[["column_name", "max_range", "n_trials_gt15", "n_trials_gt30"]].round(1).to_string(index=False))
        if missing_groups:
            print(f"\nNOTE: no columns at all for joint group(s): {', '.join(missing_groups)} "
                  f"(the OpenCap model has no such DOFs).")


if __name__ == "__main__":
    main()
