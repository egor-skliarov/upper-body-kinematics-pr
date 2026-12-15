"""Write the input/output lists that run_hsmr.py --list works through.

    python scripts/hsmr/make_job_lists.py            # from the repo root on student6
    python scripts/hsmr/make_job_lists.py sam3d      # same lists for another model's outputs

Creates outputs/<model>/lists/{opencap_subject2,fit3d_s05}.txt with lines
'<video>\t<output .npz>' (model = hsmr by default; also sam3d, camerahmr). Output layout:
    outputs/<model>/opencap/<subject>/<Session>/<Cam>/<trial>.npz   (only *_syncdWithMocap.avi)
    outputs/<model>/fit3d/<subject>/<camera id>/<action>.npz
Fit3D lines are ordered camera by camera so the first camera finishes first.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
OUT = REPO / "outputs" / (sys.argv[1] if len(sys.argv) > 1 else "hsmr")


def rel(p: Path) -> str:
    return str(p.relative_to(REPO))


def main(opencap_subjects=("subject2",), fit3d_subjects=("s05",)):
    (OUT / "lists").mkdir(parents=True, exist_ok=True)
    for subj in opencap_subjects:
        lines = []
        for v in sorted((DATA / "opencap_full" / subj / "VideoData").glob("Session*/Cam*/*/*_syncdWithMocap.avi")):
            session, cam, trial = v.parts[-4], v.parts[-3], v.parts[-2]
            lines.append(f"{rel(v)}\t{rel(OUT / 'opencap' / subj / session / cam / (trial + '.npz'))}")
        (OUT / "lists" / f"opencap_{subj}.txt").write_text("\n".join(lines) + "\n")
        print(f"opencap {subj}: {len(lines)} videos")
    for subj in fit3d_subjects:
        lines = []
        for cam in sorted((DATA / "fit3d_full" / subj / "videos").iterdir()):
            for v in sorted(cam.glob("*.mp4")):
                lines.append(f"{rel(v)}\t{rel(OUT / 'fit3d' / subj / cam.name / (v.stem + '.npz'))}")
        (OUT / "lists" / f"fit3d_{subj}.txt").write_text("\n".join(lines) + "\n")
        print(f"fit3d {subj}: {len(lines)} videos")


if __name__ == "__main__":
    main()
