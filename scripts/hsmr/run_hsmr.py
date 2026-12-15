"""Run HSMR on a video (or a folder of images) and save SKEL parameters + 3D joints.

Run on student6 inside the `hsmr` conda env, from the repo root:

    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1   # the RTX 3090
    python scripts/hsmr/run_hsmr.py --input path/to/video.mp4 --out outputs/hsmr/x.npz
    python scripts/hsmr/run_hsmr.py --list outputs/hsmr/lists/fit3d_s05.txt --det_every 10

Differences from upstream `exp/run_demo.py`:
  * keeps ONE person per frame (the highest-scoring detection), since both test
    datasets are single-subject;
  * runs the (slow) ViTDet-H person detector only on every --det_every-th frame and
    interpolates the box in between (on Fit3D, k=10 changes joints by 2.8 mm on average
    vs. detecting every frame, and is ~8x faster);
  * loads both networks once for a whole --list of videos and skips finished outputs;
  * loads the ViTDet-H detector weights from a local file (by default the copy that
    CameraHMR already downloaded) instead of fetching 2.6 GB again;
  * saves joints, not only parameters, and skips the slow mesh rendering unless
    --render is given.

Output .npz (N = frames with a detection, all 3D values in METRES, camera frame
of HSMR's 256x256 patch: x right, y down, z forward, root-relative because the
body is posed with zero translation):
  frame_idx      (N,)        index of the video frame / image
  poses          (N, 46)     SKEL pose q in radians (OpenSim-style names in `pose_names`)
  betas          (N, 10)     SKEL shape
  patch_cam_t    (N, 3)      camera translation for the patch
  bbx_cs         (N, 3)      detection box in the full frame: centre x, centre y, size
  skel_joints    (N, 24, 3)  SKEL's own joint centres (names in `skel_joint_names`)
  smpl_joints    (N, 24, 3)  SMPL-style joints regressed from the SKEL skin mesh
  kp44           (N, 44, 3)  HSMR's 44 keypoints (OpenPose 25 + 19 extra)
  n_frames, fps
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
HSMR_ROOT = REPO / "external" / "HSMR"
DEFAULT_DET_CKPT = REPO / "external" / "CameraHMR" / "data" / "pretrained-models" / "model_final_f05665.pkl"

# HSMR resolves its data paths relative to the working directory, so remember
# where we were called from (for relative --input / --out) and then move there.
ORIG_CWD = Path.cwd()
os.chdir(HSMR_ROOT)
sys.path.insert(0, str(HSMR_ROOT))

import torch  # noqa: E402
from detectron2.config import LazyConfig  # noqa: E402

from lib.kits.hsmr_demo import (  # noqa: E402
    IMG_MEAN_255, IMG_STD_255, _img_det2patches, build_inference_pipeline, load_img,
    flex_resize_img, prepare_mesh, visualize_full_img, save_img,
)
from lib.modeling.pipelines.vitdet.utils_detectron2 import DefaultPredictor_Lazy  # noqa: E402
from lib.utils.media import load_video  # noqa: E402
from lib.version import DEFAULT_HSMR_ROOT  # noqa: E402
from lib.utils.bbox import crop_with_lurb, cs_to_lurb  # noqa: E402
from skel.kin_skel import pose_param_names as SKEL_POSE_NAMES  # noqa: E402

SKEL_JOINT_NAMES = [
    "pelvis", "femur_r", "tibia_r", "talus_r", "calcn_r", "toes_r",
    "femur_l", "tibia_l", "talus_l", "calcn_l", "toes_l",
    "lumbar_body", "thorax", "head",
    "scapula_r", "humerus_r", "ulna_r", "radius_r", "hand_r",
    "scapula_l", "humerus_l", "ulna_l", "radius_l", "hand_l",
]
SMPL_JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck",
    "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hand", "right_hand",
]


def build_detector(ckpt: Path, batch_size: int, max_img_size: int, device: str):
    cfg_path = HSMR_ROOT / "lib" / "modeling" / "pipelines" / "vitdet" / "cascade_mask_rcnn_vitdet_h_75ep.py"
    cfg = LazyConfig.load(str(cfg_path))
    cfg.train.init_checkpoint = str(ckpt)
    for i in range(3):
        cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.25
    return DefaultPredictor_Lazy(cfg=cfg, batch_size=batch_size, max_img_size=max_img_size, device=device)


def load_frames(path: Path, max_frames: int | None, stride: int):
    """Frames as a list of HxWx3 uint8 RGB arrays. Frames taller than 1080 px go through
    flex_resize_img(f, (1080, -1)) like the demo, which sets the WIDTH to 1080 px (OpenCap
    720x1280 becomes 1080x1920), so bbx_cs of such videos are in that upscaled frame."""
    if path.is_dir():
        fns = sorted(p for p in path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        frames = [load_img(fn)[0] for fn in fns]
        fps = 0.0
    else:
        frames, meta = load_video(path)
        fps = float(meta.get("fps", 0.0)) if isinstance(meta, dict) else 0.0
        frames = list(frames)
    n_total = len(frames)
    idx = list(range(0, n_total, stride))
    if max_frames:
        idx = idx[:max_frames]
    out = []
    for i in idx:
        f = frames[i]
        if f.shape[0] > 1080:
            f = flex_resize_img(f, (1080, -1), kp_mod=4)
        out.append(f)
    return out, np.array(idx), n_total, fps


def detect_and_crop(frames, detector, det_every: int):
    """Person box per frame -> 256x256 patches, like upstream `_img_det2patches` with one person.

    The ViTDet-H detector costs ~1 s per frame on a shared 3090, while HSMR itself runs
    at ~30 frames/s. Both datasets film one person with a static camera, so by default
    the detector runs on every `det_every`-th frame (plus the last one) and the square
    box (centre x, centre y, size) is linearly interpolated in between. Frames more than
    2 * det_every away from any successful detection are dropped.
    """
    n = len(frames)
    key = sorted(set(range(0, n, det_every)) | {n - 1})
    dets, ratios = detector([frames[i] for i in key])
    key_ok, key_cs = [], []
    for k, i in enumerate(key):
        _, c = _img_det2patches(frames[i], dets[k], ratios[k], max_instances=1)
        if len(c) > 0:
            key_ok.append(i)
            key_cs.append(np.asarray(c[0], dtype=np.float64))
    if not key_ok:
        return None, [], []
    key_ok, key_cs = np.array(key_ok), np.stack(key_cs)
    patches, cs, keep = [], [], []
    for i in range(n):
        if np.abs(key_ok - i).min() > 2 * det_every:
            continue
        c = np.array([np.interp(i, key_ok, key_cs[:, d]) for d in range(3)])
        lurb = cs_to_lurb(c)
        patches.append(flex_resize_img(crop_with_lurb(frames[i], lurb), (256, 256)).astype(np.float32))
        cs.append(c.astype(np.float32))
        keep.append(i)
    return np.stack(patches), cs, keep


def process(path: Path, out_path: Path, detector, pipeline, J_smpl, args):
    """Detect, run HSMR and save one video / image folder."""
    t0 = time.time()
    frames, frame_idx, n_total, fps = load_frames(path, args.max_frames, args.stride)
    print(f"[hsmr] {path}: {len(frames)} of {n_total} frames (fps={fps:.2f})", flush=True)

    patches, cs, keep = detect_and_crop(frames, detector, args.det_every)
    print(f"[hsmr]   person found in {len(keep)}/{len(frames)} frames ({time.time() - t0:.0f}s)", flush=True)
    if not keep:
        print(f"[hsmr]   SKIP {path}: no person detected", flush=True)
        return

    out = {k: [] for k in ("poses", "betas", "patch_cam_t", "skel_joints", "smpl_joints", "kp44")}
    for s in range(0, len(patches), args.rec_bs):
        x = (patches[s:s + args.rec_bs] - IMG_MEAN_255) / IMG_STD_255
        x = x.transpose(0, 3, 1, 2)
        with torch.no_grad():
            o = pipeline(x)
            poses, betas = o["pd_params"]["poses"], o["pd_params"]["betas"]
            sk = pipeline.skel_model(poses=poses, betas=betas, skelmesh=False)
        out["poses"].append(poses.cpu().numpy())
        out["betas"].append(betas.cpu().numpy())
        out["patch_cam_t"].append(o["pd_cam_t"].cpu().numpy())
        out["skel_joints"].append(sk.joints_backup.cpu().numpy())
        out["smpl_joints"].append(torch.einsum("jv,bvc->bjc", J_smpl, sk.skin_verts).cpu().numpy())
        out["kp44"].append(sk.joints.cpu().numpy())
    out = {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, **out,
        frame_idx=frame_idx[keep], bbx_cs=np.stack(cs), n_frames=n_total, fps=fps,
        pose_names=np.array(SKEL_POSE_NAMES),
        skel_joint_names=np.array(SKEL_JOINT_NAMES), smpl_joint_names=np.array(SMPL_JOINT_NAMES),
    )
    tmp.rename(out_path)  # only complete files get the final name, so reruns can skip them
    print(f"[hsmr]   saved {out_path} ({time.time() - t0:.0f}s)", flush=True)

    if args.render:
        pd = {"poses": torch.from_numpy(out["poses"]), "betas": torch.from_numpy(out["betas"])}
        m_skin, m_skel = prepare_mesh(pipeline, pd)
        det_meta = {"n_patch_per_img": [1] * len(keep), "bbx_cs_per_img": [c[None] for c in cs], "bbx_cs": np.stack(cs)}
        imgs, _ = visualize_full_img(torch.from_numpy(out["patch_cam_t"]), [frames[i] for i in keep],
                                     det_meta, m_skin, m_skel, False)
        rdir = out_path.with_suffix("")
        rdir.mkdir(parents=True, exist_ok=True)
        for k, img in zip(keep, imgs):
            save_img(img, rdir / f"{frame_idx[k]:06d}.jpg")
        print(f"[hsmr]   renders in {rdir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, help="video file or image folder")
    ap.add_argument("--out", type=Path, help="output .npz for --input")
    ap.add_argument("--list", type=Path, help="text file of 'input<TAB>output.npz' lines (models load once)")
    ap.add_argument("--overwrite", action="store_true", help="redo outputs that already exist")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--det_ckpt", type=Path, default=DEFAULT_DET_CKPT)
    ap.add_argument("--det_bs", type=int, default=16)
    ap.add_argument("--det_mis", type=int, default=512, help="max image size fed to the detector")
    ap.add_argument("--rec_bs", type=int, default=256)
    ap.add_argument("--det_every", type=int, default=5, help="run the person detector on every k-th frame and interpolate boxes (1 = every frame)")
    ap.add_argument("--stride", type=int, default=1, help="use every k-th frame")
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--render", action="store_true", help="also save overlay images (slow; for checks)")
    args = ap.parse_args()

    jobs = []
    if args.list:
        for line in (ORIG_CWD / args.list).read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                i, o = line.split("\t")
                jobs.append((ORIG_CWD / i, ORIG_CWD / o))
    elif args.input and args.out:
        jobs.append((ORIG_CWD / args.input, ORIG_CWD / args.out))
    else:
        ap.error("give --input and --out, or --list")
    if not args.overwrite:
        jobs = [(i, o) for i, o in jobs if not o.exists()]
    print(f"[hsmr] {len(jobs)} input(s) to process", flush=True)
    if not jobs:
        return

    detector = build_detector(args.det_ckpt, args.det_bs, args.det_mis, args.device)
    pipeline = build_inference_pipeline(model_root=DEFAULT_HSMR_ROOT, device=args.device)
    J_smpl = torch.tensor(np.asarray(pickle.load(open(HSMR_ROOT / "data_inputs/body_models/J_regressor_SMPL_MALE.pkl", "rb"))),
                          dtype=torch.float32, device=args.device)
    t0 = time.time()
    for n, (i, o) in enumerate(jobs, 1):
        try:
            process(i.resolve(), o, detector, pipeline, J_smpl, args)
        except Exception as e:  # one broken video should not stop a long batch
            print(f"[hsmr]   FAILED {i}: {type(e).__name__}: {e}", flush=True)
        print(f"[hsmr] {n}/{len(jobs)} done, {(time.time() - t0) / 60:.1f} min elapsed", flush=True)


if __name__ == "__main__":
    main()
