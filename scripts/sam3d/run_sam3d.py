"""Run Fast SAM 3D Body on videos and convert its MHR output to SMPL (official MHR tool).

Run on student6 inside the `fast_sam_3d_body` env, from the repo root:

    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1   # the RTX 3090
    python scripts/sam3d/run_sam3d.py --input path/to/video.mp4 --out outputs/sam3d/x.npz
    python scripts/sam3d/run_sam3d.py --list outputs/sam3d/lists/fit3d_s05.txt --stride 5

Pipeline per frame (upstream `SAM3DBodyEstimator.process_one_image`, "full" mode with body
and hand decoders): YOLO11m-pose person detector -> SAM 3D Body (DINOv3) -> MHR body.
Settings are those of upstream `run_demo.sh` without TensorRT / torch.compile (no gain
on the 3090 in a quick test). No FOV estimator: the default intrinsics (focal length =
image diagonal) are used, as HSMR also does not see the real camera.
One person per frame is kept (the largest box; both datasets film one subject).

MHR -> SMPL: `scripts/sam3d/mhr_to_smpl.py` (official tool, PyTorch fit, `fast_fitting`),
batched over the frames of a video.

Output .npz (N = frames with a detection; 3D in metres, camera frame x right, y down, z forward):
  frame_idx (N,), bbox (N, 4) xyxy, focal_length (N,), pred_cam_t (N, 3)
  mhr_kp3d (N, 70, 3)       SAM 3D Body's 70 keypoints (MHR70), root-relative (add pred_cam_t)
  mhr_global_rot (N, 3), mhr_body_pose (N, 133), mhr_hand_pose (N, 108), mhr_scale (N, 28),
  mhr_shape (N, 45)         MHR parameters as returned by the estimator
  smpl_global_orient (N, 3), smpl_body_pose (N, 69), smpl_betas (N, 10), smpl_transl (N, 3)
  smpl_joints (N, 24, 3)    joints of the fitted neutral SMPL body (camera frame, with transl)
  smpl_fit_err (N,)         MHR -> SMPL fitting error reported by the tool
  n_frames, fps
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FS = REPO / "external" / "Fast-SAM-3D-Body"
ORIG_CWD = Path.cwd()

# upstream run_demo.sh settings (minus TensorRT / torch.compile / FOV)
for k, v in dict(GPU_HAND_PREP="1", LAYER_DTYPE="fp32", SKIP_KEYPOINT_PROMPT="1", IMG_SIZE="512",
                 MHR_USE_CUDA_GRAPH="0", KEYPOINT_PROMPT_INTERM_INTERVAL="999",
                 BODY_INTERM_PRED_LAYERS="0,1,2", HAND_INTERM_PRED_LAYERS="0,1",
                 MHR_NO_CORRECTIVES="1").items():
    os.environ.setdefault(k, v)
os.chdir(FS)
sys.path.insert(0, str(FS))
sys.path.insert(0, str(REPO / "scripts" / "sam3d"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from notebook.utils import setup_sam_3d_body  # noqa: E402
from mhr_to_smpl import MHR2SMPL  # noqa: E402

KEEP = ("bbox", "focal_length", "pred_cam_t", "pred_keypoints_3d", "global_rot", "body_pose_params",
        "hand_pose_params", "scale_params", "shape_params")
RENAME = dict(pred_keypoints_3d="mhr_kp3d", global_rot="mhr_global_rot", body_pose_params="mhr_body_pose",
              hand_pose_params="mhr_hand_pose", scale_params="mhr_scale", shape_params="mhr_shape")


def build_estimator():
    with contextlib.redirect_stdout(io.StringIO()):
        return setup_sam_3d_body(detector_name="yolo_pose", detector_model="./checkpoints/yolo/yolo11m-pose.pt",
                                 fov_name="", local_checkpoint_path="./checkpoints/sam-3d-body-dinov3")


def iter_frames(path: Path, stride: int, max_frames: int | None):
    cap = cv2.VideoCapture(str(path))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    def gen():
        i = k = 0
        while True:
            ok, f = cap.read()
            if not ok or (max_frames and k >= max_frames):
                break
            if i % stride == 0:
                k += 1
                yield i, cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            i += 1
        cap.release()
    return gen(), n_total, fps


def process(path: Path, out_path: Path, est, conv: MHR2SMPL, args):
    t0 = time.time()
    frames, n_total, fps = iter_frames(path, args.stride, args.max_frames)
    rec = {k: [] for k in KEEP}
    fidx, verts, t_model = [], [], 0.0
    smpl = {k: [] for k in ("global_orient", "body_pose", "betas", "transl", "joints", "err")}

    def flush():
        if not verts:
            return
        outs = [dict(pred_vertices=v, pred_cam_t=c) for v, c in verts]
        params, joints, err = conv(outs)
        for k in ("global_orient", "body_pose", "betas", "transl"):
            smpl[k].append(params[k])
        smpl["joints"].append(joints)
        smpl["err"].append(err.reshape(-1))
        verts.clear()

    n_seen = 0
    for i, img in frames:
        n_seen += 1
        torch.cuda.synchronize()
        t = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            out = est.process_one_image(img, hand_box_source="yolo_pose")
        torch.cuda.synchronize()
        t_model += time.perf_counter() - t
        if not out:
            continue
        o = max(out, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
        fidx.append(i)
        for k in KEEP:
            rec[k].append(np.asarray(o[k], dtype=np.float32))
        verts.append((o["pred_vertices"].astype(np.float32), o["pred_cam_t"].astype(np.float32)))
        if len(verts) >= args.conv_bs:
            flush()
    flush()
    print(f"[sam3d] {path}: person in {len(fidx)}/{n_seen} frames (stride {args.stride}), "
          f"model {t_model / max(n_seen, 1) * 1000:.0f} ms/frame, total {time.time() - t0:.0f}s", flush=True)
    if not fidx:
        print(f"[sam3d]   SKIP {path}: no person detected", flush=True)
        return
    res = {RENAME.get(k, k): np.stack(v) for k, v in rec.items()}
    for k in ("global_orient", "body_pose", "betas", "transl"):
        res[f"smpl_{k}"] = np.concatenate(smpl[k]).astype(np.float32)
    res["smpl_joints"] = np.concatenate(smpl["joints"]).astype(np.float32)
    res["smpl_fit_err"] = np.concatenate(smpl["err"]).astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **res, frame_idx=np.array(fidx), n_frames=n_total, fps=fps,
                        model_ms_per_frame=t_model / max(n_seen, 1) * 1000)
    tmp.rename(out_path)
    print(f"[sam3d]   saved {out_path} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--list", type=Path, help="text file of 'input<TAB>output.npz' lines")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--stride", type=int, default=1, help="use every k-th frame")
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--conv_bs", type=int, default=256, help="frames per MHR -> SMPL fitting batch")
    args = ap.parse_args()

    jobs = []
    if args.list:
        for line in (ORIG_CWD / args.list).read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                i, o = line.split("\t")
                jobs.append((REPO / i, REPO / o))
    elif args.input and args.out:
        jobs.append((ORIG_CWD / args.input, ORIG_CWD / args.out))
    else:
        ap.error("give --input and --out, or --list")
    if not args.overwrite:
        jobs = [(i, o) for i, o in jobs if not o.exists()]
    print(f"[sam3d] {len(jobs)} input(s) to process", flush=True)
    if not jobs:
        return
    est = build_estimator()
    conv = MHR2SMPL(faces=est.faces, device="cuda")
    t0 = time.time()
    for n, (i, o) in enumerate(jobs, 1):
        try:
            process(i.resolve(), o, est, conv, args)
        except Exception as e:
            print(f"[sam3d]   FAILED {i}: {type(e).__name__}: {e}", flush=True)
        print(f"[sam3d] {n}/{len(jobs)} done, {(time.time() - t0) / 60:.1f} min elapsed", flush=True)


if __name__ == "__main__":
    main()
