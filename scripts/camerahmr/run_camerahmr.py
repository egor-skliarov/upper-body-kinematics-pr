"""Run CameraHMR on videos and save SMPL parameters + joints.

Run on student6 inside the `camerahmr` conda env, from the repo root:

    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1   # the RTX 3090
    python scripts/camerahmr/run_camerahmr.py --list outputs/camerahmr/lists/fit3d_s05.txt --stride 5

Same model, crops and camera handling as upstream `mesh_estimator.HumanMeshEstimator`,
with these differences:
  * person boxes are taken from the HSMR run (outputs/hsmr/..., `bbx_cs`, rescaled to
    the original frame). Both use the
    same ViTDet-H detector weights (model_final_f05665.pkl); HSMR's square box (centre,
    size) equals CameraHMR's box size max(w, h) for upright people. This saves running
    the ~1 s/frame detector again. Frames without an HSMR box are skipped.
  * the HumanFoV network (focal length) runs once per video, on the middle frame, since
    every camera is static; upstream runs it on every image.
  * frames are batched (upstream: one image at a time), one person per frame.

Output .npz (N frames; metres, camera frame x right, y down, z forward):
  frame_idx (N,), box_center (N, 2), box_size (N,), focal_length ()
  smpl_global_orient (N, 3), smpl_body_pose (N, 69)   axis-angle
  smpl_betas (N, 10), smpl_transl (N, 3)               transl = full-image camera translation
  smpl_joints (N, 24, 3)                               neutral SMPL joints incl. transl
  n_frames, fps
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CH = REPO / "external" / "CameraHMR"
ORIG_CWD = Path.cwd()
os.chdir(CH)  # CameraHMR's data paths are relative to its root
sys.path.insert(0, str(CH))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import default_collate  # noqa: E402

from core.camerahmr_model import CameraHMR  # noqa: E402
from core.cam_model.fl_net import FLNet  # noqa: E402
from core.constants import CHECKPOINT_PATH, CAM_MODEL_CKPT, SMPL_MODEL_PATH, NUM_BETAS  # noqa: E402
from core.datasets.dataset import Dataset  # noqa: E402
from core.utils import recursive_to  # noqa: E402
from core.utils.geometry import batch_rot2aa  # noqa: E402
from mesh_estimator import HumanMeshEstimator  # noqa: E402
import smplx  # noqa: E402


class Estimator(HumanMeshEstimator):
    """Upstream estimator without the detector (boxes come from the HSMR run)."""

    def __init__(self):  # noqa: super().__init__ would also load the 2.6 GB detector
        self.device = torch.device("cuda")
        self.model_type = "smpl"
        self.model = CameraHMR.load_from_checkpoint(CHECKPOINT_PATH, strict=False, model_type="smpl").to(self.device).eval()
        self.cam_model = FLNet()
        self.cam_model.load_state_dict(torch.load(CAM_MODEL_CKPT)["state_dict"])
        self.cam_model.eval()
        self.body_model = smplx.SMPLLayer(model_path=SMPL_MODEL_PATH, num_betas=NUM_BETAS).to(self.device)
        from torchvision.transforms import Normalize
        from core.constants import IMAGE_MEAN, IMAGE_STD
        self.normalize_img = Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)


def read_frames(path: Path, stride: int, max_frames: int | None):
    cap = cv2.VideoCapture(str(path))
    n_total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
    frames, idx, i = [], [], 0
    while True:
        ok, f = cap.read()
        if not ok or (max_frames and len(frames) >= max_frames):
            break
        if i % stride == 0:
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))  # upstream feeds RGB to its Dataset
            idx.append(i)
        i += 1
    cap.release()
    return frames, np.array(idx), n_total, fps


def process(path: Path, out_path: Path, hsmr_path: Path, est: Estimator, args):
    t0 = time.time()
    frames, fidx, n_total, fps = read_frames(path, args.stride, args.max_frames)
    h = np.load(hsmr_path)
    H, W = frames[0].shape[:2]
    # run_hsmr.py resizes frames taller than 1080 px with flex_resize_img(f, (1080, -1)),
    # which sets the WIDTH to 1080 (OpenCap 720x1280 -> 1080x1920), so its boxes are in
    # that frame: scale them back by W / 1080.
    ratio = W / 1080.0 if H > 1080 else 1.0
    box = {int(f): cs * ratio for f, cs in zip(h["frame_idx"], h["bbx_cs"])}
    keep = [k for k, f in enumerate(fidx) if int(f) in box]
    if not keep:
        print(f"[camerahmr]   SKIP {path}: no HSMR boxes", flush=True)
        return
    with torch.no_grad():
        cam_int = est.get_cam_intrinsics(frames[keep[len(keep) // 2]])
    items = []
    for k in keep:
        cs = box[int(fidx[k])]
        ds = Dataset(frames[k], cs[None, :2], np.array([[cs[2], cs[2]]]) / 200.0, cam_int, False, str(path))
        items.append(ds[0])
    res = {k: [] for k in ("smpl_global_orient", "smpl_body_pose", "smpl_betas", "smpl_transl", "smpl_joints")}
    t_model = 0.0
    for s in range(0, len(items), args.bs):
        batch = recursive_to(default_collate(items[s:s + args.bs]), est.device)
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            params, cam, _ = est.model(batch)
            _, joints, cam_t = est.get_output_mesh(params, cam, batch)
        torch.cuda.synchronize()
        t_model += time.perf_counter() - t
        B = cam_t.shape[0]
        res["smpl_global_orient"].append(batch_rot2aa(params["global_orient"].reshape(-1, 3, 3)).reshape(B, 3).cpu().numpy())
        res["smpl_body_pose"].append(batch_rot2aa(params["body_pose"].reshape(-1, 3, 3)).reshape(B, 69).cpu().numpy())
        res["smpl_betas"].append(params["betas"].reshape(B, -1).cpu().numpy())
        res["smpl_transl"].append(cam_t.cpu().numpy())
        res["smpl_joints"].append((joints[:, :24] + cam_t[:, None]).cpu().numpy())
    res = {k: np.concatenate(v).astype(np.float32) for k, v in res.items()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npz")
    cs = np.stack([box[int(fidx[k])] for k in keep])
    np.savez_compressed(tmp, **res, frame_idx=fidx[keep], box_center=cs[:, :2], box_size=cs[:, 2],
                        focal_length=cam_int[0, 0], n_frames=n_total, fps=fps,
                        model_ms_per_frame=t_model / len(keep) * 1000)
    tmp.rename(out_path)
    print(f"[camerahmr] {path}: {len(keep)}/{len(fidx)} frames, model {t_model / len(keep) * 1000:.1f} ms/frame, "
          f"saved in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", type=Path, required=True, help="text file of 'input<TAB>output.npz' lines")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()
    jobs = []
    for line in (ORIG_CWD / args.list).read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            i, o = line.split("\t")
            parts = Path(o).parts  # .../<opencap|fit3d>/<subject>/... -> same path under outputs/hsmr
            ds = next(k for k, q in enumerate(parts) if q in ("opencap", "fit3d"))
            hs = REPO / "outputs" / "hsmr" / Path(*parts[ds:])
            jobs.append((REPO / i, REPO / o, hs))
    if not args.overwrite:
        jobs = [j for j in jobs if not j[1].exists()]
    print(f"[camerahmr] {len(jobs)} input(s) to process", flush=True)
    if not jobs:
        return
    est = Estimator()
    t0 = time.time()
    for n, (i, o, hs) in enumerate(jobs, 1):
        try:
            process(i.resolve(), o, hs, est, args)
        except Exception as e:
            print(f"[camerahmr]   FAILED {i}: {type(e).__name__}: {e}", flush=True)
        print(f"[camerahmr] {n}/{len(jobs)} done, {(time.time() - t0) / 60:.1f} min elapsed", flush=True)


if __name__ == "__main__":
    main()
