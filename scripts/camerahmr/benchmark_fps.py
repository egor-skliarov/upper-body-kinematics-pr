"""CameraHMR speed on the GPU, stage by stage (see scripts/speed_common.py).

    python scripts/camerahmr/benchmark_fps.py      # on student6, camerahmr env

Stages: ViTDet-H detector (upstream setting: full image, one image at a time), HumanFoV
focal-length network (upstream: on the CPU, once per image), CameraHMR forward
(ViT-H backbone + head + SMPL layer) at batch 1, 16, 64.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "camerahmr"))
from speed_common import read_frames, save, timeit  # noqa: E402
import run_camerahmr as R  # noqa: E402  (changes into external/CameraHMR)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import default_collate  # noqa: E402
from mesh_estimator import HumanMeshEstimator  # noqa: E402

frames = read_frames()
full = HumanMeshEstimator()  # upstream class, with its detector
stages = {}
img = frames[0]
t = timeit(lambda: full.detector(img), n_warm=2, n_rep=5)
stages["detector (ViTDet-H, full image)"] = dict(ms_per_frame=t * 1000, batch=1)
with torch.no_grad():
    t = timeit(lambda: full.get_cam_intrinsics(img), n_warm=2, n_rep=5)
stages["HumanFoV focal length (CPU, upstream)"] = dict(ms_per_frame=t * 1000, batch=1)
det = full.detector(img)["instances"]
b = det.pred_boxes.tensor[(det.pred_classes == 0) & (det.scores > 0.5)].cpu().numpy()[0]
cam_int = full.get_cam_intrinsics(img)
items = [R.Dataset(f, ((b[:2] + b[2:]) / 2)[None], ((b[2:] - b[:2]) / 200.0)[None], cam_int, False, "x")[0] for f in frames]
del full.detector
torch.cuda.empty_cache()


def fwd(bs):
    batch = R.recursive_to(default_collate(items[:bs]), full.device)
    with torch.no_grad():
        params, cam, _ = full.model(batch)
        full.get_output_mesh(params, cam, batch)


for bs in (1, 16, 64):
    t = timeit(lambda: fwd(bs), n_warm=5, n_rep=20)
    stages[f"CameraHMR forward (SMPL out), batch {bs}"] = dict(ms_per_frame=t / bs * 1000, batch=bs)
save("camerahmr", stages, ["Output is SMPL; SKEL needs the SMPL -> SKEL alignment (see sam3d.json / smpl_to_skel logs)."])
