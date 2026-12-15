"""HSMR speed on the GPU, stage by stage (see scripts/speed_common.py).

    python scripts/hsmr/benchmark_fps.py      # on student6, hsmr env, CUDA_VISIBLE_DEVICES set

Stages: ViTDet-H person detector (as run_hsmr.py: 512 px, batch 16), HSMR forward
(ViT backbone + head + SKEL forward) at batch 1, 16 and 64. The 3090 is shared, so the
GPU load at the end is recorded too.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "hsmr"))
sys.path.insert(0, str(REPO / "scripts"))
from run_hsmr import (DEFAULT_HSMR_ROOT, DEFAULT_DET_CKPT, IMG_MEAN_255, IMG_STD_255,  # noqa: E402
                      build_detector, build_inference_pipeline, detect_and_crop, load_frames)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from speed_common import VIDEO, N_FRAMES, save, timeit  # noqa: E402

frames, _, _, _ = load_frames(VIDEO, N_FRAMES, 1)
det = build_detector(DEFAULT_DET_CKPT, 16, 512, "cuda:0")
stages = {}
t = timeit(lambda: det(frames[:16]), n_warm=1, n_rep=3)
stages["detector (ViTDet-H, 512 px)"] = dict(ms_per_frame=t / 16 * 1000, batch=16)
patches, _, _ = detect_and_crop(frames, det, 1)
del det
torch.cuda.empty_cache()
pipe = build_inference_pipeline(model_root=DEFAULT_HSMR_ROOT, device="cuda:0")
x_all = ((patches - IMG_MEAN_255) / IMG_STD_255).transpose(0, 3, 1, 2).astype(np.float32)


def fwd(x):
    with torch.no_grad():
        o = pipe(x)
        pipe.skel_model(poses=o["pd_params"]["poses"], betas=o["pd_params"]["betas"], skelmesh=False)


for bs in (1, 16, 64):
    t = timeit(lambda: fwd(x_all[:bs]), n_warm=5, n_rep=20)
    stages[f"HSMR forward (SKEL out), batch {bs}"] = dict(ms_per_frame=t / bs * 1000, batch=bs)
save("hsmr", stages, ["HSMR predicts SKEL directly: no conversion step.",
                      "run_hsmr.py runs the detector on every 10th (Fit3D) / 5th (OpenCap) frame only."])
