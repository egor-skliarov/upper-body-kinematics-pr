"""Fast SAM 3D Body speed on the GPU, stage by stage (see scripts/speed_common.py).

    python scripts/sam3d/benchmark_fps.py      # on student6, fast_sam_3d_body env

Stages (settings as in run_sam3d.py):
  * the whole per-image pipeline (YOLO11m-pose detector + SAM 3D Body, body + hand
    decoders), one image at a time as upstream;
  * the same with the person box given (no detector);
  * MHR -> SMPL (official MHR tool, PyTorch fast fitting) at batch 1 and 256;
  * SMPL -> SKEL (official SKEL alignment) on 3000 frames at once, as in smpl_to_skel.py
    (also used for CameraHMR). This is an iterative optimisation (LBFGS), so it runs once.
"""
import contextlib
import io
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "sam3d"))
from speed_common import read_frames, save, timeit  # noqa: E402
import run_sam3d as R  # noqa: E402  (sets the env settings, changes into Fast-SAM-3D-Body)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mhr_to_smpl import MHR2SMPL  # noqa: E402

frames = read_frames()
est = R.build_estimator()
stages, k = {}, [0]


def run(**kw):
    f = frames[k[0] % len(frames)]
    k[0] += 1
    with contextlib.redirect_stdout(io.StringIO()):
        return est.process_one_image(f, hand_box_source="yolo_pose", **kw)


t = timeit(run, n_warm=3, n_rep=30)
stages["detector + SAM 3D Body (full), per image"] = dict(ms_per_frame=t * 1000, batch=1)
outs = [run() for _ in range(len(frames))]
box = outs[0][0]["bbox"][None]
t = timeit(lambda: run(bboxes=box), n_warm=3, n_rep=30)
stages["SAM 3D Body (full) with given box, per image"] = dict(ms_per_frame=t * 1000, batch=1)

conv = MHR2SMPL(faces=est.faces, device="cuda")
o = [dict(pred_vertices=x[0]["pred_vertices"], pred_cam_t=x[0]["pred_cam_t"]) for x in outs]
o256 = (o * 4)[:256]
quiet = contextlib.redirect_stderr(io.StringIO())
with quiet:
    t = timeit(lambda: conv(o[:1]), n_warm=1, n_rep=5)
    stages["MHR -> SMPL (official tool, fast fitting), batch 1"] = dict(ms_per_frame=t * 1000, batch=1)
    t = timeit(lambda: conv(o256), n_warm=1, n_rep=3)
    stages["MHR -> SMPL (official tool, fast fitting), batch 256"] = dict(ms_per_frame=t / 256 * 1000, batch=256)
    params, _, _ = conv(o)
del est
torch.cuda.empty_cache()

from smpl_to_skel import NeutralSmplSkelFitter  # noqa: E402
fitter = NeutralSmplSkelFitter("cuda")
n = 3000
rep = lambda a: np.concatenate([a] * (n // len(a) + 1))[:n]  # noqa: E731
poses = rep(np.concatenate([params["global_orient"], params["body_pose"]], 1))
with quiet, contextlib.redirect_stdout(io.StringIO()):
    torch.cuda.synchronize()
    t = time.perf_counter()
    fitter.run_fit(rep(params["transl"]), rep(params["betas"]), poses, batch_size=n)
    torch.cuda.synchronize()
    t = time.perf_counter() - t
stages[f"SMPL -> SKEL (official SKEL alignment), batch {n}"] = dict(ms_per_frame=t / n * 1000, batch=n)
save("sam3d", stages, ["No TensorRT / torch.compile (upstream run_demo.sh uses them; on the 3090 compile gave no gain).",
                       "The SMPL -> SKEL row also applies to CameraHMR."])
