"""Shared helpers for the per-model speed benchmarks (scripts/*/benchmark_fps.py).

Every benchmark times stages on the same 64 frames of one Fit3D video
(s05, camera 60457274, band_pull_apart), with warm-up runs first and
torch.cuda.synchronize() around each timed call, and writes results/speed/<model>.json.
The table is made by scripts/write_speed_table.py.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
VIDEO = REPO / "data/fit3d_full/s05/videos/60457274/band_pull_apart.mp4"
N_FRAMES = 64


def read_frames(n: int = N_FRAMES):
    import cv2
    cap = cv2.VideoCapture(str(VIDEO))
    out = []
    while len(out) < n:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return out


def timeit(fn, n_warm: int = 3, n_rep: int = 10) -> float:
    """Median seconds of fn() over n_rep runs after n_warm warm-up runs."""
    import torch
    for _ in range(n_warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n_rep):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def gpu_state() -> str:
    return subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


def save(model: str, stages: dict, notes: list[str]):
    """stages: name -> dict(ms_per_frame=..., batch=..., what=...)."""
    import torch
    out = dict(model=model, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
               date=time.strftime("%Y-%m-%d %H:%M"), gpu_state_after=gpu_state(), stages=stages, notes=notes)
    fn = REPO / "results" / "speed" / f"{model}.json"
    fn.parent.mkdir(parents=True, exist_ok=True)
    fn.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
