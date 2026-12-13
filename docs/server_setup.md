# CP student server setup

Inference for this project runs on a CP (Institute for Computational Perception) student server
(`studentN.cp.jku.at`), not locally on the Mac, because it needs a CUDA GPU.

## Picking a server / GPU

The installed PyTorch builds used here only ship CUDA kernels for compute capability (CC) ≥ 7.5
(Turing/Ampere/Ada). Several of the lab's GPUs are older and will fail at build time with errors
like `nvcc fatal: Unsupported gpu architecture 'compute_52'`:

- `student3`: GTX Titan X (CC 5.2), GTX 1080 (CC 6.1) — **incompatible**
- `student6`: 2x GTX 1080 Ti (CC 6.1) — **incompatible**, 1x RTX 3090 (CC 8.6) — **compatible**

This project uses **`student6.cp.jku.at`, GPU index 1 (the RTX 3090)**. Before running anything,
check `nvidia-smi` or https://dashboard.cp.jku.at to confirm the GPU is free (the server is shared
with other students) and note its index.

Every new shell on the server needs:

```bash
export CUDA_VISIBLE_DEVICES=1          # the RTX 3090's index on student6
export TORCH_CUDA_ARCH_LIST="8.6"      # only needed while building CUDA extensions (detectron2, etc.)
```

## Environments

Three conda environments, one per model, so each model's pinned dependencies don't conflict.

### `hsmr`

```bash
cd ~/upper-body-kinematics-pr/external/HSMR
export CUDA_VISIBLE_DEVICES=1
pip install -r requirements.txt
export TORCH_CUDA_ARCH_LIST="8.6"
pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git"
pip install --no-build-isolation "git+https://github.com/mattloper/chumpy"
pip install -e .
pip install -e thirdparty/SKEL
```

Notes:
- `detectron2`'s `setup.py` does `import torch` at build time, so it needs `--no-build-isolation`
  (pip's isolated build sandbox doesn't include the env's already-installed packages).
- `chumpy` does a legacy `import pip` at build time — same fix, same reason.
- `pip install "setuptools<81"` as well: detectron2's model zoo still does `import pkg_resources`,
  which newer setuptools removed (same fix as for `camerahmr`). Without it the detector fails with
  `ModuleNotFoundError: No module named 'pkg_resources'`.
- Model files: `data_inputs/body_models/skel` is a symlink to `~/upper-body-kinematics-pr/body_models/skel`
  (SKEL v1.1.1); the HSMR checkpoint (`data_inputs/released_models/HSMR-ViTH-r1d1`) and the three joint
  regressors are downloaded as in upstream `docs/SETUP.md`. The ViTDet-H detector weights are taken
  from CameraHMR's copy by `scripts/hsmr/run_hsmr.py`.
- Run everything from `external/HSMR` — reconnecting resets the shell's cwd to `~`, which breaks
  the editable installs if you forget to `cd` back.

### `fast_sam_3d_body`

Repo: `yangtiming/Fast-SAM-3D-Body` (not `facebookresearch/sam-3d-body` — that's the slower
baseline the Fast paper accelerates; see Ivan's task-assignment email).

```bash
cd ~/upper-body-kinematics-pr/external/Fast-SAM-3D-Body
export CUDA_VISIBLE_DEVICES=1
export TORCH_CUDA_ARCH_LIST="8.6"   # setup_env.sh builds detectron2 from source internally
bash setup_env.sh
conda activate fast_sam_3d_body
```

Checkpoints: `checkpoints/sam-3d-body-dinov3/model.ckpt` auto-downloads from Hugging Face (gated
access required); `checkpoints/yolo/yolo11m-pose.pt` needs manual placement.

### `camerahmr`

Repo: `pixelite1201/CameraHMR`, pinned to an older `torch==2.0.0+cu118`.

```bash
conda create -n camerahmr python=3.10 -y
conda activate camerahmr
export CUDA_VISIBLE_DEVICES=1

pip install torch==2.0.0 torchvision==0.15.1 torchaudio==2.0.1 --index-url https://download.pytorch.org/whl/cu118

# newer setuptools dropped pkg_resources, which torch 2.0.0's build script still needs
pip install "setuptools<81"

# the server's system CUDA toolkit (13.5) is too new for torch==2.0.0+cu118 — install a
# matching 11.8 toolchain scoped to just this conda env
conda install -c nvidia/label/cuda-11.8.0 cuda-cudart-dev cuda-nvcc libcublas-dev \
  libcusparse-dev libcurand-dev libcusolver-dev libcufft-dev cuda-cccl -y

unset CUDA_HOME
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CONDA_PREFIX/bin:$PATH
nvcc --version   # should report release 11.8, not the system's 13.5

pip install --no-build-isolation -r requirements.txt   # requirements.txt pulls in detectron2
```

Without the scoped CUDA 11.8 toolchain, building `detectron2` against `torch==2.0.0+cu118` fails
hard at import time with `RuntimeError: The detected CUDA version (13.5) mismatches the version
that was used to compile PyTorch (11.8)` — this is a hard check in PyTorch's own build code, not
just a warning.

## Smoke test

```bash
conda activate hsmr && python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
conda activate fast_sam_3d_body && python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
conda activate camerahmr && python -c "import torch, detectron2; print(torch.__version__, torch.cuda.is_available())"
```

All three should print `True` for CUDA availability.

See `docs/hardware.md` for the server's full hardware specs.
