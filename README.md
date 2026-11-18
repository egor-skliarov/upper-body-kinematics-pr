# 3D Upper-Body Kinematics from Single-Camera Video

Practical Work in AI, JKU Linz (WS 2026/27). Student: Egor Skliarov. Supervisor: Ivan Pilkov, Institute of Computational Perception.

## Project goal
Estimate 3D joint centres and ISB joint angles (head, trunk, shoulders, elbows, wrists) from RGB video.
Part A benchmarks HSMR, Fast SAM 3D Body and a third model in a common format (joint centres, SKEL parameters, ISB angles).
Part B distils the best model into a fast student network.

## Setup
Upstream code is included as git submodules in `external/` (MHR, HSMR with its SKEL submodule, sam-3d-body):

```bash
git clone --recursive <this repo>        # or, in an existing clone:
git submodule update --init --recursive
```

The project uses three conda environments, so that the upstream models' pinned dependencies never conflict with each other or with our own code:

| Env | Python | Purpose | Created with |
| --- | --- | --- | --- |
| `ubk-pr` | 3.12 | Our code: evaluation, ISB angles, MHR/SMPL(-X)/SKEL conversions, Part B | `conda env create -f environment.yml` |
| `hsmr` | 3.10 | Running HSMR inference | `bash scripts/setup_envs.sh hsmr` |
| `sam3d` | 3.11 | Running SAM 3D Body inference (incl. MoGe FOV estimator) | `bash scripts/setup_envs.sh sam3d` |

The model envs only write predictions to disk; `ubk-pr` reads them and converts everything to the common format.
Exact package versions of the model envs are recorded in `envs/*.freeze.txt`.

Rules that keep the envs working:
- In `ubk-pr`, PyTorch, pymomentum and scikit-learn come from conda-forge. Never `pip install torch` there: the PyPI wheel brings a second OpenMP runtime and Python aborts with `OMP: Error #15`.
- In `hsmr`, keep `numpy<2` and `opencv-python<4.11` (SKEL needs `moderngl-window==2.4.6`, which needs numpy 1.x).
- In `sam3d`, MoGe is pinned to 2.0.0 (`925b8ed`), because MoGe 3.x needs `triton`, which is not available on macOS.
- Run `setup_envs.sh` for one env at a time, not in parallel.

Tested on macOS (Apple Silicon, CPU/MPS only). Large-scale inference is expected to run on a CUDA machine; there, install the CUDA build of PyTorch first.

## Required downloads
Licensed files are not included in this repository. Download them yourself:

| File | Source | Licence | Target folder |
| --- | --- | --- | --- |
| SKEL v1.1.1 | https://skel.is.tue.mpg.de | MPI non-commercial | `body_models/skel/` |
| SMPL | https://smpl.is.tue.mpg.de | MPI non-commercial | `body_models/smpl/` |
| SMPL-X | https://smpl-x.is.tue.mpg.de | MPI non-commercial | `body_models/smplx/` |
| SAM 3D Body (dinov3) | https://huggingface.co/facebook/sam-3d-body-dinov3 | SAM License (gated) | `checkpoints/sam-3d-body-dinov3/` |
| MHR | https://github.com/facebookresearch/MHR (git submodule) | Apache 2.0 | `external/MHR/` — run `git submodule update --init` |
| HSMR code | https://github.com/IsshikiHugh/HSMR (git submodule) | MIT | `external/HSMR/` |
| SAM 3D Body code | https://github.com/facebookresearch/sam-3d-body (git submodule) | SAM License | `external/sam-3d-body/` |
| Fit3D | https://fit3d.imar.ro/ | Non-commercial research licence (registration required) | `data/fit3d_full/` |

## Dataset notes
OpenCap's model has no wrist joints, so Fit3D is used to supplement coverage of the wrist, forearm pronation/supination and shoulder rotation.
OpenCap's native shoulder angles (`arm_flex`, `arm_add`, `arm_rot`) do not follow the ISB joint angle convention; they need to be converted to ISB before they can be compared with the ISB angles from the other models.
A subset of OpenCap's drop-jump trials (`DJ*`, `DJAsym*`) has a gimbal-lock artifact in the shoulder angles near full overhead extension. These trials are flagged in the `trial_has_ik_artifact` column of `results/opencap_upperbody_check.csv` and excluded from analysis.


## Reproducing results
_To be added._
