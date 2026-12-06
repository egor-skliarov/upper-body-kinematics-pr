# 3D Upper-Body Kinematics from Single-Camera Video

Practical Work in AI, JKU Linz (WS 2026/27). Student: Egor Skliarov. Supervisor: Ivan Pilkov, Institute of Computational Perception.

## Project goal
Estimate 3D joint centres and ISB joint angles (head, trunk, shoulders, elbows, wrists) from RGB video.
Part A benchmarks HSMR, Fast SAM 3D Body and CameraHMR in a common format (joint centres, SKEL parameters, ISB angles).
Part B distils the best model into a fast student network.

## Setup
Upstream code is included as git submodules in `external/`:

| Submodule | Repo |
| --- | --- |
| `external/HSMR` | https://github.com/IsshikiHugh/HSMR |
| `external/SKEL` | https://github.com/MarilynKeller/SKEL |
| `external/CameraHMR` | https://github.com/pixelite1201/CameraHMR |
| `external/Fast-SAM-3D-Body` | https://github.com/yangtiming/Fast-SAM-3D-Body |

```bash
git clone --recursive <this repo>        # or, in an existing clone:
git submodule update --init --recursive
```

Inference runs on a CP student server (CUDA, compute capability ≥ 7.5 required — see `docs/server_setup.md`), not locally on macOS. The Mac is used only for lightweight dev/testing (editing, git, docs).

The project uses three conda environments on the server, one per model, so the upstream models' pinned dependencies never conflict with each other:

| Env | Purpose | Created with |
| --- | --- | --- |
| `hsmr` | Running HSMR inference | see `docs/server_setup.md` |
| `fast_sam_3d_body` | Running Fast SAM 3D Body inference | `bash external/Fast-SAM-3D-Body/setup_env.sh` |
| `camerahmr` | Running CameraHMR inference | see `docs/server_setup.md` |

Full install steps, GPU-pinning requirements, and the fixes needed for each environment are documented in `docs/server_setup.md`.

## Required downloads
Licensed files are not included in this repository. Download them yourself:

| File | Source | Licence | Target folder |
| --- | --- | --- | --- |
| SKEL v1.1.1 | https://skel.is.tue.mpg.de | MPI non-commercial | `body_models/skel/` |
| SMPL | https://smpl.is.tue.mpg.de | MPI non-commercial | `body_models/smpl/` |
| SMPL-X | https://smpl-x.is.tue.mpg.de | MPI non-commercial | `body_models/smplx/` |
| SAM 3D Body (dinov3) checkpoint | https://huggingface.co/facebook/sam-3d-body-dinov3 | SAM License (gated) | `checkpoints/sam-3d-body-dinov3/` |
| YOLO11-pose checkpoint | (see Fast-SAM-3D-Body upstream) | — | `checkpoints/yolo/yolo11m-pose.pt` |
| HSMR code | https://github.com/IsshikiHugh/HSMR (git submodule) | MIT | `external/HSMR/` |
| SKEL code | https://github.com/MarilynKeller/SKEL (git submodule) | MPI non-commercial | `external/SKEL/` |
| CameraHMR code | https://github.com/pixelite1201/CameraHMR (git submodule) | see upstream | `external/CameraHMR/` |
| Fast SAM 3D Body code | https://github.com/yangtiming/Fast-SAM-3D-Body (git submodule) | see upstream | `external/Fast-SAM-3D-Body/` |
| Fit3D | https://fit3d.imar.ro/ | Non-commercial research licence (registration required) | `data/fit3d_full/` |

## Dataset notes
OpenCap's model has no wrist joints, so Fit3D is used to supplement coverage of the wrist, forearm pronation/supination and shoulder rotation.
OpenCap's native shoulder angles (`arm_flex`, `arm_add`, `arm_rot`) do not follow the ISB joint angle convention; they need to be converted to ISB before they can be compared with the ISB angles from the other models.
A subset of OpenCap's drop-jump trials (`DJ*`, `DJAsym*`) has a gimbal-lock artifact in the shoulder angles near full overhead extension. These trials are flagged in the `trial_has_ik_artifact` column of `results/opencap_upperbody_check.csv` and excluded from analysis.

## Reproducing results
_To be added._
