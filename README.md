# 3D Upper-Body Kinematics from Single-Camera Video

Practical Work in AI, JKU Linz (WS 2026/27). Student: Egor Skliarov. Supervisor: Ivan Pilkov, Institute of Computational Perception.

## Project goal
Estimate 3D joint centres and ISB joint angles (head, trunk, shoulders, elbows, wrists) from RGB video.
Part A benchmarks HSMR, Fast SAM 3D Body and a third model in a common format (joint centres, SKEL parameters, ISB angles).
Part B distils the best model into a fast student network.

## Setup
_To be added in week 2._

## Required downloads
Licensed files are not included in this repository. Download them yourself:

| File | Source | Licence | Target folder |
| --- | --- | --- | --- |
| SKEL v1.1.1 | https://skel.is.tue.mpg.de | MPI non-commercial | `body_models/skel/` |
| SMPL | https://smpl.is.tue.mpg.de | MPI non-commercial | `body_models/smpl/` |
| SMPL-X | https://smpl-x.is.tue.mpg.de | MPI non-commercial | `body_models/smplx/` |
| SAM 3D Body (dinov3) | https://huggingface.co/facebook/sam-3d-body-dinov3 | SAM License (gated) | `checkpoints/sam-3d-body-dinov3/` |
| MHR | https://github.com/facebookresearch/MHR (git submodule) | Apache 2.0 | `external/MHR/` — run `git submodule update --init` |


## Reproducing results
_To be added._
