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

### HSMR (Part A)
Runs on student6 in the `hsmr` env (setup: `docs/server_setup.md`). Code: `scripts/hsmr/`.

```bash
cd ~/upper-body-kinematics-pr
conda activate hsmr
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1     # RTX 3090
python scripts/hsmr/make_job_lists.py                           # outputs/hsmr/lists/*.txt
python scripts/hsmr/run_hsmr.py --list outputs/hsmr/lists/opencap_subject2.txt --det_every 5
python scripts/hsmr/run_hsmr.py --list outputs/hsmr/lists/fit3d_s05.txt --det_every 10
python scripts/hsmr/evaluate_hsmr.py                            # results/hsmr/
```

- `run_hsmr.py` saves one `.npz` per video under `outputs/hsmr/{opencap,fit3d}/...` with the SKEL pose (46 DOFs) and shape, SKEL's 24 joint centres, SMPL-style joints regressed from the SKEL mesh, and the detection boxes. Single image check: `--input <image folder> --out <file>.npz --render`.
- The person detector (ViTDet-H) is the slow part (~1 s/frame on the shared 3090), so it runs on every 5th/10th frame and the box is interpolated. The detector weights are read from `external/CameraHMR/data/pretrained-models/model_final_f05665.pkl` (same file CameraHMR uses), so nothing extra is downloaded.
- `evaluate_hsmr.py` writes per-video CSVs and `results/hsmr/summary.md`:
  - **Fit3D**: GT joints moved into each camera frame (`R (x - T)`), mid-hip-aligned MPJPE and PA-MPJPE on 13 joints, and ISB angles from positions (`scripts/isb_angles.py`) with and without the per-video constant offset.
  - **OpenCap**: HSMR's native SKEL angles vs OpenSim IK from marker mocap (`OpenSimData/Mocap/IK/*.mot`). SKEL uses the same OpenSim coordinate names; the trunk is SKEL lumbar + thorax. The time offset between video and mocap is found per video by cross-correlating hip and knee angles.
- Fit3D `joints3d_25` order: legs are **1-3 left, 4-6 right** (not Human3.6M order); hand points are 22 (left) and 24 (right). See `FIT3D_J25` in `scripts/isb_angles.py`.

### Fast SAM 3D Body and CameraHMR (Part A)
Run on student6 after the HSMR run (CameraHMR reuses HSMR's person boxes). Code: `scripts/sam3d/`, `scripts/camerahmr/`.

```bash
cd ~/upper-body-kinematics-pr
git clone https://github.com/facebookresearch/MHR.git external/MHR          # official MHR <-> SMPL tool
~/.conda/envs/camerahmr/bin/python scripts/sam3d/make_smpl_nochumpy.py     # SMPL without chumpy (once)
nohup setsid bash scripts/sam3d/run_all.sh > outputs/sam3d/logs/run_all.log 2>&1 &
nohup setsid bash scripts/camerahmr/run_all.sh > outputs/camerahmr/logs/run_all.log 2>&1 &
nohup setsid bash scripts/run_speed_benchmarks.sh > results/speed/benchmarks.log 2>&1 &   # waits for the batches
~/.conda/envs/hsmr/bin/python scripts/evaluate_models.py                   # results/model_comparison/
```

- **Fast SAM 3D Body** (`run_sam3d.py`, env `fast_sam_3d_body`): YOLO11m-pose detector and SAM 3D Body with body and hand decoders on every frame, upstream `run_demo.sh` settings without TensorRT / `torch.compile`, no FOV estimator (default focal length = image diagonal). The MHR mesh is converted to SMPL with Meta's official tool (`external/MHR/tools/mhr_smpl_conversion`, PyTorch fit with `fast_fitting`), see `mhr_to_smpl.py`.
- **CameraHMR** (`run_camerahmr.py`, env `camerahmr`): upstream crops and full-image camera, HumanFoV focal length once per video, boxes from the HSMR run (same ViTDet-H weights).
- **SMPL -> SKEL** (`sam3d/smpl_to_skel.py`, for both models): the official SKEL alignment (`external/SKEL/skel/alignment`, default config) to the SKEL male model, like HSMR. Frames of several videos are fitted together in batches of 3000; the alignment is an LBFGS optimisation whose cost hardly depends on the batch size.
- Frames: OpenCap subject2 every frame, Fit3D s05 every 5th frame (SAM 3D Body takes ~0.4 s per frame on the shared 3090). `evaluate_models.py` scores all three models on the same frames of each video.
- Speed: `scripts/{hsmr,sam3d,camerahmr}/benchmark_fps.py` time each stage on the same 64 frames; `scripts/write_speed_table.py` writes `results/inference_speed.md`.
