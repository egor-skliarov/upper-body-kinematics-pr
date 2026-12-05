# Hardware

## Local machine (Mac)
- MacBook Pro (Mac17,2), Apple M5 chip, 10 cores (4 performance + 6 efficiency), 16 GB RAM
- Used only for lightweight dev/testing (editing, git, docs) — no training or heavy inference

## CP student server (student6.cp.jku.at)
- GPUs: 2x NVIDIA GTX 1080 Ti (11 GB each, compute capability 6.1), 1x NVIDIA RTX 3090 (24 GB, compute capability 8.6)
  - Only the RTX 3090 (GPU index 1) is used for this project — the installed PyTorch builds only ship CUDA kernels for compute capability ≥7.5, so the two GTX 1080 Ti's are not usable here
- CPU: Intel Xeon E5-2630 v4, 40 threads @ 2.2 GHz
- RAM: 251 GiB total (256 GB DDR4 @ 2133 MHz)
- Disk: `/home/egor-skliarov` — 93 GB total, 44 GB available (53% used as of 5 Dec 2026), synced across all CP Rechenknechts/Studentservers

## Environments → machine mapping
- `hsmr`, `fast_sam_3d_body`, `camerahmr` conda environments all run on student6.cp.jku.at, each with `CUDA_VISIBLE_DEVICES` pinned to GPU index 1 (the RTX 3090)
- Nothing from Task 3 runs locally on the Mac

## Known limits
- Shared server: student6 is used by other students too — check `nvidia-smi` or https://dashboard.cp.jku.at before running jobs, and don't use a GPU that's already occupied
- No job queue/scheduler on CP student servers — coordination is informal
- Home directory quota: 44 GB available as of 5 Dec 2026 — large downloads later (model checkpoints, datasets) will need watching against this
