#!/bin/bash
# CameraHMR on OpenCap subject2 (every frame) and Fit3D s05 (every 5th frame, as for
# Fast SAM 3D Body), then SMPL -> SKEL. Needs the HSMR outputs (person boxes).
# Start detached from the repo root on student6:
#
#   nohup setsid bash scripts/camerahmr/run_all.sh > outputs/camerahmr/logs/run_all.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1   # the RTX 3090
mkdir -p outputs/camerahmr/logs
~/.conda/envs/camerahmr/bin/python scripts/hsmr/make_job_lists.py camerahmr
~/.conda/envs/camerahmr/bin/python scripts/camerahmr/run_camerahmr.py --list outputs/camerahmr/lists/opencap_subject2.txt --stride 1
~/.conda/envs/camerahmr/bin/python scripts/camerahmr/run_camerahmr.py --list outputs/camerahmr/lists/fit3d_s05.txt --stride 5
touch outputs/camerahmr/DONE
# SKEL alignment uses the fast_sam_3d_body env (see scripts/sam3d/smpl_to_skel.py)
~/.conda/envs/fast_sam_3d_body/bin/python scripts/sam3d/smpl_to_skel.py --model camerahmr > outputs/camerahmr/logs/skel.log 2>&1
echo "all done"
