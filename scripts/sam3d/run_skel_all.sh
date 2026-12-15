#!/bin/bash
# SMPL -> SKEL for CameraHMR (all outputs), then Fast SAM 3D Body (keeps waiting for new
# outputs until outputs/sam3d/DONE). One process at a time, to share the 3090 memory.
#   nohup setsid bash scripts/sam3d/run_skel_all.sh > outputs/sam3d/logs/run_skel_all.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
PY=~/.conda/envs/fast_sam_3d_body/bin/python
$PY scripts/sam3d/smpl_to_skel.py --model camerahmr > outputs/camerahmr/logs/skel.log 2>&1
$PY scripts/sam3d/smpl_to_skel.py --model sam3d --wait > outputs/sam3d/logs/skel.log 2>&1
echo "skel done $(date)"
