#!/bin/bash
# SMPL -> SKEL for Fast SAM 3D Body only (waits for new outputs until outputs/sam3d/DONE).
#   nohup setsid bash scripts/sam3d/run_skel_sam3d.sh > outputs/sam3d/logs/run_skel_sam3d.log 2>&1 &
cd "$(dirname "$0")/../.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
~/.conda/envs/fast_sam_3d_body/bin/python scripts/sam3d/smpl_to_skel.py --model sam3d --wait >> outputs/sam3d/logs/skel.log 2>&1
