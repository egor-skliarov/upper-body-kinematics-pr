#!/bin/bash
# Fast SAM 3D Body on OpenCap subject2 (every frame) and Fit3D s05 (every 5th frame), then
# SMPL -> SKEL for everything. Start detached from the repo root on student6:
#
#   nohup setsid bash scripts/sam3d/run_all.sh > outputs/sam3d/logs/run_all.log 2>&1 &
#
# The SKEL alignment runs alongside (it waits for full batches of 3000 frames) and stops
# once the DONE file is written.
set -u
cd "$(dirname "$0")/../.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1   # the RTX 3090
PY=~/.conda/envs/fast_sam_3d_body/bin/python
mkdir -p outputs/sam3d/logs
rm -f outputs/sam3d/DONE
$PY scripts/hsmr/make_job_lists.py sam3d
$PY scripts/sam3d/smpl_to_skel.py --model sam3d --wait > outputs/sam3d/logs/skel.log 2>&1 &
$PY scripts/sam3d/run_sam3d.py --list outputs/sam3d/lists/opencap_subject2.txt --stride 1
$PY scripts/sam3d/run_sam3d.py --list outputs/sam3d/lists/fit3d_s05.txt --stride 5
touch outputs/sam3d/DONE
wait
echo "all done"
