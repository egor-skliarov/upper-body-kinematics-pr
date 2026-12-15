#!/bin/bash
# Speed benchmarks of all three models, one after the other, once the model batches have
# finished (so they do not slow each other down). From the repo root on student6:
#
#   nohup setsid bash scripts/run_speed_benchmarks.sh > results/speed/benchmarks.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
while pgrep -u "$USER" -f "run_sam3d.py|run_camerahmr.py|smpl_to_skel.py|run_hsmr.py" > /dev/null; do sleep 120; done
echo "batches finished, starting benchmarks $(date)"
~/.conda/envs/hsmr/bin/python scripts/hsmr/benchmark_fps.py
~/.conda/envs/camerahmr/bin/python scripts/camerahmr/benchmark_fps.py
~/.conda/envs/fast_sam_3d_body/bin/python scripts/sam3d/benchmark_fps.py
~/.conda/envs/hsmr/bin/python scripts/write_speed_table.py
~/.conda/envs/hsmr/bin/python scripts/evaluate_models.py > results/model_comparison_eval.log 2>&1
echo "done $(date)"
