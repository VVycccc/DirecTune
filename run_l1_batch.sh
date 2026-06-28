#!/bin/bash
# 多跑几道 level1 direction-ON（方向 0）。串行（单 GPU），-u 无缓冲，每 run timeout 3300s。
# 4 道 Model-style（Fuser 路径）：13 matmul_symmetric / 18 matmul_transposed_both /
# 88 mingptnewgelu / 12 matmul_diagonal。避开 conv（写不出）+ 大张量（OOM）。
cd /home/wangyichen/accelopt-triton
PY=/home/wangyichen/miniconda3/envs/forge/bin/python3
export CUDA_VISIBLE_DEVICES=0

run_one () {
  local name="$1"
  echo "===== $name (direction-ON) ====="
  timeout 3300 $PY -u main.py --config config_direction.yaml \
    --problem "problems/kb_level1/${name}.json" \
    --initial "problems/kb_level1/${name}_initial.py" \
    --output "output/direction_l1_${name}" --rounds 3 --breadth 2 --num-samples 1 \
    > "output/direction_l1_${name}.log" 2>&1
  echo "[$name] exit=$? (124=timeout)"
}

run_one 13_matmul_for_symmetric_matrices
run_one 18_matmul_with_transposed_both
run_one 88_mingptnewgelu
run_one 12_matmul_with_diagonal_matrices
echo "===== ALL 4 LEVEL1 DONE ====="
