#!/bin/bash
# 5 类算子 canary 探路：每类一个，direction-ON，观察能否过生成+验证（champion 是否 Triton）。
# 47_sum(reduction 8.6GB) / 89_cumsum(scan 4.3GB) / 19_relu(activation 6.4GB)
# 33_batchnorm(norm 4.3GB 已知难类) / 09_tall_skinny(matmul 8.4MB 安全)
cd /home/wangyichen/accelopt-triton
PY=/home/wangyichen/miniconda3/envs/forge/bin/python3
export CUDA_VISIBLE_DEVICES=0

run_one () {
  local name="$1"
  echo "===== $name (canary, direction-ON) ====="
  timeout 3300 $PY -u main.py --config config_direction.yaml \
    --problem "problems/kb_level1/${name}.json" \
    --initial "problems/kb_level1/${name}_initial.py" \
    --output "output/canary_${name}" --rounds 2 --breadth 2 --num-samples 1 \
    > "output/canary_${name}.log" 2>&1
  echo "[$name] exit=$? (124=timeout)"
}

run_one 47_sum_reduction_over_a_dimension
run_one 89_cumsum
run_one 19_relu
run_one 33_batchnorm
run_one 09_tall_skinny_matrix_multiplication
echo "===== ALL CANARY DONE ====="
