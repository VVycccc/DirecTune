#!/bin/bash
# 验证 3 个 fix：19_relu(_compare_outputs 分块) + 33/34/36 norm(cwd 路径fix + 34/36 新.pt)。
cd /home/wangyichen/accelopt-triton
PY=/home/wangyichen/miniconda3/envs/forge/bin/python3
export CUDA_VISIBLE_DEVICES=0

run_one () {
  local name="$1"
  echo "===== $name (re-canary after fixes) ====="
  timeout 3300 $PY -u main.py --config config_direction.yaml \
    --problem "problems/kb_level1/${name}.json" \
    --initial "problems/kb_level1/${name}_initial.py" \
    --output "output/recanary_${name}" --rounds 2 --breadth 2 --num-samples 1 \
    > "output/recanary_${name}.log" 2>&1
  echo "[$name] exit=$? (124=timeout)"
}

run_one 19_relu
run_one 33_batchnorm
run_one 34_instancenorm
run_one 36_rmsnorm
echo "===== ALL RECANARY DONE ====="
