#!/bin/bash
# 统一入口 GPU 验证：3 道串行，-u + timeout 3300s。
# 13 Model式 level1（验证 2× 生成修复 → 1× v3 + 完成 + champion Triton）
# 14 level2（验证去 Fuser 后 akg+shim seed 不回归 + search 仍发现 ⑤）
# 01 函数式 level1（回归，仍 1× v3 + champion Triton）
cd /home/wangyichen/accelopt-triton
PY=/home/wangyichen/miniconda3/envs/forge/bin/python3
export CUDA_VISIBLE_DEVICES=0

run_one () {
  local lvl="$1" name="$2"
  echo "===== [$lvl] $name (unified entry, direction-ON) ====="
  timeout 3300 $PY -u main.py --config config_direction.yaml \
    --problem "problems/kb_${lvl}/${name}.json" \
    --initial "problems/kb_${lvl}/${name}_initial.py" \
    --output "output/unify_${name}" --rounds 3 --breadth 2 --num-samples 1 \
    > "output/unify_${name}.log" 2>&1
  echo "[$name] exit=$? (124=timeout)"
}

run_one level1 13_matmul_for_symmetric_matrices
run_one level2 14_Gemm_Divide_Sum_Scaling
run_one level1 01_square_matrix_multiplication
echo "===== ALL UNIFY VERIFY DONE ====="
