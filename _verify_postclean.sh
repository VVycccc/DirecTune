#!/bin/bash
# 清理后验证：3 道覆盖主路径，direction-ON，--rounds 2。
cd /home/wangyichen/accelopt-triton
PY=/home/wangyichen/miniconda3/envs/forge/bin/python3
export CUDA_VISIBLE_DEVICES=0
run_one () {
  local lvl="$1" name="$2"
  echo "===== [$lvl] $name (post-cleanup verify) ====="
  timeout 3300 $PY -u main.py --config config_direction.yaml \
    --problem "problems/kb_${lvl}/${name}.json" \
    --initial "problems/kb_${lvl}/${name}_initial.py" \
    --output "output/postclean_${name}" --rounds 2 --breadth 2 --num-samples 1 \
    > "output/postclean_${name}.log" 2>&1
  echo "[$name] exit=$? (124=timeout)"
}
run_one level1 90_cumprod
run_one level1 54_conv_standard_3d_square_input_square_kernel
run_one level2 14_Gemm_Divide_Sum_Scaling
echo "===== ALL POSTCLEAN VERIFY DONE ====="
