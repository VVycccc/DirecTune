#!/bin/bash
# 补跑验证 3-5（方向 0）。串行（单 GPU cuda:0），每 run 带 timeout 防挂起，失败不阻断后续。
# 验证3 A/B: 14题 direction-OFF（对比已跑的 direction-ON 0.1259ms/35.8×）
# 验证4 回归: 45题 / 76题 direction-ON（确认不破坏已知加速 + champion 纯 Triton）
# 验证5 classic no-op: classic + direction-on（确认方向开关对 classic 是 no-op、无崩溃）
cd /home/wangyichen/accelopt-triton
PY=/home/wangyichen/miniconda3/envs/forge/bin/python3
export CUDA_VISIBLE_DEVICES=0

echo "===== [1/4] 14题 direction-OFF (A/B baseline) ====="
timeout 2700 $PY main.py --config config_direction_off.yaml \
    --problem problems/kb_level2/14_Gemm_Divide_Sum_Scaling.json \
    --initial problems/kb_level2/14_Gemm_Divide_Sum_Scaling_initial.py \
    --output output/verify_14_off --rounds 3 --breadth 2 --num-samples 1 \
    > output/verify_14_off.log 2>&1
echo "[1/4] 14-OFF exit=$? (124=timeout)"

echo "===== [2/4] 45题 direction-ON (regression) ====="
timeout 2700 $PY main.py --config config_direction.yaml \
    --problem problems/kb_level2/45_Gemm_Sigmoid_LogSumExp.json \
    --initial problems/kb_level2/45_Gemm_Sigmoid_LogSumExp_initial.py \
    --output output/verify_45_on --rounds 3 --breadth 2 --num-samples 1 \
    > output/verify_45_on.log 2>&1
echo "[2/4] 45-ON exit=$? (124=timeout)"

echo "===== [3/4] 76题 direction-ON (regression) ====="
timeout 2700 $PY main.py --config config_direction.yaml \
    --problem problems/kb_level2/76_Gemm_Add_ReLU.json \
    --initial problems/kb_level2/76_Gemm_Add_ReLU_initial.py \
    --output output/verify_76_on --rounds 3 --breadth 2 --num-samples 1 \
    > output/verify_76_on.log 2>&1
echo "[3/4] 76-ON exit=$? (124=timeout)"

echo "===== [4/4] classic + direction-ON no-op smoke (level1, 1 round) ====="
timeout 1200 $PY main.py --config config_direction_classic.yaml \
    --problem problems/kb_level1/01_square_matrix_multiplication.json \
    --initial problems/kb_level1/01_square_matrix_multiplication_initial.py \
    --output output/verify_classic_noop --rounds 1 --breadth 2 --num-samples 1 \
    > output/verify_classic_noop.log 2>&1
echo "[4/4] classic-noop exit=$? (124=timeout)"

echo "===== ALL VERIFY DONE ====="
