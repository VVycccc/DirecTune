#!/bin/bash
# A+B+C 修复后验证：1 道 level1 + 5 道 level2（含 55 类似 56 的慢 kernel 形状测防超时）
cd /home/wangyichen/accelopt-triton
export CUDA_VISIBLE_DEVICES=0
source /home/wangyichen/miniconda3/etc/profile.d/conda.sh
conda activate forge

declare -a PROBS=(
  "kb_level1|06_matmul_with_large_k_dimension"
  "kb_level2|45_Gemm_Sigmoid_LogSumExp"
  "kb_level2|70_Gemm_Sigmoid_Scaling_ResidualAdd"
  "kb_level2|99_Matmul_GELU_Softmax"
  "kb_level2|55_Matmul_MaxPool_Sum_Scale"
  "kb_level2|53_Gemm_Scaling_Hardtanh_GELU"
)

LOGDIR=output/l2val4; mkdir -p "$LOGDIR"

for entry in "${PROBS[@]}"; do
  level="${entry%%|*}"; P="${entry##*|}"
  echo "[$(date +%H:%M:%S)] START $P"
  OUT="$LOGDIR/$P"; mkdir -p "$OUT"
  timeout 1500 python main.py \
    --config config.yaml \
    --problem "problems/$level/$P.json" \
    --initial "problems/$level/${P}_initial.py" \
    --output "$OUT" \
    --rounds 3 --breadth 2 --num-samples 1 \
    > "$OUT/run.log" 2>&1
  echo "[$(date +%H:%M:%S)] DONE $P (rc=$?)" | tee -a "$LOGDIR/summary.log"
done

echo "ALL DONE $(date +%H:%M:%S)" | tee -a "$LOGDIR/summary.log"
