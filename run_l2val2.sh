#!/bin/bash
# v3 + 权重缓存 修复后的扩大验证：6 道不同融合类型 level2 题
cd /home/wangyichen/accelopt-triton
export CUDA_VISIBLE_DEVICES=0
source /home/wangyichen/miniconda3/etc/profile.d/conda.sh
conda activate forge

PROBLEMS=(
  "63_Gemm_ReLU_Divide"
  "40_Matmul_Scaling_ResidualAdd"
  "56_Matmul_Sigmoid_Sum"
  "68_Matmul_Min_Subtract"
  "14_Gemm_Divide_Sum_Scaling"
  "29_Matmul_Mish_Mish"
)

LOGDIR=output/l2val2
mkdir -p "$LOGDIR"

for P in "${PROBLEMS[@]}"; do
  echo "============================================================"
  echo "[$(date +%H:%M:%S)] START $P"
  echo "============================================================"
  OUT="$LOGDIR/$P"
  mkdir -p "$OUT"
  timeout 1500 python main.py \
    --config config.yaml \
    --problem "problems/kb_level2/$P.json" \
    --initial "problems/kb_level2/${P}_initial.py" \
    --output "$OUT" \
    --rounds 3 --breadth 2 --num-samples 1 \
    > "$OUT/run.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] DONE $P (rc=$rc)" | tee -a "$LOGDIR/summary.log"
done

echo "ALL DONE $(date +%H:%M:%S)" | tee -a "$LOGDIR/summary.log"
