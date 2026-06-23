#!/bin/bash
# v5 验证：3 道 level2 Gemm/Matmul 融合题，串行子进程隔离
cd /home/wangyichen/accelopt-triton
export CUDA_VISIBLE_DEVICES=0
source /home/wangyichen/miniconda3/etc/profile.d/conda.sh
conda activate forge

PROBLEMS=(
  "76_Gemm_Add_ReLU"
  "12_Gemm_Multiply_LeakyReLU"
  "9_Matmul_Subtract_Multiply_ReLU"
)

LOGDIR=output/l2val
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
