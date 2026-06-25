#!/bin/bash
cd /home/wangyichen/accelopt-triton
export CUDA_VISIBLE_DEVICES=0
source /home/wangyichen/miniconda3/etc/profile.d/conda.sh
conda activate forge
PROBLEMS=("24_logsoftmax" "03_batched_matrix_multiplication" "11_4d_tensor_matrix_multiplication" "18_matmul_with_transposed_both" "23_softmax")
LOGDIR=output/l1val2; mkdir -p "$LOGDIR"
for P in "${PROBLEMS[@]}"; do
  echo "[$(date +%H:%M:%S)] START $P"
  OUT="$LOGDIR/$P"; mkdir -p "$OUT"
  timeout 1800 python main.py --config config.yaml --problem "problems/kb_level1/$P.json" --initial "problems/kb_level1/${P}_initial.py" --output "$OUT" --rounds 3 --breadth 2 --num-samples 1 > "$OUT/run.log" 2>&1
  echo "[$(date +%H:%M:%S)] DONE $P (rc=$?)" | tee -a "$LOGDIR/summary.log"
done
echo "ALL DONE $(date +%H:%M:%S)" | tee -a "$LOGDIR/summary.log"
