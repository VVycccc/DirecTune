#!/bin/bash
cd /home/wangyichen/accelopt-triton
export CUDA_VISIBLE_DEVICES=0
source /home/wangyichen/miniconda3/etc/profile.d/conda.sh
conda activate forge
PROBLEMS=("40_Matmul_Scaling_ResidualAdd" "68_Matmul_Min_Subtract" "29_Matmul_Mish_Mish")
LOGDIR=output/l2val3; mkdir -p "$LOGDIR"
for P in "${PROBLEMS[@]}"; do
  echo "[$(date +%H:%M:%S)] START $P"
  OUT="$LOGDIR/$P"; mkdir -p "$OUT"
  timeout 1500 python main.py --config config.yaml --problem "problems/kb_level2/$P.json" --initial "problems/kb_level2/${P}_initial.py" --output "$OUT" --rounds 3 --breadth 2 --num-samples 1 > "$OUT/run.log" 2>&1
  echo "[$(date +%H:%M:%S)] DONE $P (rc=$?)" | tee -a "$LOGDIR/summary.log"
done
echo "ALL DONE $(date +%H:%M:%S)" | tee -a "$LOGDIR/summary.log"
