#!/bin/bash
# Serial Stage 1 at aug-cc-pVDZ on the local CPU (restartable: finished points are skipped).
cd "$(dirname "$0")"
N=$(python3 stage1_dimer.py --list | tail -1 | awk '{print $2}')
for i in $(seq 0 $((N-1))); do
  python3 stage1_dimer.py --index $i --basis aug-cc-pvdz --threads 2
done
echo ALL_DONE
