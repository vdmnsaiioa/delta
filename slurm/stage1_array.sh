#!/bin/bash
# Stage 1 at aug-cc-pVTZ on Niflheim: one dimer point per array task.
# Kept deliberately small (low scheduling priority): 4 cores, 10 GB, 90 min per point.
# Measured in the sandbox: aVTZ monomer CCSD(T) ~7 s on 2 cores; a dimer point needs three
# CCSD(T) runs in the 184-function dimer basis plus four DFT functionals — estimate 30–60 min on 4 cores.
# Run a single task first (--array=0) and adjust --time from its wall_s before submitting the rest.
#
#SBATCH --job-name=dpilot-s1
#SBATCH --partition=CHANGE_ME          # a CPU partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=01:30:00
#SBATCH --array=0-62%4                 # 63 points (python stage1_dimer.py --list); at most 4 at once
#SBATCH --output=logs/s1_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
# module load / venv activation goes here, e.g.:
# source ~/venvs/pyscf/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python stage1_dimer.py --index "$SLURM_ARRAY_TASK_ID" --basis aug-cc-pvtz --threads "$SLURM_CPUS_PER_TASK"
