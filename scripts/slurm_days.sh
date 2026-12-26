#!/bin/bash
# One simulated day per array task (MIT Engaging). Usage, from the root of the repository:
#   N=$(wc -l < data/runs_potential.jobs.txt)
#   sbatch --array=1-$N%28 scripts/slurm_days.sh data/runs_potential
#SBATCH -p mit_preemptable --requeue -c 1 --mem=6G -t 01:00:00 -J rtd-days -o data/logs/day_%A_%a.log
module load julia/1.12.6 gurobi/13.0.2
set -e
job=$(mktemp); sed -n "${SLURM_ARRAY_TASK_ID}p" "$1.jobs.txt" > "$job"
julia --project scripts/run_worker.jl "$job" "$1"
