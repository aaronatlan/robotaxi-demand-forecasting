#!/bin/bash
# End-of-horizon values of the 7 weekdays, before the simulated days.
#SBATCH -p mit_preemptable --requeue -c 4 --mem=16G -t 01:00:00 -J rtd-values -o data/logs/values_%j.log
module load julia/1.12.6 gurobi/13.0.2
julia --project scripts/run_worker.jl values 1 2 3 4 5 6 7 && echo VALUES_OK
