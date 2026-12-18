#!/bin/bash
# Submit the circuit belief-scratchpad (v2) chain with Slurm dependencies: data -> 3 trainings (parallel) -> gate -> official.
# Usage: bash /path/to/REPO_ROOT/stage2/circuit/scripts/submit_circuit_v2_chain.sh
set -euo pipefail
S=/path/to/REPO_ROOT/stage2/circuit/scripts
LOG=/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/logs/circuit_v2_chain_job_ids_$(date +%Y%m%dT%H%M%S).txt
D=$(sbatch --parsable "$S/stage2_circuit_v2_data.sbatch")
T1=$(sbatch --parsable --dependency=afterok:$D "$S/stage2_circuit_v2_train_elbo_eig.sbatch")
T2=$(sbatch --parsable --dependency=afterok:$D "$S/stage2_circuit_v2_train_elbo_random.sbatch")
T3=$(sbatch --parsable --dependency=afterok:$D "$S/stage2_circuit_v2_train_exact_bayes_eig.sbatch")
G=$(sbatch --parsable --dependency=afterok:$T1:$T2:$T3 "$S/stage2_circuit_v2_gate_synthetic200.sbatch")
O=$(sbatch --parsable --dependency=afterok:$G "$S/stage2_circuit_v2_official300.sbatch")
printf "data %s\ntrain_elbo_eig %s\ntrain_elbo_random %s\ntrain_exact_bayes_eig %s\ngate %s\nofficial %s\n" "$D" "$T1" "$T2" "$T3" "$G" "$O" | tee "$LOG"
