# Preflight: Job E4 official-300, four conditions (Base / ELBO+Random / ELBO+EIG / Exact-Bayes+EIG)

Generated 2026-09-11T13:35:48-0500 on slogin-01 with /path/to/conda/envs/mtp_circuit_train/bin/python

| Check | Status | Detail |
|---|---|---|
| Official manifest resolves to exactly 300 rows | PASS | 300 rows |
| Official manifest hash | PASS | a4852bcb6c8fc1461e86a358cea5f433d304d15a0558fd63f50ba20713f9fef8 |
| Prompt hash (same evaluation prompt for every condition) | PASS | a598c05cd22700ee34b9587cdf751a3f53993388e3001c2115772ef45bda83d7 |
| Frozen v1 hash list (manifest, prompts, parser code, 3 SFT datasets) | PASS | all 43 files match |
| Base checkpoint available | PASS | /path/to/home/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 |
| Conditions = base + ELBO+Random + ELBO+EIG + Exact-Bayes+EIG students (base first) | PASS | ['base', 'elbo_random_student', 'elbo_eig_student', 'exact_bayes_eig_student'] |
| Base has no adapter | PASS | condition 'base' -> no adapter |
| elbo_random_student: adapter present, LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/elbo_random_llama31_8b_lora_seed0/adapter_final |
| elbo_random_student: training report COMPLETE + format smoke PASS | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/elbo_random_llama31_8b_lora_seed0/training_report.md |
| elbo_random_student: trained on the frozen SFT files (train + val hash in the frozen v1 list) | PASS | train e8c816e0f79fe55d… slurm 523045 |
| elbo_random_student: identical D1 training recipe (config differs only in ['experiment_name', 'output_dir', 'teacher', 'train_file', 'val_file']) | PASS | diff keys = ['experiment_name', 'output_dir', 'teacher', 'train_file', 'val_file']; rows 3397/435 |
| elbo_random_student: adapter hash frozen (adapter_final_sha256.txt) | PASS | verified: 30ca11fec792c7ee… |
| elbo_eig_student: adapter present, LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/elbo_eig_llama31_8b_lora_seed0/adapter_final |
| elbo_eig_student: training report COMPLETE + format smoke PASS | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/elbo_eig_llama31_8b_lora_seed0/training_report.md |
| elbo_eig_student: trained on the frozen SFT files (train + val hash in the frozen v1 list) | PASS | train 80bc20c2d7088ac4… slurm 516310 |
| elbo_eig_student: identical D1 training recipe (config differs only in ['experiment_name', 'output_dir', 'teacher', 'train_file', 'val_file']) | PASS | diff keys = []; rows 3397/435 |
| elbo_eig_student: adapter hash frozen (adapter_final_sha256.txt) | PASS | verified: 1ef3b782b229b588… |
| ELBO+EIG adapter is the adapter evaluated in Slurm 516651 (same sha256) | PASS | 1ef3b782b229b588… vs previous 1ef3b782b229b588… |
| exact_bayes_eig_student: adapter present, LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/exact_bayes_eig_llama31_8b_lora_seed0/adapter_final |
| exact_bayes_eig_student: training report COMPLETE + format smoke PASS | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/exact_bayes_eig_llama31_8b_lora_seed0/training_report.md |
| exact_bayes_eig_student: trained on the frozen SFT files (train + val hash in the frozen v1 list) | PASS | train 74ad93a1db0e59f9… slurm 523046 |
| exact_bayes_eig_student: identical D1 training recipe (config differs only in ['experiment_name', 'output_dir', 'teacher', 'train_file', 'val_file']) | PASS | diff keys = ['experiment_name', 'output_dir', 'teacher', 'train_file', 'val_file']; rows 3397/435 |
| exact_bayes_eig_student: adapter hash frozen (adapter_final_sha256.txt) | PASS | verified: a6bcd75a7416e5d7… |
| Same tokenizer for every condition (base == every student's training tokenizer) | PASS | vocab d88413ace7cb template e10ca381b1cc |
| Pad token as in training | PASS | </finetune_right_pad_id/> |
| Reuse block = base + elbo_eig_student from the E70 run, cross-checked against Slurm 516651 | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/eval_official300_base_elboeig_70bdistill_seed0 |
| Reuse base: source verified (code, rows, prompt, adapter, decoding, metrics, cross-check) | PASS | 15 checks |
| Reuse elbo_eig_student: source verified (code, rows, prompt, adapter, decoding, metrics, cross-check) | PASS | 16 checks |
| One greedy decoding config for all conditions | PASS | query 32 / final 64 new tokens, bfloat16, sdpa |
| Decoding / budget / smoke / bootstrap blocks identical to the E70 config | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/evaluation/configs/official300_base_elboeig_70bdistill.yaml |
| Query budget = 18 | PASS |  |
| Invalid/repeated policy frozen (same for all conditions) | PASS |  |
| Same final scorer + exact-EIG diagnostics (single evaluator module for all conditions) | PASS | evaluation/evaluate_official_circuit.py: score_final + EIGTracker, condition-independent |
| Pytest suites (evaluation/tests + eval_4cond/tests) | PASS | 40 passed in 25.50s |
| Output directory unique | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/eval_official300_4cond_seed0 |
| Slurm script (2 x A100, smoke for all four, reuse copy + smoke-check, full runs for the two new students, compare + report + summary, no sbatch inside) | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/eval_4cond/scripts/stage2_circuit_eval_4cond_official300.sbatch |
| Estimated wall time fits the 4 h short partition (two new students in parallel, one per GPU) | PASS | ~2.3 h (300 x 25.8 s + smoke + model loads); resumable per episode on timeout |
| sbatch NOT executed by the agent | PASS | manual submission only |

```text
READY FOR MANUAL SBATCH
```

```text
Config:            /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/evaluation/configs/official300_4cond.yaml
Slurm script:      /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/eval_4cond/scripts/stage2_circuit_eval_4cond_official300.sbatch
Output directory:  /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/eval_official300_4cond_seed0
Preflight report:  /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/eval_4cond/docs/stage2_circuit_e4_preflight_report.md

Manual command:    sbatch /path/to/REPO_ROOT/scripts/stage2_circuit_eval_4cond_official300.sbatch
```
