# Preflight: official-300 Base vs ELBO+EIG student

Generated 2026-09-08T15:02:54-0500 on slogin-02 with /path/to/conda/envs/mtp_circuit_train/bin/python

| Check | Status | Detail |
|---|---|---|
| Official rows = 300 | PASS | 300 rows, all theta* in H_valid |
| Official manifest hash | PASS | a4852bcb6c8fc1461e86a358cea5f433d304d15a0558fd63f50ba20713f9fef8 |
| Prompt hash | PASS | a598c05cd22700ee34b9587cdf751a3f53993388e3001c2115772ef45bda83d7 |
| Frozen v1 hash list (manifest, prompts, parser code) | PASS | all files match |
| Base checkpoint available | PASS | /path/to/home/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 |
| Student adapter available | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/elbo_eig_llama31_8b_lora_seed0/adapter_final |
| Training report complete + format smoke PASS | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/elbo_eig_llama31_8b_lora_seed0/training_report.md |
| Same tokenizer (base == training tokenizer vocab + chat template) | PASS | vocab d88413ace7cb template e10ca381b1cc pad=</finetune_right_pad_id/> eos=</eot_id/> |
| Pad token as in training | PASS | </finetune_right_pad_id/> |
| Same decoding config (one greedy config for both conditions) | PASS | query 32 / final 64 new tokens, bfloat16, sdpa |
| Query budget = 18 | PASS | 18 queries + 1 final guess |
| Invalid policy frozen | PASS | consume turn, 'Invalid query.', no bit, no repair, no retry |
| Repeated-query policy frozen | PASS | consume turn, same bit as before |
| Exact-EIG diagnostics tests | PASS | 32 passed in 19.67s |
| Static / preflight pytest suite | PASS | 32 passed in 19.67s |
| Output directory unique | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/eval_official300_base_vs_elbo_eig_seed0 |
| Slurm script created (2 x A100, both conditions, smoke first, no sbatch inside) | PASS | /path/to/REPO_ROOT/scripts/stage2_circuit_eval_base_vs_elbo_eig_official300.sbatch |
| sbatch NOT executed by the agent | PASS | manual submission only |

```text
READY FOR MANUAL SBATCH
```

```text
Config:            /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/evaluation/configs/official300_base_vs_elbo_eig.yaml
Slurm script:      /path/to/REPO_ROOT/scripts/stage2_circuit_eval_base_vs_elbo_eig_official300.sbatch
Output directory:  /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/eval_official300_base_vs_elbo_eig_seed0
Preflight report:  /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/evaluation/official300_base_vs_elbo_eig_preflight_report.md

Manual command:    sbatch /path/to/REPO_ROOT/scripts/stage2_circuit_eval_base_vs_elbo_eig_official300.sbatch
```
