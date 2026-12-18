# Stage-3 TRACK C preflight: stage3_c_circuit_official300_seed0 (circuit, c protocol)

Generated 2026-09-17T00:07:16-0500 on slogin-01 with /path/to/conda/envs/mtp_circuit_train/bin/python

| Check | Status | Detail |
|---|---|---|
| c_protocol.py copy identical to the reference | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/evaluation/c_protocol.py |
| c unit tests | PASS | 11 passed in 0.03s |
| Canonical data QC (100 % round trip) recorded | PASS | /path/to/REPO_ROOT/stage3/docs/canonical_qc.md |
| Track C prompt files equal prompts_c_manifest.json (sources unchanged, outputs unchanged) | PASS | 7 files verified |
| Evaluator imports (interactive_environment, s3_protocol, model_loader) | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/evaluation |
| Rows resolve (expected 300) | PASS | 300 rows |
| Official manifest file hash pinned | PASS | /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/data/circuit_decoding/official_test_manifest.json |
| Prompt template hash pinned (Track C circuit prompt dir under prompts_c) | PASS | /path/to/REPO_ROOT/stage3/prompts_c/circuit c6434549be182825 |
| Prompt starts with the task-agnostic wrapper and mentions no native tag | PASS |  |
| Frozen list verifies: data/circuit_decoding/frozen/circuit_pre_job_d_v1_sha256.txt | PASS | all files match |
| Conditions declared, every condition under protocol c | PASS | {'base': 'c', 's3a_c_student': 'c', 's3b_c_student': 'c', 's3c_c_student': 'c'} |
| c decoding budgets = c_protocol.BUDGETS ({'query_max_new_tokens': 256, 'final_max_new_tokens': 128}) | PASS | {'query_max_new_tokens': 256, 'final_max_new_tokens': 128} |
| One greedy decoding config (do_sample false, 1 beam, batch 1, bf16, sdpa, seed 0) | PASS |  |
| s3a_c_student: adapter present | WARN | /path/to/REPO_ROOT/stage3/outputs/train_S3A_c_movie_word_to_circuit_seed0/adapter_final (expected from the chained training job) |
| s3b_c_student: adapter present | WARN | /path/to/REPO_ROOT/stage3/outputs/train_S3B_c_movie_circuit_to_word_seed0/adapter_final (expected from the chained training job) |
| s3c_c_student: adapter present | WARN | /path/to/REPO_ROOT/stage3/outputs/train_S3C_c_circuit_word_to_movie_seed0/adapter_final (expected from the chained training job) |
| Distinct adapters per student | PASS | {} |
| Same tokenizer for every condition (base == every student's training tokenizer) | PASS | vocab d88413ace7cb; 0 training tokenizers |
| Pad token as in training | PASS | </finetune_right_pad_id/> |
| Base checkpoint available locally | PASS | /path/to/home/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 |
| Output directory unique | PASS | /path/to/REPO_ROOT/stage3/outputs/c_circuit_official300_seed0 |
| Evaluator pytest (evaluation/tests) | PASS | 32 passed in 17.48s |
| Slurm script (batch partition, account, gpu count, offline env, no sbatch inside, driver call) | PASS | /path/to/REPO_ROOT/stage3/scripts/stage3_c_circuit.sbatch (gpu:4) |
| sbatch NOT executed by this preflight | PASS | the human submits |

```text
READY FOR SBATCH (WARN: s3a_c_student: adapter present, s3b_c_student: adapter present, s3c_c_student: adapter present)
```

```text
Submit:  sbatch /path/to/REPO_ROOT/stage3/scripts/stage3_c_circuit.sbatch
```
