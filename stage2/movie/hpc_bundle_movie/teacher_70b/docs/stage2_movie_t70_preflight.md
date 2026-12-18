# Jobs M-T70 / M-S70 preflight (login node slogin-02, 2026-09-13T05:23:54+00:00)

Teacher `meta-llama/Llama-3.1-70B-Instruct` @ `1605565b47bb9346c5515c34102e054115b4f98b`; config `teacher_70b/configs/llama31_70b_instruct_teacher.yaml` (sha256 `d7f3decf5c7bd730…`).

| check | status | detail |
|---|---|---|
| teacher = meta-llama/Llama-3.1-70B-Instruct @ pinned revision, seed 0 | PASS | meta-llama/Llama-3.1-70B-Instruct @ 1605565b47bb9346c5515c34102e054115b4f98b |
| greedy decoding, legal-string 'choice' constraints, exact trie engine, BF16, TP=4 | PASS | {"temperature": 0.0, "question_constraint": "choice", "final_constraint": "choice", "question_max_tokens": 48, "final_max_tokens": 32} |
| protocol: deterministic user (D1), 10 questions, eps 0, splits train/val/synthetic_test, SFT from train/val only | PASS | ["train", "val", "synthetic_test"] |
| episode_bank_main present with the pinned manifest hash | PASS | {"bank": "data/movie_recommendation/episode_bank_main", "hash": "2fbd73ca081c5c61...", "splits": {"train": 3600, "val": 400, "synthetic_test": 400}} |
| prompt template hash == expected | PASS | 6a81e1a97d19e80c... |
| frozen pre-Job-D v1 hash list verifies (sha256sum -c) | PASS | 72 files OK |
| pre-Job-D readiness report: READY | PASS | docs/stage2_movie_pre_job_d_report.md |
| Bayesian reference Master Traces present for every split / teacher, paired with the bank | PASS | {"train/elbo_eig": "3600 rows, ids == bank", "train/elbo_random": "3600 rows", "train/elbo_unc": "3600 rows", "train/particle_bayes_eig": "3600 rows", "val/elbo_eig": "400 rows, ids == bank", "val/elbo_random": "400 rows", "val/elbo_unc": "400 rows", "val/particle_bayes_eig": "400 rows", "synthetic_ |
| Bayesian reference SFT (elbo_eig) present with the bank row counts | PASS | {"train": "3600 rows", "val": "400 rows"} |
| 70B checkpoint cached at the pinned revision with every safetensors shard | PASS | {"snapshot": "/path/to/home/.cache/huggingface/hub/models--meta-llama--Llama-3.1-70B-Instruct/snapshots/1605565b47bb9346c5515c34102e054115b4f98b", "shards": 30, "missing": [], "GiB": 131} |
| checkpoint has config / generation_config / tokenizer files | PASS | ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"] |
| checkpoint location (scratch purge) | PASS | /lustre/smuexa01/client/path/to/home/hf_cache/hub/models--meta-llama--Llama-3.1-70B-Instruct/snapshots/1605565b47bb9346c5515c34102e054115b4f98b -- on_scratch=False; $SCRATCH is purged after 60 days (checkpoint downloaded 2026-09-10 -> re-download needed after ~2026-11-09) |
| 70B tokenizer == 8B student tokenizer (vocab + chat template fingerprint) | PASS | {"vocab": "d88413ace7cb", "chat_template": "e10ca381b1cc", "eos": "</eot_id/>"} |
| chat template ends the generation prompt with the assistant header | PASS | '\n\nx</eot_id/></start_header_id/>assistant</end_header_id/>\n\n' |
| legal strings tokenise identically in context (25200 strings, 60 rows) | PASS | {"mismatches": 0} |
| longest legal string + stop token fits max_tokens (question / final) | PASS | {"question_tokens_max": 25, "question_max_tokens": 48, "final_tokens_max": 13, "final_max_tokens": 32} |
| worst-case final prompt + final_max_tokens <= max_model_len | PASS | {"worst_final_prompt_tokens": 3601, "worst_full_dialogue_tokens": 3615, "max_model_len": 5120} |
| worst-case full dialogue <= 4096 (student max_seq_length, D8) | PASS | {"worst_full_dialogue_tokens": 3615} |
| mtp_circuit_train python exists | PASS | /path/to/conda/envs/mtp_circuit_train/bin/python |
| vLLM + torch(cuda) importable; legal_logits_processor binds to vLLM's LogitsProcessor | PASS | torch 2.8.0+cu128 cuda 12.8 vllm 0.11.0 transformers 4.57.1 trie_binds_vllm True |
| frozen 70B SFT version 'movie_70b_teacher_sft_v1' does not exist yet (else bump the version) | PASS | data/movie_recommendation/frozen/movie_70b_teacher_sft_v1_sha256.txt |
| existing 70B parts (resume) were produced under the identical teacher condition | PASS | {"train": {"parts": 0, "complete_same_condition": 0, "merged": false}, "val": {"parts": 0, "complete_same_condition": 0, "merged": false}, "synthetic_test": {"parts": 0, "complete_same_condition": 0, "merged": false}} |
| no unfrozen 70B SFT files present (compile_70b_sft refuses to overwrite without --force) | PASS | {"train": false, "val": false} |
| T70 sbatch directives (partition=batch, gres=gpu:4, cpus-per-task=32, mem=256G, time=04:00:00, account, logs under the bundle) | PASS | {"job-name": "s2_movie_t70_teacher_data", "partition": "batch", "account": "YOUR_SLURM_ACCOUNT", "nodes": "1", "ntasks": "1", "gres": "gpu:4", "cpus-per-task": "32", "mem": "256G", "time": "04:00:00", "output": "/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_ |
| T70 symlink in ~/paper_distilliation/scripts resolves to the bundle script | PASS | /path/to/REPO_ROOT/scripts/stage2_movie_70b_teacher_data.sbatch |
| T70 sbatch --test-only accepted | PASS | sbatch: Job 523863 to start at 2026-09-13T01:54:36 using 32 processors on nodes bcm-dgxa100-0002 in partition batch |
| S70 sbatch directives (partition=batch, gres=gpu:1, time=01:00:00, account, logs under the bundle) | PASS | {"job-name": "s2_movie_s70_sft_compile", "partition": "batch", "account": "YOUR_SLURM_ACCOUNT", "nodes": "1", "ntasks": "1", "gres": "gpu:1", "cpus-per-task": "8", "mem": "64G", "time": "01:00:00", "output": "/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/logs/slurm_%x_%j. |
| S70 symlink in ~/paper_distilliation/scripts resolves to the bundle script | PASS | /path/to/REPO_ROOT/scripts/stage2_movie_70b_sft_compile.sbatch |
| S70 sbatch --test-only accepted | PASS | sbatch: Job 523864 to start at 2026-09-13T00:24:24 using 8 processors on nodes bcm-dgxa100-0002 in partition batch |
| D5 student training script + config present (used by the S70 student preflight) | PASS | {"sbatch": "scripts/stage2_movie_train_llama31_70b_instruct_llama31_8b.sbatch", "config": "training/configs/llama31_70b_instruct_llama31_8b_lora_seed0.yaml"} |
| 70B unit tests pass (rollout / SFT pipeline / legal logits processor) | PASS | 19 passed in 27.58s (31 s) |
| runtime estimate vs the 4 h T70 limit (informational; the smoke benchmark measures it) | PASS | {"episodes": 4400, "generations": 48400, "hours_no_prefix_cache_upper_bound": 10.94, "hours_with_prefix_cache": 1.7, "resumable": "yes (atomic waves; re-submit on timeout)"} |
| batch partition state (nodes by state) | PASS | 18 mix |

```text
READY FOR SBATCH
Submit: bash teacher_70b/submit_pipeline.sh          # T70 -> S70 (afterok); add --with-d5 to chain the student
Estimated T70 wall: {"episodes": 4400, "generations": 48400, "hours_no_prefix_cache_upper_bound": 10.94, "hours_with_prefix_cache": 1.7, "resumable": "yes (atomic waves; re-submit on timeout)"}
```
