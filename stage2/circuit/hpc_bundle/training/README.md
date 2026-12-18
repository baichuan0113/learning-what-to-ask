# Stage 2 Circuit Decoding — student training (Job D)

LoRA SFT of a student LLM on a frozen `circuit_sft_v1` teacher dataset.  Job D1 = ELBO+EIG student.

```text
training/
├── configs/elbo_eig_llama31_8b_lora_seed0.yaml   frozen Job-D1 configuration (change only experiment_name/teacher/train_file/val_file for other teachers)
├── assistant_masking.py    deterministic per-message assistant-only labels (content + <|eot_id|>), exactness asserted
├── dataset.py              JSONL loading, tokenization (tqdm), length stats, padding collator; no packing/truncation
├── train_sft.py            entry point (torchrun DDP); frozen-hash + safeguard checks, LoRA, HF Trainer, saves adapter/metrics
├── post_train_checks.py    reload base+adapter, forward pass, format-generation smoke test on synthetic val (no official rows)
├── write_training_report.py  <output_dir>/training_report.md
├── validate_training_setup.py  preflight (CPU); writes elbo_eig_job_d1_preflight_report.md, exit 0 iff READY
├── merge_adapter.py        optional, not run automatically
└── environment.txt         pinned packages of the GPU env /path/to/conda/envs/mtp_circuit_train
```

Run (human submits): `sbatch /path/to/REPO_ROOT/scripts/stage2_circuit_train_elbo_eig_llama31_8b.sbatch`

Manual launch on an allocated 2-GPU node:
```bash
torchrun --standalone --nproc_per_node=2 training/train_sft.py --config training/configs/elbo_eig_llama31_8b_lora_seed0.yaml
```

Outputs: `outputs/stage2_circuit/<experiment_name>/{config.yaml, environment.txt, frozen_input_hashes.json,
checkpoints/, adapter_final/, tokenizer/, logs/, metrics.json, smoke_test.json, training_report.md}`.
A completed run directory is never overwritten (exit 4).  Tests: `tests/test_job_d1_training_setup.py`.
