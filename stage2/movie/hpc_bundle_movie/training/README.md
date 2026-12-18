# Stage 2 Movie Recommendation — student training (Job M-D)

LoRA SFT of a student LLM on a frozen `movie_sft_v1` teacher dataset (plan section 17).  Recipe = circuit Job D1
(`stage2/circuit/hpc_bundle/training/`, ported file by file; provenance + sha256 in `circuit_reuse_manifest.json`).
The ONLY recipe change is `max_seq_length: 4096` (D8; dialogues are ~3.3–3.5 k Llama-3.1 tokens, 0 truncation asserted).

```text
training/
├── configs/elbo_eig_llama31_8b_lora_seed0.yaml   frozen M-D1 anchor; the other four differ ONLY in experiment_name / teacher /
│           elbo_random_…, elbo_unc_…, particle_bayes_eig_…   train_file / val_file / output_dir
│           llama31_70b_instruct_llama31_8b_lora_seed0.yaml   (+ frozen_manifest / frozen_sha256: the circuit S70 rule)
├── assistant_masking.py    deterministic per-message assistant-only labels (content + <|eot_id|>), exactness asserted
├── dataset.py              JSONL loading (movie_sft_v1, 24 messages), tokenization, length stats, padding collator; no packing/truncation
├── train_sft.py            entry point (torchrun DDP); frozen-hash + safeguard checks, LoRA, HF Trainer, saves adapter/metrics
├── post_train_checks.py    reload base+adapter, forward loss on 8 val rows, format smoke on 8 val prefixes (Q1 / Q6 / recommendation)
├── write_training_report.py  <output_dir>/training_report.md
├── validate_training_setup.py  preflight (CPU); writes training/<teacher>_preflight_report.md, exit 0 iff READY FOR SBATCH
├── tests/                  CPU tests (temporary fixtures; no frozen data needed)
├── circuit_reuse_manifest.json  source path + sha256 of every circuit file this directory was ported from
└── environment.txt         pinned packages of the GPU env /path/to/conda/envs/mtp_circuit_train (copied from circuit)
```

## Recipe (frozen; identical for the five students)

`meta-llama/Llama-3.1-8B-Instruct` (local files only), LoRA r 32 / alpha 64 / dropout 0.05 on q,k,v,o,gate,up,down; assistant-only
loss (content + `<|eot_id|>`), pad `<|finetune_right_pad_id|>`; 3 epochs, lr 2e-4 cosine, warm-up 0.03, weight decay 0.01, global
batch 16 (2 GPUs x per-device 2 x grad-accum 4), max-grad-norm 1.0, bf16, gradient checkpointing, seed 0, eval every epoch on the
synthetic val split, best checkpoint by eval loss, `max_seq_length 4096`, 4 dataloader workers.

**OOM fallback (plan section 17)**: if a 4096-token batch of 2 does not fit, set `per_device_train_batch_size: 1` and
`gradient_accumulation_steps: 8` (same global batch 16) — in ALL five configs, including the anchor, BEFORE the first student is
trained, so the config-diff rule stays exact (the preflight checks global batch = 16, not the factorisation).  Circuit D1 peaked at
19.8 GiB at 949 tokens (sdpa); the 4096-token extrapolation is ~35–40 GiB per GPU, so the default should fit an 80 GB A100.

## Run

Preflight (login node, CPU, seconds once the frozen data exist):
```bash
cd /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie
MTP_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /path/to/conda/envs/mtp_circuit_train/bin/python \
    training/validate_training_setup.py --config training/configs/elbo_eig_llama31_8b_lora_seed0.yaml
# -> training/elbo_eig_preflight_report.md ending with READY FOR SBATCH / NOT READY
```
Submit (after READY): `sbatch /path/to/REPO_ROOT/scripts/stage2_movie_train_<teacher>_llama31_8b.sbatch`
(symlinks to `hpc_bundle_movie/scripts/`; batch partition, 2 x A100, 16 CPUs, 128 GB, 8 h; the script re-runs the preflight, then
`torchrun --standalone --nproc_per_node=2 training/train_sft.py --config …`, then `post_train_checks.py`, `write_training_report.py`
and `adapter_final_sha256.txt`).  Order: ELBO+EIG first (the anchor), then the other four; the 70B student needs Job M-S70's frozen
`movie_70b_teacher_sft_v1` files.

Outputs: `outputs/stage2_movie/<experiment_name>/{config.yaml, environment.txt, frozen_input_hashes.json, checkpoints/, adapter_final/,
adapter_final_sha256.txt, tokenizer/, logs/, metrics.json, smoke_test.json, training_report.md}`.  A completed run directory is never
overwritten (exit 4).  A student whose format smoke is not 8/8/8 is reported, not evaluated (plan section 22).

Tests (login node, CPU):
```bash
/path/to/conda/envs/mtp_circuit_train/bin/python -m pytest training/tests -q -p no:cacheprovider
```
