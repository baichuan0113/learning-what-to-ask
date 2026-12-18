# Job M-D preflight report — movie_llama31_70b_instruct_llama31_8b_lora_seed0

Generated: 2026-09-13T06:24:52+00:00 on bcm-dgxa100-0018 (python /path/to/conda/envs/mtp_circuit_train/bin/python)

```text
Frozen input hashes:                                             PASS   45 files verified
Frozen list covers train/val files:                              PASS   train.jsonl, val.jsonl listed
Dataset paths exist:                                             PASS   data/movie_recommendation/sft/movie_sft_70b_v1/llama31_70b_instruct/train.jsonl, data/movie_recommendation/sft/movie_sft_70b_v1/llama31_70b_instruct/val.jsonl
Config uses the configured teacher only:                         PASS   teacher=llama31_70b_instruct
inventory_rebalancing is false:                                  PASS   False
packing is false:                                                PASS   False
training seed = 0:                                               PASS   seed=0 data_seed=0
Train rows:                                                      PASS   3600 (expected 3600)
Val rows:                                                        PASS   400 (expected 400)
Rows are teacher/split-consistent:                               PASS   24 messages per dialogue
Prompt template hash consistent:                                 PASS   rows=['6a81e1a97d19e80c...'] frozen=6a81e1a97d19e80c... live prompts/=6a81e1a97d19e80c...
Config differs from the ELBO+EIG anchor only in the allowed keys: PASS   diff=['experiment_name', 'frozen_manifest', 'frozen_sha256', 'output_dir', 'teacher', 'train_file', 'val_file'] allowed=['experiment_name', 'frozen_manifest', 'frozen_sha256', 'output_dir', 'teacher', 'train_file', 'val_file'] anchor=training/configs/elbo_eig_llama31_8b_lora_seed0.yaml
max_seq_length = 4096 (D8):                                      PASS   4096
Global batch = 16 dialogues/update:                              PASS   2 GPUs x 2 x 4 = 16
Recipe constants:                                                PASS   LoRA r32/a64/d0.05 on q,k,v,o,gate,up,down; 3 epochs; lr 2e-4 cosine; warmup 0.03; wd 0.01; grad-norm 1; bf16; ckpt; best by eval_loss
Model checkpoint locally accessible:                             PASS   meta-llama/Llama-3.1-8B-Instruct: 4 safetensors shards cached
Tokenizer:                                                       PASS   PreTrainedTokenizerFast, vocab 128256, pad=<|finetune_right_pad_id|> (id 128004), eos=<|eot_id|> (id 128009)
Sequence-length scan:                                            PASS   train min/mean/p50/p90/p95/p99/max = 3524/3570.5/3570/3591/3596/3604/3613; val max = 3614
Chosen max_seq_length:                                           PASS   4096
Examples truncated:                                              PASS   0 of 4000 over 4096
Assistant-only masking:                                          PASS   any_supervised=True, supervised_spans_equal_assistant_messages=True, no_system_tokens_supervised=True, no_user_tokens_supervised=True, assistant_question_content_supervised=True, assistant_final_recommendation_supervised=True, no_environment_answer_supervised=True, no_user_message_text_supervised=True, header_not_supervised=True
LoRA target modules validated:                                   PASS   {'q_proj': 32, 'k_proj': 32, 'v_proj': 32, 'o_proj': 32, 'gate_proj': 32, 'up_proj': 32, 'down_proj': 32} (layers=32)
Training config saved:                                           PASS   /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/training/configs/llama31_70b_instruct_llama31_8b_lora_seed0.yaml
Slurm script saved (symlink in ~/paper_distilliation/scripts):   PASS   /path/to/REPO_ROOT/scripts/stage2_movie_train_llama31_70b_instruct_llama31_8b.sbatch -> /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/scripts/stage2_movie_train_llama31_70b_instruct_llama31_8b.sbatch
Slurm script requests 2 GPUs and the batch partition:            PASS   --gres=gpu:2, --partition=batch, torchrun --nproc_per_node=2
Slurm script trains this config:                                 PASS   llama31_70b_instruct_llama31_8b_lora_seed0.yaml
Slurm script has no official evaluation:                         PASS   no official-test references
Output directory is unique (no completed run):                   PASS   /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/llama31_70b_instruct_llama31_8b_lora_seed0
Training packages import:                                        PASS   torch 2.8.0+cu128 (cuda 12.8), transformers 4.57.1, peft 0.17.1, accelerate 1.10.1

Mean sequence length:      3570.5
P99 sequence length:       3604
Max sequence length:       3614
Chosen max_seq_length:     4096
Supervised train tokens:   810,973 (225/dialogue)
```

## Decoded supervised spans (first examples)

- `main_s0000_u00` (3550 tokens, 213 supervised): `<question>Would you prefer watching The Hidden Reckoning over The Hidden Voyage?</question><|eot_id|>` | `<question>Would you prefer watching The Copper Symphony over The Clockwork Covenant?</question><|eot_id|>` | `<question>Would you prefer watching The Marble Oracle over The Obsidian Kingdom?</question><|eot_id|>` … `<recommend>Shadows of the Sapphire Road</recommend><|eot_id|>`
- `main_s0000_u01` (3544 tokens, 207 supervised): `<question>Would you prefer watching The Hidden Reckoning over The Hidden Voyage?</question><|eot_id|>` | `<question>Would you prefer watching The Copper Symphony over The Clockwork Covenant?</question><|eot_id|>` | `<question>Would you prefer watching The Marble Oracle over The Obsidian Kingdom?</question><|eot_id|>` … `<recommend>Shadows of the Sapphire Road</recommend><|eot_id|>`
- `main_s0000_u02` (3550 tokens, 213 supervised): `<question>Would you prefer watching The Hidden Reckoning over The Hidden Voyage?</question><|eot_id|>` | `<question>Would you prefer watching The Copper Symphony over The Clockwork Covenant?</question><|eot_id|>` | `<question>Would you prefer watching The Marble Oracle over The Obsidian Kingdom?</question><|eot_id|>` … `<recommend>Shadows of the Sapphire Road</recommend><|eot_id|>`

Prompt template sha256: `6a81e1a97d19e80c1c1db0b4f9027388ce75047e5905345d82fe9e858fefff68`

**READY FOR SBATCH**
