# Job M-D preflight report — movie_llama31_70b_instruct_llama31_8b_lora_seed0

Generated: 2026-09-12T16:20:37+00:00 on slogin-02 (python /path/to/conda/envs/mtp_circuit_train/bin/python)

```text
Frozen input hashes:                                             FAIL   FileNotFoundError(2, 'No such file or directory')
Dataset paths exist:                                             FAIL   data/movie_recommendation/sft/movie_sft_70b_v1/llama31_70b_instruct/train.jsonl, data/movie_recommendation/sft/movie_sft_70b_v1/llama31_70b_instruct/val.jsonl
Config uses the configured teacher only:                         PASS   teacher=llama31_70b_instruct
inventory_rebalancing is false:                                  PASS   False
packing is false:                                                PASS   False
training seed = 0:                                               PASS   seed=0 data_seed=0
JSONL loading:                                                   FAIL   FileNotFoundError(2, 'No such file or directory')
Config differs from the ELBO+EIG anchor only in the allowed keys: PASS   diff=['experiment_name', 'frozen_manifest', 'frozen_sha256', 'output_dir', 'teacher', 'train_file', 'val_file'] allowed=['experiment_name', 'frozen_manifest', 'frozen_sha256', 'output_dir', 'teacher', 'train_file', 'val_file'] anchor=training/configs/elbo_eig_llama31_8b_lora_seed0.yaml
max_seq_length = 4096 (D8):                                      PASS   4096
Global batch = 16 dialogues/update:                              PASS   2 GPUs x 2 x 4 = 16
Recipe constants:                                                PASS   LoRA r32/a64/d0.05 on q,k,v,o,gate,up,down; 3 epochs; lr 2e-4 cosine; warmup 0.03; wd 0.01; grad-norm 1; bf16; ckpt; best by eval_loss
Model checkpoint locally accessible:                             PASS   meta-llama/Llama-3.1-8B-Instruct: 4 safetensors shards cached
Tokenizer:                                                       PASS   PreTrainedTokenizerFast, vocab 128256, pad=<|finetune_right_pad_id|> (id 128004), eos=<|eot_id|> (id 128009)
LoRA target modules validated:                                   PASS   {'q_proj': 32, 'k_proj': 32, 'v_proj': 32, 'o_proj': 32, 'gate_proj': 32, 'up_proj': 32, 'down_proj': 32} (layers=32)
Training config saved:                                           PASS   training/configs/llama31_70b_instruct_llama31_8b_lora_seed0.yaml
Slurm script saved (symlink in ~/paper_distilliation/scripts):   PASS   /path/to/REPO_ROOT/scripts/stage2_movie_train_llama31_70b_instruct_llama31_8b.sbatch -> /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/scripts/stage2_movie_train_llama31_70b_instruct_llama31_8b.sbatch
Slurm script requests 2 GPUs and the batch partition:            PASS   --gres=gpu:2, --partition=batch, torchrun --nproc_per_node=2
Slurm script trains this config:                                 PASS   llama31_70b_instruct_llama31_8b_lora_seed0.yaml
Slurm script has no official evaluation:                         PASS   no official-test references
Output directory is unique (no completed run):                   PASS   /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/llama31_70b_instruct_llama31_8b_lora_seed0
Training packages import:                                        PASS   torch 2.8.0+cu128 (cuda 12.8), transformers 4.57.1, peft 0.17.1, accelerate 1.10.1
```

## Decoded supervised spans (first examples)


Prompt template sha256: ``

**NOT READY**
