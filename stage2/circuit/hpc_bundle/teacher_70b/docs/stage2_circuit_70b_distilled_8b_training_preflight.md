# Job D1 preflight report — circuit_llama31_70b_instruct_teacher_llama31_8b_lora_seed0

Generated: 2026-09-11T03:41:06+00:00 on bcm-dgxa100-0005 (python /path/to/conda/envs/mtp_circuit_train/bin/python)

```text
Frozen input hashes:                             PASS   38 files verified
Dataset paths exist:                             PASS   data/circuit_decoding/sft/circuit_sft_70b_v1/llama31_70b_instruct/train.jsonl, data/circuit_decoding/sft/circuit_sft_70b_v1/llama31_70b_instruct/val.jsonl
Config uses the configured teacher only:         PASS   teacher=llama31_70b_instruct
inventory_rebalancing is false:                  PASS   False
packing is false:                                PASS   False
training seed = 0:                               PASS   seed=0 data_seed=0
Train rows:                                      PASS   3397 (expected 3397)
Val rows:                                        PASS   435 (expected 435)
Model checkpoint locally accessible:             PASS   meta-llama/Llama-3.1-8B-Instruct: 4 safetensors shards cached
Tokenizer:                                       PASS   PreTrainedTokenizerFast, vocab 128256, pad=<|finetune_right_pad_id|> (id 128004), eos=<|eot_id|> (id 128009)
Sequence-length scan:                            PASS   train min/mean/p50/p90/p95/p99/max = 949/949.0/949/949/949/949/949; val max = 949
Chosen max_seq_length:                           PASS   2048
Examples truncated:                              PASS   0
Assistant-only masking:                          PASS   any_supervised=True, supervised_spans_equal_assistant_messages=True, no_system_tokens_supervised=True, no_user_tokens_supervised=True, assistant_query_content_supervised=True, assistant_final_guess_supervised=True, no_environment_answer_supervised=True, no_user_message_text_supervised=True, header_not_supervised=True
LoRA target modules validated:                   PASS   {'q_proj': 32, 'k_proj': 32, 'v_proj': 32, 'o_proj': 32, 'gate_proj': 32, 'up_proj': 32, 'down_proj': 32} (layers=32)
Training config saved:                           PASS   /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/training/configs/llama3_70b_teacher_to_llama31_8b_seed0.yaml
Slurm script saved:                              PASS   /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/teacher_70b/scripts/stage2_circuit_train_70b_distilled_8b.sbatch
Slurm script requests 2 GPUs:                    PASS   --gres=gpu:2
Slurm script has no official evaluation:         PASS   no official-test references
Output directory is unique (no completed run):   PASS   /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/llama31_70b_instruct_teacher_llama31_8b_lora_seed0
Training packages import:                        PASS   torch 2.8.0+cu128 (cuda 12.8), transformers 4.57.1, peft 0.17.1, accelerate 1.10.1

Mean sequence length:      949.0
P99 sequence length:       949
Max sequence length:       949
Chosen max_seq_length:     2048
Supervised train tokens:   845,853 (249/dialogue)
```

## Decoded supervised spans (first examples)

- `circuit_syn_03000001` (949 tokens, 249 supervised): `<query>A(0,0,0)</query><|eot_id|>` | `<query>A(1,1,1)</query><|eot_id|>` | `<query>B(0,0,0)</query><|eot_id|>` … `<guess>011110110110100011101100</guess><|eot_id|>`
- `circuit_syn_03000002` (949 tokens, 249 supervised): `<query>A(0,0,0)</query><|eot_id|>` | `<query>A(1,1,1)</query><|eot_id|>` | `<query>B(0,0,0)</query><|eot_id|>` … `<guess>011110110111101100000000</guess><|eot_id|>`
- `circuit_syn_03000004` (949 tokens, 249 supervised): `<query>A(0,0,0)</query><|eot_id|>` | `<query>A(1,1,1)</query><|eot_id|>` | `<query>B(0,0,0)</query><|eot_id|>` … `<guess>010111010111110111111111</guess><|eot_id|>`

Prompt template sha256: `a598c05cd22700ee34b9587cdf751a3f53993388e3001c2115772ef45bda83d7`

**READY FOR MANUAL SBATCH**
