# Job D1 preflight report — circuit_exact_bayes_eig_v2_llama31_8b_lora_seed0

Generated: 2026-09-19T17:06:06+00:00 on bcm-dgxa100-0002 (python /path/to/conda/envs/mtp_circuit_train/bin/python)

```text
Frozen input hashes:                             PASS   27 files verified
Dataset paths exist:                             PASS   data/circuit_decoding/sft/circuit_sft_v2/exact_bayes_eig/train.jsonl, data/circuit_decoding/sft/circuit_sft_v2/exact_bayes_eig/val.jsonl
Config uses the configured teacher only:         PASS   teacher=exact_bayes_eig
inventory_rebalancing is false:                  PASS   False
packing is false:                                PASS   False
training seed = 0:                               PASS   seed=0 data_seed=0
Train rows:                                      PASS   3397 (expected 3397)
Val rows:                                        PASS   435 (expected 435)
Model checkpoint locally accessible:             PASS   meta-llama/Llama-3.1-8B-Instruct: 4 safetensors shards cached
Tokenizer:                                       PASS   PreTrainedTokenizerFast, vocab 128256, pad=<|finetune_right_pad_id|> (id 128004), eos=<|eot_id|> (id 128009)
Sequence-length scan:                            PASS   train min/mean/p50/p90/p95/p99/max = 3516/3516.0/3516/3516/3516/3516/3516; val max = 3516
Chosen max_seq_length:                           PASS   4096
Examples truncated:                              PASS   0
Assistant-only masking:                          PASS   any_supervised=True, supervised_spans_equal_assistant_messages=True, no_system_tokens_supervised=True, no_user_tokens_supervised=True, assistant_query_content_supervised=True, assistant_final_guess_supervised=True, no_environment_answer_supervised=True, no_user_message_text_supervised=True, header_not_supervised=True
LoRA target modules validated:                   PASS   {'q_proj': 32, 'k_proj': 32, 'v_proj': 32, 'o_proj': 32, 'gate_proj': 32, 'up_proj': 32, 'down_proj': 32} (layers=32)
Training config saved:                           PASS   training/configs/exact_bayes_eig_v2_llama31_8b_lora_seed0.yaml
Slurm script saved:                              PASS   /path/to/REPO_ROOT/stage2/circuit/scripts/stage2_circuit_v2_train_exact_bayes_eig.sbatch
Slurm script requests 2 GPUs:                    PASS   --gres=gpu:2
Slurm script has no official evaluation:         PASS   no official-test references
Output directory is unique (no completed run):   PASS   /path/to/REPO_ROOT/stage2/circuit/hpc_bundle/outputs/stage2_circuit/exact_bayes_eig_v2_llama31_8b_lora_seed0
Training packages import:                        PASS   torch 2.8.0+cu128 (cuda 12.8), transformers 4.57.1, peft 0.17.1, accelerate 1.10.1

Mean sequence length:      3516.0
P99 sequence length:       3516
Max sequence length:       3516
Chosen max_seq_length:     4096
Supervised train tokens:   8,849,185 (2605/dialogue)
```

## Decoded supervised spans (first examples)

- `circuit_syn_03000001` (3516 tokens, 2605 supervised): `<belief>0.00, 0.20, 0.20, 0.80, 0.20, 0.80, 0.80, 1.00, 0.00, 0.20, 0.20, 0.80, 0.20, 0.80, 0.80, 1.00, 0.00, 0.20, 0.20, 0.80, 0.20, 0.80, 0.80, 1.00</belief>
<query>C(0,0,1)</query><|eot_id|>` | `<belief>0.00, 0.21, 0.21, 0.82, 0.21, 0.82, 0.82, 1.00, 0.00, 0.21, 0.21, 0.82, 0.21, 0.82, 0.82, 1.00, 0.00, 0.00, 0.19, 0.75, 0.19, 0.75, 0.75, 1.00</belief>
<query>C(1,0,1)</query><|eot_id|>` | `<belief>0.00, 0.18, 0.18, 0.82, 0.18, 0.82, 0.82, 1.00, 0.00, 0.18, 0.18, 0.82, 0.18, 0.82, 0.82, 1.00, 0.00, 0.00, 0.25, 0.75, 0.25, 1.00, 0.75, 1.00</belief>
<query>C(0,1,0)</query><|eot_id|>` … `<belief>0.00, 0.00, 1.00, 1.00, 0.00, 1.00, 1.00, 1.00, 0.00, 0.00, 0.00, 1.00, 0.00, 0.00, 1.00, 1.00, 0.00, 0.00, 1.00, 1.00, 0.00, 1.00, 1.00, 1.00</belief>
<guess>001101110001001100110111</guess><|eot_id|>`
- `circuit_syn_03000002` (3516 tokens, 2605 supervised): `<belief>0.00, 0.20, 0.20, 0.80, 0.20, 0.80, 0.80, 1.00, 0.00, 0.20, 0.20, 0.80, 0.20, 0.80, 0.80, 1.00, 0.00, 0.20, 0.20, 0.80, 0.20, 0.80, 0.80, 1.00</belief>
<query>C(0,0,1)</query><|eot_id|>` | `<belief>0.00, 0.21, 0.21, 0.82, 0.21, 0.82, 0.82, 1.00, 0.00, 0.21, 0.21, 0.82, 0.21, 0.82, 0.82, 1.00, 0.00, 0.00, 0.19, 0.75, 0.19, 0.75, 0.75, 1.00</belief>
<query>C(1,0,1)</query><|eot_id|>` | `<belief>0.00, 0.28, 0.28, 0.84, 0.28, 0.84, 0.84, 1.00, 0.00, 0.28, 0.28, 0.84, 0.28, 0.84, 0.84, 1.00, 0.00, 0.00, 0.00, 0.76, 0.00, 0.00, 0.76, 1.00</belief>
<query>A(0,0,1)</query><|eot_id|>` … `<belief>0.00, 0.00, 1.00, 1.00, 0.00, 1.00, 1.00, 1.00, 0.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 1.00</belief>
<guess>001101110111111100000001</guess><|eot_id|>`
- `circuit_syn_03000004` (3516 tokens, 2605 supervised): `<belief>0.00, 0.20, 0.20, 0.80, 0.20, 0.80, 0.80, 1.00, 0.00, 0.20, 0.20, 0.80, 0.20, 0.80, 0.80, 1.00, 0.00, 0.20, 0.20, 0.80, 0.20, 0.80, 0.80, 1.00</belief>
<query>C(1,0,1)</query><|eot_id|>` | `<belief>0.00, 0.18, 0.18, 0.79, 0.18, 0.79, 0.79, 1.00, 0.00, 0.18, 0.18, 0.79, 0.18, 0.79, 0.79, 1.00, 0.00, 0.25, 0.25, 0.81, 0.25, 1.00, 0.81, 1.00</belief>
<query>C(0,0,1)</query><|eot_id|>` | `<belief>0.00, 0.18, 0.18, 0.82, 0.18, 0.82, 0.82, 1.00, 0.00, 0.18, 0.18, 0.82, 0.18, 0.82, 0.82, 1.00, 0.00, 0.00, 0.25, 0.75, 0.25, 1.00, 0.75, 1.00</belief>
<query>C(0,1,1)</query><|eot_id|>` … `<belief>0.00, 0.00, 0.00, 1.00, 0.00, 1.00, 0.00, 1.00, 0.00, 0.00, 0.00, 1.00, 1.00, 1.00, 1.00, 1.00, 0.00, 0.00, 1.00, 1.00, 0.00, 1.00, 1.00, 1.00</belief>
<guess>000101010001111100110111</guess><|eot_id|>`

Prompt template sha256: `3da7451fe392af044c529b8d911aef5cb4063969a1acfcb1b6f6fd09b2eed84f`

**READY FOR MANUAL SBATCH**
