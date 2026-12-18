# 70B teacher smoke run — meta-llama/Llama-3.1-70B-Instruct (Movie Recommendation)

Generated 2026-09-13T05:39:01+00:00; Slurm job 523865; status **PASS**.

```text
backend         = {"backend": "vllm", "vllm_version": "0.11.0", "model": "meta-llama/Llama-3.1-70B-Instruct", "revision": "1605565b47bb9346c5515c34102e054115b4f98b", "dtype": "torch.bfloat16", "tensor_parallel_size": 4, "max_model_len": 5120, "max_num_seqs": 128, "gpu_memory_utilization": 0.9, "enable_prefix_caching": true, "enforce_eager": false, "constraint_engine": "trie_logits_processor", "stop_token_ids": [128001, 128008, 128009], "load_seconds": 137.5843005180359}
GPUs            = ['NVIDIA A100-SXM4-80GB', 'NVIDIA A100-SXM4-80GB', 'NVIDIA A100-SXM4-80GB', 'NVIDIA A100-SXM4-80GB']
model load      = 138 s
smoke episodes  = 20 (episode_bank_debug: {'train': 10, 'val': 5, 'synthetic_test': 5}), wave size 20, 50 s, 14794 tok/s processed
full rollout    = 4400 episodes (['train', 'val', 'synthetic_test'])
```

| split | N | invalid | repeat | in legal set | final ok | Success@10 | norm rank | norm regret | ref-EIG optimal | ref-EIG regret | p_best@10 | prompt tok/turn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 10 | 0.000 | 0.000 | 1.000 | 1.000 | 0.100 | 0.210 | 0.334 | 0.000 | 0.261 | 0.309 | 3341 |
| val | 5 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.446 | 0.450 | 0.000 | 0.264 | 0.156 | 3326 |
| synthetic_test | 5 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.251 | 0.320 | 0.020 | 0.218 | 0.321 | 3332 |

Smoke QC: **PASS** (23 checks, 0 failed; Bayesian reference pairing skipped on the debug bank)

## Throughput benchmark (192 main-train rows)

| wave size | wall s | ep/h | s/ep | proc tok/s | gen tok/s | turn s (batched) | est. full h | GPU mem MiB | invalid | Success@10 |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 96 | 71 | 9691 | 0.4 | 100014 | 599 | 3.1 | 0.45 | [76443, 76443, 76443, 76443] | 0.000 | 0.057 |
| 192 | 68 | 10222 | 0.4 | 105497 | 631 | 6.0 | 0.43 | [76443, 76443, 76443, 76443] | 0.000 | 0.062 |

Batch invariance (wave [96, 192]): 136/192 identical trajectories.

```text
model_loaded                    = True
qc_pass                         = True
invalid_rate_ok                 = True
repeat_rate_ok                  = True
final_parse_ok                  = True
ten_turns                       = True
all_outputs_in_legal_set        = True
recommended wave size           = 192
```

Legal-string decoding: question turns are constrained to the not-yet-asked ordered pairs as full sentences, the final turn to the 40 `<recommend>TITLE</recommend>` strings (exact token-trie mask); invalid / repeat / final-parse rates are therefore expected to be exactly 0 / 0 / 1.  Post-hoc particle-EIG diagnostics never influence generation.
