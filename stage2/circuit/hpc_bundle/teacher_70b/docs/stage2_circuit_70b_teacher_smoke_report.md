# 70B teacher smoke benchmark — meta-llama/Llama-3.1-70B-Instruct

Generated 2026-09-11T03:24:49+00:00; Slurm job 519559; status **PASS**.

```text
backend         = {"backend": "vllm", "vllm_version": "0.11.0", "model": "meta-llama/Llama-3.1-70B-Instruct", "revision": "1605565b47bb9346c5515c34102e054115b4f98b", "dtype": "torch.bfloat16", "tensor_parallel_size": 4, "max_model_len": 2048, "max_num_seqs": 256, "gpu_memory_utilization": 0.9, "enable_prefix_caching": true, "enforce_eager": false, "constraint_engine": "trie_logits_processor", "structured_outputs_backend": null, "stop_token_ids": [128001, 128008, 128009], "load_seconds": 217.14960026741028}
GPUs            = ['NVIDIA A100-SXM4-80GB', 'NVIDIA A100-SXM4-80GB', 'NVIDIA A100-SXM4-80GB', 'NVIDIA A100-SXM4-80GB']
model load      = 217 s
smoke episodes  = 24 train rows (all inventories), full rollout = 3832 episodes
```

| wave size | wall s | ep/h | s/ep | gen tok/s | proc tok/s | turn ms/ep | est. full h | GPU mem MiB | invalid | repeat | final ok | Success@18 | EIG regret |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 8 | 27 | 3210 | 1.1 | 222 | 9907 | 57 | 1.19 | [76577, 76577, 76577, 76577] | 0.000 | 0.000 | 1.000 | 0.000 | 0.323 |
| 24 | 11 | 7885 | 0.5 | 546 | 24334 | 24 | 0.49 | [76577, 76577, 76577, 76577] | 0.000 | 0.000 | 1.000 | 0.000 | 0.326 |

```text
model_loaded                        = True
invalid_rate_ok                     = True
repeat_rate_ok                      = True
final_parse_ok                      = True
eighteen_turns                      = True
environment_answers_match_theta     = True
batch invariance (wave [8, 24]) = 20/24 identical trajectories
recommended wave size               = 24
```

Per-episode turn latency is the batched turn wall time divided by the number of active episodes (amortised).
Structured decoding: query turns are constrained to the remaining legal query strings, the final turn to `<guess>` + 24 bits; invalid/repeat/final-parse rates are therefore expected to be exactly 0 / 0 / 1.
