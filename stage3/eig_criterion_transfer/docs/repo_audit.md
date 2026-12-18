# Stage 3b repository audit (plan phase 0)

Written 2026-09-17 before any Stage 3b code. All paths under `/path/to/REPO_ROOT/`.

| Need | Frozen function / file | Notes |
|---|---|---|
| Circuit legal actions | 24 (circuit, input) actions `circuit_hypotheses.N_ACTIONS`; unqueried = `EIGTracker.unqueried` | action id = 8·circuit + (4x0 + 2x1 + x2); `sft_format.action_to_query_text` / `parse_query` |
| Circuit exact EIG | `stage2/circuit/hpc_bundle/evaluation/exact_eig_diagnostics.EIGTracker` on `circuit_validation.ExactBayes(pred)`: `.observe(a, y)`, `.bayes.eig_bits(actions)` (bits), `TIE_TOL = 1e-9` | `pred = circuit_hypotheses.build_hypothesis_space((AND, OR, NOT))[1]` (K × 24 uint8) |
| Circuit official rows | `evaluation/interactive_environment.load_official_episodes(manifest)` -> `theta_star` (24 bits), inventory | manifest `data/circuit_decoding/official_test_manifest.json` (sha256 a4852bcb…) |
| Word legal guesses | unguessed words of the 40-word vocabulary | frozen policy: repeated legal guesses allowed but wasted; Stage 3b excludes guessed words |
| Word exact EIG | `stage1_word_guess.eig.eig_exact(q, feedback_matrix(vocab), actions)` (nats), q uniform over the consistent set (`evaluation/official/interactive_environment.consistent_indices` rule) | `stage1_word_guess.feedback.wordle_feedback / encode / feedback_matrix`, ALL_GREEN_CODE = 242 |
| Word official rows | `evaluation/official/interactive_environment.load_official_episodes(manifest)` -> vocab, secret | manifest `data/word_guess/official_test_manifest.json` (sha256 cbbabd2e…) |
| Movie legal pairs | `movie_task.ALL_PAIRS` (190 unordered seen pairs), minus asked (unordered, as the frozen environment) | payload `sft_format.question_text(A, B)`; `pair_index(i, j)` |
| Movie reference EIG | `particle_eig_diagnostics.ReferencePosterior(seen, unseen, 200000, seed 0, tau 0.1)`: `.update(i, j, answer)`, `.eig_all_pairs()` (nats, BALD), `TIE_TOL = 1e-6` | identical to the frozen v2 evaluator diagnostics |
| Movie official rows | `evaluation/official_v2/interactive_environment.load_official_episodes(manifest)` -> `public`, `u_seen`; deterministic user `movie_task.answer_for_pair(u_i, u_j, 0.0)` | manifest sha256 41c5a817… |
| Source dialogues | Stage-3 frozen subsets `stage3/data/subsets/<task>_1800_seed0.jsonl` (manifests `stage3/data/manifests/`), val = the frozen Stage-2 val files (435 / 400 / 400) | movie public tables from `episode_bank_main/{train,val}.jsonl` by `episode_id` (`master_trace_schema.load_raw_bank_split`) |
| Task statements | the frozen instruction files' text before `Rules:` (circuit, movie) / before the format lines (word) + the per-episode public configuration (`config_message`) | rendered inside the task-agnostic ranking prompt |
| Base model / tokenizer | `meta-llama/Llama-3.1-8B-Instruct`, HF snapshot 0e9e39f2…, `<|finetune_right_pad_id|>` pad | letters A-H after the chat template's assistant header are single tokens 32-39 (checked) |
| Stage-2 LoRA recipe | `stage3/training/configs/*.yaml` (r 32 / α 64 / 0.05, 7 projections, 3 epochs, lr 2e-4 cosine, warmup 0.03, AdamW fused wd 0.01, bf16, seed 0) | reused; max_seq_length from the token-length preflight |
| Track C students (amendment 1) | `stage3/outputs/train_S3{A,B,C}_c_*_seed0/adapter_final` | zero-training conditions on the ranking banks |
| Stage-2 in-domain students (amendment 1) | circuit `elbo_eig_llama31_8b_lora_seed0`, movie `elbo_eig_v2_llama31_8b_lora_seed0`, word `elbo_eig_v2_llama31_8b_lora_seed0` adapters | ceiling reference on their own task's bank |

CPU-only jobs: every previous CPU job on this cluster still requested `--gres=gpu:1` (e.g. Slurm 528663); the Stage 3b build job does the same.
