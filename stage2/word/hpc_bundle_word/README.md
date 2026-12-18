# MTP Word Guess — Stage 1 (teacher validation) and Stage 2 (distillation into Llama-3.1-8B) — `hpc_bundle_word/`

Self-contained bundle (relocatable; no absolute paths).  **Collaborators: read `collab/README.md` — two sbatch commands.**

```text
stage1_word_guess/        Stage-1 teacher code (ELBO+EIG / ELBO+Random / Exact Bayes+EIG), frozen; results/word_guess/ = Stage-1 official-400 results
stage2_word_guess/        Stage-2 data pipeline: word_pool (D1) -> episode_bank (D2) -> teacher_adapter + stage1_regression (D3, hard rule 4)
                          -> master_traces (+QC) -> sft_format / compile_sft (D5 candidates scratchpad + D6 action-only) -> freeze -> run_pre_job_d (W-A)
                          -> sft_format_v2 / compile_sft_v2 / freeze_v2 / run_v2_compile (W-C2: the v2 letter-level scratchpad SFT, compiled from the same frozen traces)
prompts/                  the official instruction verbatim (sha256-pinned)
data/                     hf_snapshot/ + word_guess/official_test_manifest.json (400 rows), word_pool/ (Wordle lists), word_guess_stage2/ (W-A outputs)
training/                 LoRA SFT (recipe = circuit/movie Job D; max_seq_length 2048 v1 / 4096 v2), preflight, post-training smoke, 7 configs (3 v1, 3 v2, action-only)
evaluation/official/      the frozen evaluator (official 400 / synthetic_test rows; 40 turns; invalid/repeat policy; scratchpad + exact-EIG diagnostics),
                          compare (paired bootstrap, Wilcoxon, McNemar), report, preflight, configs (job1 first-100 / official400 5-cond / synthetic400)
collab/                   job1_elbo_eig_first100.sbatch, job2_all_students_official400.sbatch, cluster_config.sh, run_tasks.py (GPU scheduler),
                          make_tasks.py, collect_results.py, check_env.py, download_model.sh, README.md
env/                      requirements + setup_env.sh (+ the full reference freeze)
tests/, training/tests/, evaluation/official/tests/   CPU tests (run the three suites separately)
docs/                     plan (stage2_word_guess_distillation_plan.md), Stage-1 report, W-A readiness / regression reports, W-C2 v2 compile report
outputs/stage2_word/      adapters + evaluations (created by the jobs); results_to_send/  what goes back to the author
```

Plan and decisions: `docs/stage2_word_guess_distillation_plan.md` (revision 2, approved 2026-09-14).  Key protocol facts:
official instruction verbatim for every condition (no scratchpad instruction; base and students see identical prompts);
assistant turn (v2, shipped; 2026-09-14) = `<feedback>` (the previous guess's letters paired with the colours) + `<check>` (every previously listed
candidate with its elimination reason or `ok`) + `<candidates>` spelled letter by letter (the exact consistent set, D5) + `<attempt>WORD</attempt>`,
learned by SFT only (v1 = a packed `<candidates>` line only; it did not track the feedback — 31.9 attempts on official rows 0–99 vs 3.09 for v2);
feedback `green, grey, grey, grey, yellow`; the LAST `<attempt>` tag is the guess; invalid / out-of-vocabulary = turn consumed;
attempts (unsolved = 40) and Success@k are the metrics; paired statistics on the same rows.

Tests: `python -m pytest tests -q -p no:cacheprovider; python -m pytest training/tests -q -p no:cacheprovider; python -m pytest evaluation/official/tests -q -p no:cacheprovider`
