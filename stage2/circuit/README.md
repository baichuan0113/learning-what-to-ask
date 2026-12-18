# Stage 2 — Circuit Decoding (MTP `circuit_decoding`): index

Everything for the Circuit Decoding distillation study lives in this folder (reorganised 2026-09-12; nothing deleted, only moved).
Project-wide results log: `~/paper_distilliation/summary.md` (sections "Stage 2 Circuit Decoding" … "Job E4 result").

```text
stage2/circuit/
├── README.md              this index
├── hpc_bundle/            THE self-contained pipeline (all code, frozen data, outputs, logs, docs) — paths inside are unchanged
│   ├── *.py               Episode Bank → Master Traces → SFT compile/QC → freeze (pre-Job-D, CPU); circuit_hypotheses.py = Stage-1 model
│   ├── prompts/           frozen chat template (instruction + last-turn prompt), sha256-pinned by every job
│   ├── training/          Job D: LoRA SFT of Llama-3.1-8B-Instruct (configs/*.yaml, train_sft.py, preflight, post-train checks)
│   ├── evaluation/        Jobs E: frozen N-condition official-300 evaluator (evaluate_official_circuit.py, compare/report, configs/)
│   ├── teacher_70b/       T70/S70/E70: Llama-3.1-70B-Instruct teacher → 8B student (vLLM rollouts, trie logits processor, docs/)
│   ├── eval_4cond/        Job E4: Base / ELBO+Random / ELBO+EIG / Exact-Bayes+EIG under one evaluator (docs/ = final summary)
│   ├── data/circuit_decoding/   official_test_manifest.json (300 rows), episode banks, master_traces*, sft/, frozen/
│   ├── outputs/stage2_circuit/  trained adapters (4 students) + official-300 evaluation runs (immutable once complete)
│   ├── logs/              Slurm logs of the pre-Job-D, D1/D2/D3 and E1 jobs
│   ├── docs/              stage1_circuit_summary.md, pre-Job-D report/plan copies, 70B report symlinks
│   └── tests/             CPU test-suite (pytest, env mtp_circuit_train)
├── stepbystep/            all plan documents (environment bank, pre-Job-D, D1, E1, official-300 evaluation, 70B pipeline)
├── scripts/               the sbatch files of every job (originals; ~/paper_distilliation/scripts/ holds same-named symlinks for sbatch)
├── legacy_pre_bundle/     pre-bundle Step 1–5 originals (generator, evaluator, bank scripts, tests, data copy) — superseded by hpc_bundle/, archival
├── env/                   conda environment creation logs (mtp_circuit, mtp_circuit_train)
└── strong_teacher_70b -> hpc_bundle/teacher_70b   (symlink)
```

## Slurm jobs and results (all on the frozen official 300 rows, one evaluator, greedy, one seed per student)

| Job | Slurm | What | Result |
|---|---|---|---|
| pre-Job-D | (CPU) | episode bank, master traces (ELBO+EIG / ELBO+Random / Exact-Bayes+EIG), SFT compile, freeze v1 | `hpc_bundle/docs/stage2_circuit_pre_job_d_report.md` |
| D1 | 516310 | 8B ← ELBO+EIG student | eval loss 0.061 |
| E1 | 516651 | Base vs ELBO+EIG on official 300 | 0.000 vs 0.920, p = 1.6e-83 |
| T70 / S70 / E70 | 519559 / 519560 / 519561 | 70B teacher rollouts → SFT → 8B student → 3-condition eval | 8B ← 70B: 0.000 (bit acc 0.619) |
| D2 / D3 | 523045 / 523046 | 8B ← ELBO+Random, 8B ← Exact-Bayes+EIG | eval loss 0.200 / 0.124 |
| E4 | 523127 | four conditions under one evaluator | Base 0.000 / ELBO+Random 0.500 / ELBO+EIG 0.920 / Exact-Bayes+EIG 0.643 |
| v2 data | 533449 | belief-scratchpad (v2) SFT for the three Bayesian teachers: replay beliefs, compile, QC, freeze `circuit_sft_v2` | 3,397 / 435 dialogues per teacher, 3,516 tokens, all checks PASS |
| v2 train ×3 | 533450 / 533451 / 533452 | 8B ← ELBO+EIG / ELBO+Random / Exact-Bayes+EIG, belief-scratchpad targets | best eval loss 0.0205 / 0.1052 / 0.0121, smoke PASS |
| v2 gate | 533453 | 200 held-out synthetic rows, base + 3 action-only + 3 v2 students (`evaluation/official_v2/`) | GATE PASS (2026-09-19 22:03): scratchpad / action-only Success@18 0.910 / 0.920, 0.530 / 0.485, 0.735 / 0.625; belief parse ≥ 0.999 (v2 students take 272 s / episode) |
| v2 official-300 | 533454 (3 / 3 / 2 layout, TIMEOUT at 10 h by design) → resume 533720 (`stage2_circuit_v2_official300_balanced.sbatch`, 28 min, 40 missing rows) | three v2 students on the official 300 rows + cross-run pairing with E4 (`eval_official300_v2_3cond_seed0/`) | COMPLETED 2026-09-20 08:31: Success@18 ELBO+EIG 0.927 / ELBO+Random 0.590 / Exact-Bayes+EIG 0.840; vs action-only +0.007 (p = 0.88) / +0.090 (p = 0.034) / +0.197 (p = 6.0e-09) |

Final reports: `hpc_bundle/eval_4cond/docs/stage2_circuit_4cond_official300_summary.md`,
`hpc_bundle/teacher_70b/docs/stage2_circuit_70b_distillation_summary.md`, and `~/paper_distilliation/summary.md`.

Environments: `mtp_circuit` (CPU pipeline), `mtp_circuit_train` (GPU: torch 2.8 / transformers 4.57 / peft 0.17 / vllm 0.11).
Models: `~/.cache/huggingface/hub/` — Llama-3.1-8B-Instruct (home), Llama-3.1-70B-Instruct (symlink to `$SCRATCH/hf_cache/hub`, 60-day purge).

Submitting a job (human only): `sbatch ~/paper_distilliation/scripts/<job>.sbatch` (symlinks into `stage2/circuit/scripts/` or the bundle).
