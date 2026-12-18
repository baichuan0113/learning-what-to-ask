# Stage 3 — leave-one-task-out cross-task generalization (Track N -> TRACK C since 2026-09-16)

**Gate G0 FAILED on the P0 pilot (`docs/p0_report.md`; word student native-action parse 0.772 on circuit, 0.289 on movie) -> the plan's rule
switches Stage 3 to Track C, the canonical outer interface (plan rev 2, Appendix A; rev 1 sections 5-7).  Specification + execution record:
`docs/track_c_spec.md`.  Track C additions: `evaluation/c_protocol/` (the envelope: SFT mapping, evaluation adapters, wrapper; unit tests),
`canonical/` (`make_prompts_c.py`, `canonicalize.py`), `prompts_c/` (Track C prompt files + manifest + template hashes), `data/canonical/`
(+ `data/manifests/<task>_1800_seed0_c.json`), `evaluation/apply_c_patches.py` (protocol `c` in the three evaluators), `evaluation/preflight_c.py`,
`evaluation/configs/c_*.yaml`, `training/configs/*_c.yaml`, `evaluation/tests/test_c_end_to_end.py`, `scripts/stage3_train_S3*_c.sbatch` +
`scripts/stage3_c_*.sbatch`.  Jobs submitted 2026-09-17 00:12 CDT: training 531716/531717/531718 -> prelim circuit rows 0-99 531719 -> circuit
531720, word 531721, movie held-out 531722, movie source checks 531723 (`logs/track_c_job_ids_*.txt`).**

## Track N build (kept; the s3 results are the evidence for the switch)

Plan: `stepbystep/stage3_cross_task_generalization_plan.md` (revision 2; decisions D1–D11 confirmed by the user 2026-09-16).
Everything below was built on the SMU SuperPOD (conda env `mtp_circuit_train`); the human submits every `sbatch`.

## Layout

```text
stage3/
├── stepbystep/                 plan (rev 2) + rev-1 backup
├── evaluation/
│   ├── s3_protocol/            s3_protocol.py = REFERENCE copy of the additive evaluation protocol (+ unit tests)
│   ├── s3_regression.py        replays every stored Stage-2 output through the s3 parsers (must be an identity): docs/s3_regression.md
│   ├── apply_s3_patches.py     the additive edits of the Stage-2 evaluator drivers / model loaders (idempotent; all three tasks applied, word on 2026-09-16 after Slurm 530901)
│   ├── preflight_s3.py         CPU preflight of a Stage-3 evaluation config (any task)
│   ├── make_eval_tasks.py      GPU task list (smoke / full, shards) + runtime projection
│   ├── oracle_metrics.py       Level-1 policy metrics (regret, EIG-optimal, identified@18 / p_best@10 / isolated-by-k) + retention from finished runs
│   ├── prelim_table.py         paired table on the first N official rows across runs (partial runs allowed): docs/s3a_prelim_circuit100.md
│   ├── p0_report.py            P0 report: gate G0 per pair, foreign-state behaviour, Table C single-source matrix (Stage-2 diagonal): docs/p0_report.md
│   ├── configs/                p0_circuit_official300 / p0_movie_official400 / p0_word_official400 (pilot P0); held-out + source-check configs come after G0
│   ├── word_s3_patch/          staged copy of the s3 module for the word evaluator
│   └── tests/                  end-to-end mock tests of the s3 code paths inside the evaluators
├── data/
│   ├── make_subsets.py         frozen 1,800-row stratified subsets (D6/D7)
│   ├── subsets/                circuit_1800_seed0 / movie_1800_seed0 / word_1800_seed0 (.jsonl, rows verbatim)
│   └── manifests/              sha256 of subset + source, selection rule, group counts, row ids
├── training/
│   ├── assistant_masking.py    exact assistant-only labels (task-agnostic core of the Stage-2 module)
│   ├── dataset.py              PairedDataset (re-paired every epoch), PlainDataset, PadCollator
│   ├── balanced_trainer.py     BalancedTrainer: 0.5 tokmean_A + 0.5 tokmean_B per microbatch; balanced eval_loss; per-task train losses
│   ├── train_stage3.py         the training driver (Stage-2 recipe, two sources, manifest-verified)
│   ├── validate_training_setup.py / post_train_checks.py / write_training_report.py
│   ├── configs/                movie_word_to_circuit (S3A) / movie_circuit_to_word (S3B) / circuit_word_to_movie (S3C)
│   └── tests/                  balanced loss, pairing, collator, trainer smoke, masking
├── scripts/                    stage3_env.sh, run_tasks.py, stage3_eval_driver.sh + stage3_p0_*.sbatch, stage3_train_driver.sh + stage3_train_S3*.sbatch
├── docs/                       regression / preflight / subset reports, p0_report.md (G0 verdict + Table C), s3a_prelim_circuit100.md
├── outputs/                    p0_*_seed0 (evaluations), train_S3*_seed0 (students)
└── logs/
```

## The s3 evaluation protocol (D4)

Additive protocol key `s3` in the three Stage-2 evaluators (`evaluate_official_*.py` + `model_loader.py` edited; the frozen
`interactive_environment.py` files untouched; existing v1/v2 configs behave byte-identically): well-formed blocks of FOREIGN
tags (the other tasks' scratchpad tags `belief, scores, feedback, check, candidates, state` and action tags) are removed,
then the task's frozen parser judges the rest (circuit v1 strict; movie v2 path under the v1 prompt; word v2 path).  Budgets:
circuit 256/128, movie 256/640, word 1024.  Removed blocks stay in the transcript in front of the canonical action.
Regression: 148,246 stored Stage-2 turns + 13,100 finals replay identically (`docs/s3_regression.md`).

## Order of jobs

1. **P0 pilot** (no training): `sbatch scripts/stage3_p0_circuit.sbatch`, `scripts/stage3_p0_word.sbatch` (after the word evaluator
   patch), `scripts/stage3_p0_movie.sbatch`.  Outputs `outputs/p0_<task>_*_seed0/{results_table.md, evaluation_report.md}`.
   Gate G0: every Stage-2 student emits a parseable native action on >= 0.90 of turns on every foreign task -> Track N.
   **Status 2026-09-16 22:10 CDT: all three P0 jobs done (531434 / 531427 / 531518); G0 = FAIL** (word student: 0.772 on circuit, 0.289 on movie;
   the other four pairs 0.946-1.000) -> plan rule = Track C; user decision pending. `python evaluation/p0_report.py` regenerates docs/p0_report.md.
2. **Training** (after G0): `sbatch scripts/stage3_train_S3A.sbatch` (movie+word), `_S3B` (movie+circuit), `_S3C` (circuit+word);
   2 x A100 each, may run concurrently.
3. **Held-out + source-check evaluations** (configs written after G0; same driver as P0).

Preflights (CPU, login node): `python evaluation/preflight_s3.py --task <task> --config <yaml> --slurm-script <sbatch>` and
`python training/validate_training_setup.py --config <yaml> --slurm-script <sbatch>`; both end with READY FOR SBATCH / NOT READY.
