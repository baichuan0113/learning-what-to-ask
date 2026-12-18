# Stage 3b — cross-task transfer of the EIG criterion (ranking)

Plan: `stage3/stepbystep/stage3b_eig_criterion_transfer_implementation_plan.md` + six amendments (2026-09-17): zero-training conditions
(Track C / Track N / Stage-2 in-domain adapters on the ranking banks), an ELBO-teacher bridge arm, low-contrast exclusion, a small pilot,
Track C history rendering, explicit limits.  Execution log + deviations: `docs/implementation_report.md`; audit: `docs/repo_audit.md`.

Question: after learning to rank 8 legal next actions by reference EIG on two source tasks, does the student zero-shot rank actions on a
held-out task?  Conditions: Base, Shuffled-EIG (same compute, permuted targets), Hard-EIG, Soft-EIG (primary), ELBO-teacher action
(bridge), + the Track C / Track N cross-task students and the Stage-2 in-domain student without ranking training.

```text
build/       s3b_common.py (schema, frozen prompt, targets), adapters.py (frozen EIG / environments per task), build_ranking_examples.py
             (source train/val: 4 states x 1 set per dialogue; *_teacher variant), build_eval_state_bank.py (official banks: EIG-greedy +
             random rollouts, 4 states x 2 sets), qc_dataset.py -> docs/dataset_qc.md
training/    ranking_data.py, loss.py (8-way KL / CE on the letter logits), train_ranker.py (LoRA, task-balanced pairs), preflight_train.py
evaluation/  evaluate_ranker.py (all conditions on the same banks, shortcut variants, clustered paired bootstrap), metrics.py, paired_stats.py, report.py
configs/     train/<DIR>_<cond>.yaml (MW_to_C, MC_to_W, CW_to_M x soft|hard|shuffled|teacher), eval/circuit_pilot.yaml
scripts/     stage3b_build_cpu.sbatch, stage3b_smoke_gpu.sbatch, stage3b_train_<DIR>_<cond>.sbatch (gpu:2), stage3b_eval_circuit_pilot.sbatch (gpu:1)
data/        source/<task>/{train,val}[_teacher].jsonl (+ manifests), eval/<task>_official*/bank.jsonl (evaluation only)
outputs/     train/<DIR>_<cond>/adapter_final, eval/<name>/{results.json, results.md}, smoke/
docs/        repo_audit.md, implementation_report.md, dataset_qc.md, pilot_report*.md, report_{circuit_joint_full,word_joint,movie_joint}.md,
             final_stage3b_report.md (regenerate: python evaluation/final_report.py --out docs/final_stage3b_report.md; pending directions are marked)
tests/       python -m pytest tests -q
```

STATUS 2026-09-18: COMPLETE — final verdict in `docs/final_stage3b_report.md` (0 of 3 directions Case A; circuit negative, word / movie null); execution log `docs/implementation_report.md`.
Order: build (CPU job) -> GPU smoke -> pilot MW -> C (4 trainings, gpu:2 each) -> pilot evaluation on circuit rows 0-99 (`docs/pilot_report.md`)
-> the other two directions + full banks -> `docs/final_stage3b_report.md`.
