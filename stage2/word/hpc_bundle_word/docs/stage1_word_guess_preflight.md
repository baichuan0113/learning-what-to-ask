# Preflight: Stage 1 Word Guess (Section 2.3) evaluation job

Generated 2026-09-14T00:18:44-0500 on slogin-01

| Check | Status | Detail |
|---|---|---|
| Frozen official manifest: 400 rows, 10 vocabularies x 40 secrets, rule-based simulator on every row | PASS | revision 66940b9bd9b4, rows sha256 bbbe41cabe9b, num_tries {3: 400} |
| Official instruction example SPARK/PROOF | PASS |  |
| Pytest suite (feedback / belief / EIG / leakage / end-to-end smoke) | PASS | 19 passed in 22.92s |
| Sbatch (batch, CPU-only, tests -> 3 methods x 5 seeds -> aggregate -> plots -> tex -> manifest, no sbatch inside) | PASS | /path/to/REPO_ROOT/stage2/word/scripts/stage2_word_stage1_eval.sbatch |
| Sbatch symlinked from ~/paper_distilliation/scripts/ | PASS | /path/to/REPO_ROOT/scripts/stage2_word_stage1_eval.sbatch |
| Output directory fresh (no summary yet) | PASS | /path/to/REPO_ROOT/stage2/word/hpc_bundle_word/results/word_guess |
| Packages (numpy / scipy / torch / matplotlib) | PASS | 2.2.6 / 1.15.3 / 2.8.0+cu128 / 3.10.9 |
| sbatch NOT executed by this preflight | PASS | submission is a separate, explicit step |

```text
READY FOR SBATCH
```

```text
Submit:            sbatch /path/to/REPO_ROOT/scripts/stage2_word_stage1_eval.sbatch
```
