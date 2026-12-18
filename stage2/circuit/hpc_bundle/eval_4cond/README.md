# eval_4cond — Job E4: four-condition official-300 evaluation (plan section 33; layout follows E70)

**Status: COMPLETED — Slurm 523127 (short, 2 x A100, 2026-09-11 14:36–16:50 CDT, exit 0, 2 h 14 min).** Official-300 Success@18: Base 0.000 / 8B←ELBO+Random 0.500 / 8B←ELBO+EIG 0.920 / 8B←Exact-Bayes+EIG 0.643 (ELBO+EIG − ELBO+Random +0.420 [+0.350, +0.487], p = 5.3e-26; Exact-Bayes+EIG − ELBO+EIG −0.277 [−0.333, −0.217], p = 1.8e-18). Results: `../outputs/stage2_circuit/eval_official300_4cond_seed0/`, summary `docs/stage2_circuit_4cond_official300_summary.md`, Slurm log `logs/slurm_s2_circuit_e4_official300_4cond_523127.out`; recorded in `~/paper_distilliation/summary.md` (section 'Job E4 result').

Question: the ELBO+EIG-distilled 8B beats Base (0.920 vs 0.000, Slurm 516651 / 519561). Which part of the Bayesian teacher
carries that gain? Compare, under ONE frozen evaluator on the official 300 rows:

| condition | adapter | rows |
|---|---|---|
| `base` | none | reused from E70 (Slurm 519561; row-for-row == Slurm 516651) |
| `elbo_random_student` | Job D2 (Slurm 523045) — same amortised posterior, random queries | new GPU episodes |
| `elbo_eig_student` | Job D1 (Slurm 516310) | reused from E70 (Slurm 519561; row-for-row == Slurm 516651) |
| `exact_bayes_eig_student` | Job D3 (Slurm 523046) — exact posterior, EIG queries | new GPU episodes |

Files (everything else is the unchanged N-condition evaluator in `../evaluation/`):

- `../evaluation/configs/official300_4cond.yaml` — frozen config (decoding / budget / smoke / bootstrap identical to E70; `reuse:` block).
- `reuse_conditions.py` — `--mode verify | copy | smoke-check`: reuse of Base + ELBO+EIG rows only after verifying byte-identical
  evaluator code, same rows / prompt / base / adapter / decoding, metrics recomputed from the 300 episode files, row-for-row identity
  with the 516651 cross-check run; copies episodes + writes `<cond>/reuse_manifest.json`; the fresh in-job smoke rows must equal the
  reused rows (`<cond>/reuse_smoke_check.json`), otherwise the job aborts before the long runs (exit 5).
- `preflight_4cond.py` — login-node preflight (CPU only). Also freezes each student's adapter hash (`adapter_final_sha256.txt`).
  Report: `docs/stage2_circuit_e4_preflight_report.md` (+ .json).
- `scripts/stage2_circuit_eval_4cond_official300.sbatch` — short partition, 2 x A100, 4 h; smoke for all four conditions, reuse
  copy + smoke-check, full runs for the two new students (one per GPU, resumable per episode), compare (6 pairs) + report + summary.
  Symlinked as `~/paper_distilliation/scripts/stage2_circuit_eval_4cond_official300.sbatch` — submitted manually by the user.
- `write_4cond_summary.py` — `docs/stage2_circuit_4cond_official300_summary.md` (teachers, students, official-300, key contrasts,
  teacher→student inheritance, reuse provenance, controlled-design checks).
- `tests/` — CPU tests (`python -m pytest evaluation/tests eval_4cond/tests -q -p no:cacheprovider` from `hpc_bundle/`, env `mtp_circuit_train`).

Output (immutable once `overall_results.json` exists): `../outputs/stage2_circuit/eval_official300_4cond_seed0/`.
