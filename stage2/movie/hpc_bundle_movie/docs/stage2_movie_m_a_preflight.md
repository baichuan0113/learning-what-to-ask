# Job M-A preflight (login node, 2026-09-12)

| check | status | detail |
|---|---|---|
| official manifest verified (sha256 of sorted row hashes == manifest_sha256, 1000 rows) | PASS | `data/movie_recommendation/official_test_manifest.json` |
| Stage-1 result files present (results_mtp_tau.json, results_mtp.json, results_mtp_tau_5turns.json) | PASS | `results/` |
| generator calibration on the pilot bank (20 sets x 20 users): all 12 official-comparison checks | PASS | `data/movie_recommendation/episode_bank_pilot/dataset_report.md` |
| Stage-1 replay (Bradley-Terry, 5 turns): all four teachers bit-exact on official rows 0-9 | PASS | after the 523397 fix (see Incidents): trajectories + top-1 curves identical, cos diff <= 1.8e-7 |
| ELBO transform theta = 0.9*sigmoid(z), tau 0.1 enforced by the adapter | PASS | `teacher_adapter.check_transform`, `tests/test_teacher_adapter.py` |
| pytest suite (22 tests: generator/validator/env/adapter/diagnostics/traces/SFT) | PASS | 22 passed in 133 s (env mtp_circuit, MTP_OFFLINE=1) |
| Llama-3.1-8B-Instruct tokenizer available offline; one official-row dialogue = 3545 tokens (< 4096) | PASS | env mtp_circuit, local_files_only |
| driver smoke (2 debug rows x 4 teachers, diagnostics 200k particles) | PASS | ~35 s per row per worker |
| main bank absent (phase B generates it; frozen v1 absent) | PASS | `data/movie_recommendation/` |
| sbatch dry run (`sbatch --test-only`) | PASS | batch partition, 32 CPUs, 128 GB, 8 h, --gres=gpu:1 (CPU-only, CUDA_VISIBLE_DEVICES emptied) |
| home quota | PASS | 2.3 TB free |

```text
READY FOR SBATCH
Command: sbatch /path/to/REPO_ROOT/scripts/stage2_movie_pre_job_d.sbatch
Estimated: phase C (regression, 1000 rows x 4 teachers x 2 user models) ~45 min; phase E (4400 rows x 4 teachers) ~90 min; total ~2.5-3 h on 32 CPUs.
```

## Incidents and resubmissions (2026-09-12)

- **523396** cancelled by the agent at phase C: ELBO+Random replay was trajectory- and top-1-exact but its posterior cosine differed
  from Stage 1 by 1.6e-3 (> the 1e-3 gate). The gate was relaxed to 1e-2 and the job resubmitted. In hindsight the gate was right.
- **523397** FAILED at phase C after 31 min: part B ELBO+EIG 10-turn top-1 0.393 vs Stage-1 0.416 (diff 0.023 > 0.015); part A showed
  ELBO+EIG query-1 agreement only 0.64 and ELBO+Uncertainty exact trajectories 0.20.
- **Root cause** (found on the login node, 10-row replay): `teacher_adapter.check_transform` drew 4 posterior samples
  (`model.q.rsample(4)`, i.e. `torch.randn(4, 8)`) from the *global* torch generator right after `torch.manual_seed(seed)`.
  Stage 1 never did that, so the 64 EIG samples and the 16-sample ELBO updates used a shifted random stream. That explains every
  symptom: ELBO+Random pairs come from numpy and the user's answers from a private generator (trajectories exact) while the ELBO
  posterior drifted ~1e-3 (the 523396 signal); ELBO+EIG's first query flipped in 36% of rows; ELBO+Uncertainty's first query is
  deterministic at the prior (agreement 1.00) but later turns drifted. Stage 1 itself is deterministic (its 5-turn and 10-turn
  runs agree 1000/1000 on the shared prefix).
- **Fix**: the sample check now runs inside `torch.random.fork_rng(devices=[])`, which restores the CPU generator state. With the fix
  all four teachers replay Stage 1 bit-exactly on rows 0-9 (trajectories, top-1 curves; cos diff <= 1.8e-7 vs 1e-2 before).
- **Gate tightened** (`stage1_regression.py`): all four teachers are required exact in part A (cos tolerance 1e-4, 1000x the observed
  cross-machine float32 noise and 16x below the bug signature); part B tolerance 0.015 unchanged (plan 12.6). New unit test
  `test_check_transform_leaves_global_rng_untouched`; `test_stage1_bit_exact_replay` now covers all four teachers. 23 tests pass
  (login node, 133 s).
- **Resubmitted** from phase C as Slurm **523492** (2026-09-12T21:07:24+00:00); phases A-B outputs (tests, episode_bank_main) are unchanged and reused.
- **523492** FAILED at phase F after 2 h 05 min. Phases C-E were fine: the Stage-1 regression PASSED with all four teachers
  bit-exact (Part B top-1 0.416 / 0.339 / 0.417 / 0.512, identical to Stage 1; report kept at
  `data/movie_recommendation/teacher_reference.superseded_523492_floattie/report.md`). The Master Trace QC then flagged 8 checks, one
  episode per split (`main_s0115_u18`, `main_s0190_u07`, `main_s0214_u01`), where the Stage-1 float32 top-1 disagreed with the
  Stage-2 top-1.
- **Root cause**: exact utility ties. theta has 1 decimal and scores <= 2 decimals, so utilities are exact multiples of 0.001 and
  ties are common, but `movie_task.utilities` returned the raw float64 dot product (e.g. 3.253 vs 3.2529999999999997 for two movies
  with the same exact utility 3253/1000). Consequences: `optimal_unseen` recorded a single optimum instead of the tied set, the
  tie-aware Success@10 scored a mathematically optimal recommendation as a failure (in synthetic_test all four teachers recommended
  movie 28, exactly tied with 34, and all four were scored 0), and the D1 user answered a tied seen pair Yes/No by float noise instead
  of No Preference. Census by exact integer arithmetic: official-1000 has 7 tied optima (4 detected by float) and 1134 tied seen pairs
  (696 detected; 678 of 1000 episodes contain a tied pair); episode_bank_main train 11 vs 5 tied optima and 4189 vs 2614 tied pairs.
- **Fix**: `utilities()` rounds the dot product to `UTILITY_DECIMALS = 9` (float64 noise ~1e-15, distinct utilities >= 1e-3 apart),
  which makes every downstream tie-aware quantity exact (`answer_for_pair`, `optimal_unseen`, `score_recommendation`, the
  environment, the official evaluator). The Stage-1 float32 metric path (`u_true_unseen`, `rex.eval_scores`) is untouched, so the
  Stage-1 regression stays bit-exact; the trace QC skips the tie-fragile Stage-1 top-1 comparison on tied episodes only. New
  `tests/test_tie_exactness.py` (hand-made case from `main_s0214_u01` + every exact tie of the debug bank + environment answer);
  26 main tests and 18 teacher_70b tests pass (`logs/pipeline_pytest_postfix_login.log`).
- **Outputs set aside** (renamed, nothing deleted): `episode_bank_main`, `master_traces`, `master_traces_smoke`, `teacher_reference`
  -> `*.superseded_523492_floattie`. The bank is regenerated from the same seed (generation does not depend on utilities, so the
  public rows are identical and only the derived tie fields change); its manifest hash changes, so the pin in
  `teacher_70b/configs/llama31_70b_instruct_teacher.yaml` must be updated after phase B.
- **Resubmitted** from phase A (full run on the final code) as Slurm **523630** (2026-09-12T23:18:54+00:00).
