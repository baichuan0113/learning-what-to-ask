# Stage 3b implementation report (execution log)

Plan: `stage3/stepbystep/stage3b_eig_criterion_transfer_implementation_plan.md` + the six amendments agreed on 2026-09-17
(zero-training conditions; ELBO-teacher bridge arm; low-contrast exclusion; small pilot; Track C history rendering; explicit limits).
Code under `stage3/eig_criterion_transfer/`; nothing frozen is modified.

## Design deviations from the plan document (recorded before the affected experiment ran)

1. **Hard label on ties** (plan 3.3 "first optimal candidate in the frozen order"): a SEEDED RANDOM optimal candidate instead.  Ties are frequent
   (every query of one circuit at turn 0 has the same EIG; a solved word state has all-zero EIG) and "first in order" would teach a letter-A bias
   (18 of 20 hard labels were "A" in the first circuit smoke).  Evaluation is tie-aware as planned.
2. **Low-contrast candidate sets** (amendment 3): sets whose EIG spread is < 1e-3 (bits / nats) are kept in the files with `low_contrast: true`,
   excluded from TRAINING for every condition (compute stays matched) and from the PRIMARY metrics; their counts are reported.
3. **Dataset size** (amendment 4): train = 4 states x 1 candidate set per dialogue (<= 7,200 examples per task before the low-contrast
   exclusion), val = 2 states x 1 set from the frozen Stage-2 validation dialogues; eval banks = 4 states x 2 sets per rollout as planned.
4. **Eligible decision turns**: the quantile rule is applied over the turns with >= 8 legal actions (circuit's turn 17 has 7); otherwise as planned.
5. **Teacher bridge arm** (amendment 2): a second dataset VARIANT on the same states (`*_teacher.jsonl`) forces the ELBO+EIG teacher's own next
   action into the candidate set (+ 7 random legal actions, shuffled); the `teacher` condition trains with a hard label on that action.  The EIG
   conditions train on the random-set variant as the plan requires.  Both are evaluated on the same held-out banks.
6. **Prompt rendering**: the Llama-3.1 chat template with one user message (the ranking prompt, ending in `Answer:`) and the candidate letter as
   the FIRST assistant token (ids 32-39, single and prefix-stable); history lines in the Track C canonical form `<action>P</action> -> feedback`.
7. **Task statement** = the frozen instruction's text before its rules (circuit, movie) / before the format lines (word) + the per-episode public
   configuration message (inventory / movie tables / vocabulary).
8. **Eval-bank rollouts**: the reference-EIG greedy policy takes the first index on ties; the random policy is uniform over legal actions; both use
   the frozen environments (theta_star, secret, deterministic user).  Word EIG-greedy rollouts stop when solved (fewer states).

## Log

- 2026-09-17 10:30-12:00 CDT: repo audit (`docs/repo_audit.md`), common schema / prompt, task adapters, builders, 10-episode CPU smoke per task
  (circuit / word / movie; teacher variant; eval-bank smoke), CPU build job for the full datasets + banks submitted.
- 2026-09-17 12:45-13:30 CDT: build job 532060 (all source sets in ~25 min: movie train 7,200 examples / 0 low-contrast / positions balanced,
  word 4,167 / 1,456 low-contrast, circuit 7,200 / 2,535; circuit bank 4,800 (1,140 low-contrast), word bank 6,138 (4,392 low-contrast: the
  consistent set is tiny after the first feedback, so random 8-word sets often carry no information); movie bank building).  GPU smoke
  532062: training loop OK (2 GPUs, adapter saved); the post-check crashed on a missing log entry -> fixed, resubmitted as 532063.
  Deviation 9: `max_seq_length` = 3,840 from the token scan (movie ranking prompts are 3,387 tokens on average, max 3,552, because the
  public table lists 60 movies with 8 scores each); a first submission with 2,816 was cancelled before it ran (jobs 532064-532068).
  Note for the bridge arm: the ELBO+EIG teacher's own action is the reference-optimal candidate in only 66-72 % of movie sets (100 % on
  word and circuit), so the `teacher` condition is genuinely different from Hard-EIG on movie.
- 2026-09-17 13:25 CDT: pilot MW -> C submitted after READY preflights: soft 532069, hard 532070, shuffled 532071, teacher 532072 (gpu:2 each;
  7,200 movie + 2,711 word contrast examples -> 7,200 pairs/epoch, 900 updates/epoch, 2,700 updates; ~7.1 s/update -> ~5.3 h each), pilot
  evaluation 532073 (afterok all four; configs/eval/circuit_pilot.yaml: circuit bank rows 0-99 + the four source validation banks; conditions
  base / shuffled / hard / soft / teacher + Track C S3A-c, Track N S3A, Stage-2 in-domain circuit; contrasts; shortcut variants for base + soft).
  Zero-training conditions evaluated ahead in a separate job (same output dir); an epoch-1 checkpoint evaluation (step 900) is submitted
  automatically when the four checkpoints exist (`docs/pilot_report_epoch1.md`) as the earliest preliminary number.  Track C finished meanwhile
  (see summary.md 'TRACK C FINAL').
- 2026-09-17 14:45 CDT: zero-training evaluation 532077 COMPLETE (`docs/pilot_report_zero_training.md`).  Bug found and fixed before the trained
  conditions are evaluated: eval-bank example ids did not carry the rollout policy, so EIG- and random-history states with the same turn/set
  index collided in the paired-contrast dictionaries (742 of 1,262 examples); the evaluator now keys by (example_id, policy) and new ids
  include the policy (existing banks unchanged; `--summarize-only` rebuilt the tables).  Base on circuit rows 0-99 (1,262 contrast examples,
  chance Top-1 0.243): Top-1 0.184, norm regret 0.529, pairwise 0.413, chooses the same payload after a letter permutation only 21 % of the
  time (letter-position habit, max share 0.40); anonymised payloads give chance-level numbers (Top-1 0.264).  Track C S3A-c = base
  (Δ regret −0.010, p 0.6); Track N S3A: pairwise +0.039 (p 1e-4), regret −0.039 (p 0.1); in-domain circuit student: Top-1 0.301, regret
  0.449 (−0.116 vs base, p 1e-4) = the ceiling of this ranking interface for a policy student.
- 2026-09-17 16:10 CDT: overfit smoke 532093 (32 movie + 32 word examples, 20 epochs): the training loss reaches 0.005 (soft) / 0.000 (hard)
  within 60-80 updates -> the loss path, positions and labels are correct.  Note: `adapter_final` is the best-by-validation checkpoint
  (`load_best_model_at_end`), i.e. epoch 1 for an overfitting run, which is why the standalone evaluator saw near-uniform logits on the
  training examples.  Main pilot runs (7,200 movie + 2,711 word examples): all four losses flat at the content-blind marginal (soft / shuffled
  KL 0.33, hard CE 2.09 = ln 8) through epoch 1; epoch-1 checkpoints choose one letter on ~100 % of validation examples.  Epoch-1 evaluation
  (532088) so far: Shuffled-EIG 0.253 Top-1 / 0.413 norm regret, Hard-EIG 0.242 / 0.423 on circuit rows 0-99 = chance (0.243 / ~0.405), i.e.
  "beating the base" here is only the removal of the base's letter-position bias; source-val Top-1 at chance for both.  Probe launched:
  configs/train/MW_to_C_soft_lr1e-3.yaml (lr 1e-3, 2 epochs; hyperparameter chosen on source validation only).  Metric fix: tied bf16 logits
  count 0.5 in the pairwise accuracy (a flat predictor scored below 0.5 before); the summary now recomputes metrics from the stored logits.
- 2026-09-17 16:35 CDT: epoch-1 evaluation 532088 COMPLETE (`docs/pilot_report_epoch1.md`, metrics recomputed with the tie fix).  Held-out circuit
  rows 0-99 (1,262 contrast examples, chance Top-1 0.243): Soft-EIG 0.235 / norm regret 0.424, Hard-EIG 0.242 / 0.423, Shuffled-EIG 0.253 / 0.413,
  ELBO-teacher 0.180 / 0.515, base 0.184 / 0.529.  Soft − Shuffled: Δ regret +0.011 [−0.021, +0.044] (p 0.52) -> no EIG-specific signal; the three
  EIG arms output ONE letter for ~100 % of examples (max letter share 0.99-1.00) and beat the base only by erasing its letter-position bias.
  Source validation (manipulation check, plan section 20): every trained arm at chance (movie Top-1 0.12, word 0.17-0.19) -> Case E at epoch 1:
  the criterion was not learned in-domain, the held-out cell is uninterpretable.  Epochs 2-3 (532069-532072) and the lr 1e-3 probe (532105) pending.
- 2026-09-17 17:00 CDT: OPTION 1 chosen by the user ("just go option 1"): joint policy + ranking training (`training/train_joint.py`,
  configs `configs/train/<DIR>_joint_<cond>.yaml`).  Deviation 10 (from plan section 14): the Stage-2 assistant-token loss on the canonical
  (Track C) source dialogues is ADDED to the ranking loss, 0.5 (CE_dlg_A + w L_rank_A) + 0.5 (CE_dlg_B + w L_rank_B), w = 1; epoch = one pass
  over the 1,800 dialogues per source (225 updates x 3 epochs = the Stage-3 schedule), ranking examples drawn afresh per epoch (movie ~0.75
  passes, word ~2 passes over 3 epochs); checkpoint selection on the balanced validation sum (100 val dialogues + the ranking val bank per
  source).  Evaluation unchanged (same banks, metrics, controls); the Track C S3A-c student (policy only) is the natural extra control.
  Rationale: the letter-only ranker never left the content-blind marginal (Case E), while the in-domain policy student ranks at Top-1 0.301.
  Smoke 532119 (24 + 24 per source, 1 epoch) -> if OK: MW_to_C joint soft / shuffled / hard (gpu:2 each) + chained evaluation
  (`configs/eval/circuit_pilot_joint.yaml`, `docs/pilot_report_joint.md`).
- 2026-09-17 18:05 CDT: LR probe 532105 (lr 1e-3): epoch-1 validation identical to the lr 2e-4 runs (movie KL 0.391, Top-1 0.126, one letter for
  100 % of examples; train loss flat 0.33-0.42) -> letter-only supervision does not learn at either learning rate; the probe's second epoch was
  cancelled to free the GPUs for the joint runs (its epoch-1 checkpoint is evaluated by 532129 -> docs/pilot_report_lrprobe.md).
- 2026-09-17 19:30 CDT: JOINT epoch-1 evaluation 532139 COMPLETE (`docs/pilot_report_joint_epoch1.md`).  The criterion IS learned in-domain by the
  joint Soft-EIG model: source validation norm regret 0.329 (movie) / 0.182 (word) vs base 0.474 / 0.395, Top-1 0.280 / 0.425 vs 0.134 / 0.216
  (chance 0.125 / 0.16), letter shares balanced (0.48-0.51).  The joint Shuffled and joint Hard arms stay at chance in-domain (one letter for
  100 % of examples; the hard CE never leaves ln 8 even with the policy loss).  Held-out circuit rows 0-99: joint Soft Top-1 0.185 / norm regret
  0.517 / pairwise 0.415 = the base (0.184 / 0.529 / 0.442; Δ regret −0.012, p 0.49) and BELOW the chance-level controls (shuffled 0.435, hard
  0.417); letter share 0.79 on circuit.  Reading at epoch 1: Case D (source ranking learned, held-out transfer null).  Training losses (train):
  joint soft rank KL movie 0.37 -> 0.09, word 0.36 -> 0.01, dialogue CE movie 0.43 -> 0.17 / word 0.19 -> 0.003; joint shuffled rank KL stays
  ~0.3 (unlearnable targets, as designed); joint hard rank CE stays ~2.1.  Final 3-epoch joint models + full contrasts + shortcut variants:
  job 532123 -> `docs/pilot_report_joint.md`.
- 2026-09-17 20:30 CDT: letter-only pilot COMPLETE at 3 epochs (`docs/pilot_report.md`): all four arms at chance on circuit rows 0-99 (Soft 0.243 /
  0.419, Hard 0.237 / 0.427, Shuffled 0.229 / 0.452, ELBO-teacher 0.180 / 0.515); Soft − Shuffled Δ regret −0.033 (p 0.015) but the source
  validation check fails for every arm and the Soft model keeps the same payload after a letter permutation only 14 % of the time -> Case E
  (letter-based, not content-based).  Phase 7 launched for option 1 while the MW -> C joint final evaluation runs: MC_to_W and CW_to_M joint
  Soft + Shuffled (the decisive contrast; joint Hard skipped because it never learns even in-domain) with chained evaluations on the word
  (400 rows) and movie (1,000 rows) banks + source val banks; the MW -> C joint models are also evaluated on the full 300-row circuit bank.
- 2026-09-17 22:00 CDT: MW -> C joint final evaluation 532123 running (3-epoch models; held-out circuit rows 0-99: joint Soft Top-1 0.132 / norm regret 0.619 /
  pairwise 0.324 = BELOW the base and the chance-level controls, while source validation is strong: movie Top-1 0.453 / regret 0.227, word 0.454 / 0.141; the
  anon_payload variant returns to chance 0.242 / 0.428 -> the model applies a content-based criterion that is anti-aligned with circuit EIG).  Tooling on the
  login node while the jobs run: (i) `evaluation/report.py` now maps joint_* condition names to the soft / shuffled / hard roles (the epoch-1 joint report had
  printed "no Soft-EIG result yet") and the section-27 rule is tightened: Case A / C require Soft-EIG < Base on the CI, Hard alone beating Base is not Case C,
  and Case D notes NEGATIVE transfer when Soft-EIG is significantly worse than Base or Shuffled; (ii) `evaluation/final_report.py` (Phase 7 final report
  generator: Table 0 training, Tables 1-3, Figure-1 data with the uniform-random-choice regret from the banks, shortcut diagnostics, section-27 case per
  direction + section-19 cross-direction verdict, letter-only pilot appendix, manifests; pending directions marked; `--out docs/final_stage3b_report.md`);
  (iii) `evaluate_ranker.py --variants` (comma list) so shortcut variants can run as separate jobs.  Movie evaluation split: the queued single-condition
  jobs for base (532271) and joint_soft (532273) would have needed ~10.5 h each (16,000 held-out examples x 5 variants at ~0.46 s per 3.4k-token example)
  against the 8 h limit -> cancelled before they started and replaced by per-variant jobs on the held-out bank (base 532298-532302 without dependency,
  joint_soft 532303-532307 afterok the soft training 532253; the `none` jobs also cover the two source banks); 532272 / 532274 / 532275 unchanged; report
  job 532308 (afterok all 13) rebuilds results.json (`--summarize-only`) and writes `docs/report_movie_joint.md`.  MC_to_W trainings at epoch 0.6 (~00:20 CDT
  end), CW_to_M at epoch 1.1 (~22:50 CDT end).
- 2026-09-17 22:20 CDT: MW -> C joint pilot evaluation 532123 COMPLETE (`docs/pilot_report_joint.md`, 3-epoch adapters, circuit rows 0-99, 1,262 contrast
  examples / 100 episodes).  Case D with NEGATIVE transfer: joint Soft-EIG norm regret 0.619 / Top-1 0.132 / pairwise 0.324 vs base 0.529 / 0.184 / 0.442
  (Δ regret +0.090 [+0.060, +0.119]) and vs joint Shuffled 0.414 / 0.250 / 0.506 (Δ +0.205 [+0.177, +0.232]); worst on EIG-greedy histories (0.733 vs 0.539
  on random histories).  Source validation strong (movie regret 0.227 / Top-1 0.453, word 0.141 / 0.454, letter shares 0.17).  Shortcuts: the Soft model
  keeps its payload after a letter permutation 43 % of the time (base 24 %), anon_payload returns it to chance (0.242 / 0.428), no_history makes it worse
  still (0.082 / 0.746) -> a content- and history-based criterion that is anti-aligned with circuit EIG.  Joint Shuffled / Hard = chance with one letter
  on 87-92 % of examples.  Track C S3A-c = base (Δ regret −0.001).  Full 300-row circuit evaluation 532257 started 22:20 CDT; `docs/final_stage3b_report.md`
  generated with the pilot numbers (MW_to_C) and PENDING markers for the other two directions.
- 2026-09-17 22:45 CDT: choice diagnostic for the negative circuit result (`evaluation/circuit_choice_analysis.py` -> `docs/circuit_choice_analysis_rows100.md`,
  stored logits of 532123): the loss is concentrated at TURN 0 (joint Soft norm regret 0.882, mean EIG rank 6.1 of 8; base 0.519; joint Shuffled 0.341;
  in-domain 0.490): the model prefers dense inputs (2.57 ones vs 0.30 for the EIG-best candidate; turn-0 EIG 0.99 bits for 0-1 ones vs 0.62 for three
  ones).  With 1-5 history lines joint Soft = base (0.424 vs 0.431); with > 5 lines it is better than base / Shuffled by rank (2.9 vs 3.8 / 4.2) and
  prefers input patterns not yet tested (41 % already seen vs 57 % base, 63 % EIG-best).  Reading: a surface "rich / novel candidate" preference transfers,
  circuit's version-space split rewards sparse openings and re-tests on other circuits.  (An earlier draft of the summary.md entry guessed the opposite
  mechanism — re-querying covered inputs — and was corrected.)
- 2026-09-17 22:48 CDT: CW -> M joint trainings COMPLETE (2 GPUs each; faster than MW -> C because circuit + word prompts are short): CW_to_M_joint_soft (Slurm 532253, 97 min, best checkpoint-675): dialogue CE circuit 0.104 / word 0.017; rank loss 0.002 / 0.165; rank Top-1 0.361 / 0.412; max letter share 0.47 / 0.16; CW_to_M_joint_shuffled (Slurm 532254, 98 min, best checkpoint-675): dialogue CE circuit 0.085 / word 0.013; rank loss 0.228 / 0.337; rank Top-1 0.250 / 0.147; max letter share 0.79 / 0.79.  The joint Soft arm learned both sources' ranking (chance Top-1 circuit ~0.24, word ~0.16); the Shuffled control stays near chance with a dominant letter.  All 13 movie evaluation jobs now RUNNING (base 532298-532302 since 22:00 CDT, joint_soft 532303-532307 + 532272 / 532274 / 532275 since 22:48 CDT); report 532308 pending.  MC -> W trainings at ~1 h 41 min (end ~00:20 CDT); circuit 300-row evaluation 532257 running (started 22:20).
- 2026-09-17 23:51 CDT: MW -> C full 300-row circuit evaluation 532257 COMPLETE (`docs/report_circuit_joint_full.md`; 3,660 contrast examples / 300
  episodes; chance Top-1 0.361, uniform-random regret 0.419).  Case D with NEGATIVE transfer confirmed: joint Soft 0.289 / 0.509 / pairwise 0.471 vs
  base 0.336 / 0.457 / 0.486 (Δ regret +0.052 [+0.033, +0.071]) and vs joint Shuffled 0.363 / 0.418 (Δ +0.091 [+0.068, +0.114]); joint Hard 0.366 / 0.410;
  Track C S3A-c 0.307 / 0.500 (also below the base, +0.043; joint Soft − Track C +0.009 n.s.); in-domain 0.449 / 0.337.  Shortcuts: permuted keeps the
  payload 40 % (base 25 %), anon_payload = chance (0.361 / 0.423), no_history 0.222 / 0.634.  `docs/circuit_choice_analysis_rows300.md`: joint Soft loses
  at turn 0 (0.592 vs base 0.365; 2.47 ones vs 1.40 EIG-best; all-ones openings are the least informative on this bank, 0.41 bits vs 0.87 for one 1),
  ≈ base with 1-5 history lines, better than base with > 5 (0.536 vs 0.579; rank 3.0 vs 3.8); Track C loses on the history states instead.  Effect vs
  rows 0-99 is about half (the first 100 rows are the harder end: chance Top-1 0.243 vs 0.361).  `docs/final_stage3b_report.md` regenerated from the
  300-row results.  Movie base evaluations 532298-532302 COMPLETE (1 h 20-30 min each, i.e. ~0.3 s per 16,000-example pass); joint_soft / shuffled /
  Track C / in-domain movie evaluations running since 22:48 CDT; MC -> W trainings at ~2 h 45 min.
- 2026-09-18 00:27-00:50 CDT: INCIDENT — MC -> W joint trainings: soft 532251 COMPLETE (193 min; val rank Top-1 movie 0.459 / circuit 0.295, max share
  0.15 / 0.47); shuffled 532252 ran all 675 updates (best = checkpoint-675, eval loss 0.421; val rank Top-1 movie 0.120 / circuit 0.212, max share 0.61 /
  0.59) but FAILED in the post-training save with OSError 122 'Disk quota exceeded' (HOME): adapter_final/adapter_model.safetensors truncated at 193.5 MB
  of 335.6 MB and no tokenizer / metrics.json / TRAINING_COMPLETE; the dependent word evaluation 532255 was CANCELLED (DependencyNeverSatisfied).
  Home usage was ~185 GB (paper_distilliation 95 GB, of which stage3b outputs/train 34 GB = 12 runs x 3 checkpoints with 671 MB optimizer states each;
  .conda 40 GB; .cache 40 GB).  Recovery without deleting anything: optimizer.pt / scheduler.pt / rng_state_*.pth of every stage3b checkpoint (124 files,
  19 GiB) and outputs/smoke (7 GB, symlink left) MOVED to $SCRATCH/paper_distilliation_offload/stage3b (README_OFFLOAD.txt there; MOVED_TO_SCRATCH.txt
  in each checkpoint dir; adapters stay in HOME; $SCRATCH purges after 60 days — nothing there is needed for the reported results, only to resume a
  training).  checkpoint-675 of the failed run is intact (335,604,696 bytes = the sibling's size), so adapter_final was rebuilt from it by
  training/finalize_from_checkpoint.py (copies the best checkpoint's adapter, saves the tokenizer, writes metrics.json with the run-invariant fields from
  the sibling run + final eval / train_result parsed from the Slurm log, sha256 cb93246c19bc…, TRAINING_COMPLETE marked 'finalized from checkpoint-675').
  This is exactly what load_best_model_at_end + save_pretrained would have produced.  Word evaluation resubmitted as 532485 (no dependency; 8 h limit).
- 2026-09-18 00:53 CDT: CW -> M movie held-out evaluation COMPLETE (13 jobs, ~2 h each in parallel; summary 532308 -> `docs/report_movie_joint.md`;
  16,000 contrast examples / 1,000 episodes, chance Top-1 0.125, no low-contrast sets).  Case D (null): joint Soft 0.112 / 0.458 / pairwise 0.499 vs base
  0.115 / 0.457 / 0.496 (Δ regret +0.002 [−0.005, +0.009], p 0.67); vs joint Shuffled 0.123 / 0.448 (Δ +0.011 [+0.003, +0.018], p 0.003 -> the mechanical
  rule flags 'worse than Shuffled', magnitude 0.011); Track C S3C-c 0.123 / 0.445 (−0.012 vs base); in-domain movie v2 student 0.130 / 0.437 (−0.020 vs base,
  one letter on 92 % of examples).  The movie cell has very low sensitivity: even the in-domain policy student gains only 0.020 regret over the base on this
  ranking interface (the movie public table makes the 8 candidates near-equivalent in EIG: raw regret 0.14-0.15 nats for every condition).  Source
  validation for CW -> M joint Soft: circuit regret 0.001 / Top-1 0.934 (exact-EIG ranking on circuit is learned almost perfectly in-domain), word 0.144 /
  0.473 -> section-20 PASS.  Shortcuts: joint Soft keeps its payload after a letter permutation 63 % (base 32 %), anon_payload 0.120 / 0.449 (= its
  unablated numbers: nothing to lose), no_history 0.114 / 0.446.  Two of three directions done: MW -> C Case D negative, CW -> M Case D null.
  `docs/final_stage3b_report.md` regenerated (MC -> W pending on 532485, started 08:31 CDT after the quota incident).
- 2026-09-18 10:31 CDT: MC -> W word held-out evaluation 532485 COMPLETE (`docs/report_word_joint.md`; 1,746 contrast examples / 400 episodes; chance
  Top-1 0.160, uniform-random regret 0.442; 4,392 low-contrast sets excluded).  Case D (null): joint Soft 0.177 / 0.400 / pairwise 0.504 vs base 0.191 /
  0.385 / 0.531 (Δ regret +0.014 [−0.005, +0.033], p 0.13); joint Soft − joint Shuffled −0.050 [−0.072, −0.029] but joint Shuffled − base +0.065 (the
  joint SFT with noise targets erodes the base's word prior; the Soft loss only undoes it); Track C S3B-c 0.192 / 0.398 (= base); in-domain word v2
  student 0.175 / 0.421 (+0.036 vs base: the free-form word expert is a worse ranker of random legal words than the base).  Source check PASS (movie
  0.235 / 0.453, circuit 0.003 / 0.856).  Shortcuts: permuted keeps the payload 55 % (base 29 %), anon_payload 0.143 / 0.461, no_history 0.176 / 0.400.
- 2026-09-18 10:35 CDT: STAGE 3b FINAL — `docs/final_stage3b_report.md` regenerated with all three directions: 0 of 3 Case A -> no zero-shot transfer of
  the EIG criterion (circuit D negative, word D null, movie D null); source manipulation checks PASS everywhere; summary.md Stage 3b entry closed with the
  cross-direction table and reading (negative on the one sensitive cell, null on two low-sensitivity cells).  All Stage 3b jobs complete; nothing queued.
