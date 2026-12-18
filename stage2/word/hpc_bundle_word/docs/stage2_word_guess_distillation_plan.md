# Stage 2 — Word Guess: paper-style synthetic vocabularies → three Stage-1 teachers → master traces → belief-scratchpad SFT → Llama-3.1-8B students → official-400 evaluation — plan

Revision 2 (2026-09-14 17:50Z). Revision 1 (16:40Z) is kept as `stage2_word_guess_distillation_plan.md.bak_v1_2026-09-14`. What changed:
(i) the paper's Word Guess data description was re-read from the PDF and is quoted in section 1 (it fixes the structure only, not the word
source); (ii) the word source was measured against the official rows — the official words are Wordle *answer* words, not uniform draws from
the 14 855-word allowed list — so D1 now pins the answers list (files and hashes in `hpc_bundle_word/data/word_pool/`); (iii) the movie
Stage-2 lessons available today (gate 1: belief scratchpad 0.105 → 0.320, read-out faithful; evaluator immutability; atomic config copies;
adapter RNG) are written into the hard rules and D5; (iv) the Stage-1 fact that ELBO+EIG and Exact Bayes+EIG produced identical guess
sequences on all 400 official rows is addressed in D3; (v) an in-distribution synthetic_test evaluation of the students was added to W-E
(D8); (vi) a Stage-1 regression phase (replay the official 400 through the new trace generator, bit-exact) was added to W-A.

Sources: (a) the MTP paper (arXiv:2508.10142; Section 2.1 "Word Guess", Table 2, Appendix A.4 instruction and transcript), (b) the frozen
official rows (`stage2/word/hpc_bundle_word/data/word_guess/official_test_manifest.json`), (c) the finished Stage-1 Word Guess code, results and
report (`stage2/word/hpc_bundle_word/stage1_word_guess/`, `results/word_guess/`, `docs/stage1_word_guess_report.md`), (d) the Circuit and Movie
Stage-2 bundles (`stage2/circuit/hpc_bundle/`, `stage2/movie/hpc_bundle_movie/`) whose job structure this plan mirrors, (e) the movie read-out
diagnosis (summary.md "Job M-F") and the v2 remedy and gate-1 result (summary.md "Stage 2 Movie v2"). Sections marked **DECISION** are where
the human may overrule the recommended default. No code is written until the human confirms D1–D12.

Status: PROPOSED — awaiting decisions D1–D12.

---

# 0. Objective, deliverables, hard rules

Objective: repeat the controlled distillation study on the third MTP task with the same framework as circuit and movie — synthetic bank →
teacher master traces → SFT → 8B students → one frozen evaluator on the official rows — and build the read-out remedy in from the start:
every assistant turn writes the belief (the set of still-possible secrets) before the action, so the student cannot learn to guess without
tracking the feedback.

```text
teachers   : ELBO+EIG, ELBO+Random, Exact Bayes+EIG     (Stage-1 settings frozen: eps 1e-6, beta 1, Adam 1600 steps / lr 0.5, tie-break
                                                         EIG -> q(a) -> index, tol 1e-12 exact / 1e-4 ELBO, commit rule 0.999, 40 turns)
student    : meta-llama/Llama-3.1-8B-Instruct + LoRA (exact circuit/movie Job-D recipe, D7)
conditions : Base, 8B<-ELBO+EIG, 8B<-ELBO+Random, 8B<-Exact Bayes+EIG, 8B<-ELBO+EIG action-only (ablation, D6)     -> 5 conditions
rows       : the 400 official episodes (primary; 10 vocabularies x 40 secrets) + synthetic_test 400 (secondary, students only, D8)
metric     : mean attempts (unsolved = 40) + median + Success@k, paired statistics vs base and between students; MTP "Success Rate" for
             word guess is unpublished as a formula -> raw attempts as in Stage 1, Success@3 / @5 as the headline success rates
```

Deliverables: `hpc_bundle_word/` extended in place (same layout as the movie bundle, section 4); frozen v1 artefacts with sha256 lists;
per-job preflights ending in READY / NOT READY; four adapters; official-400 (+ synthetic_test) results with paired statistics and scratchpad
diagnostics; a summary.md section per job; a paper-ready Stage-2 Word Guess paragraph.

Hard rules (circuit/movie rules plus the lessons of 2026-09-12..14):
1. The official 400 rows are never used for training, model selection or prompt tuning; synthetic vocabularies contain no official word (D1).
2. Every artefact a later job reads is frozen and sha256-pinned; frozen modules are never edited (new versions get new files).
3. Evaluator code never changes for an output directory that already holds `frozen_input_hashes.json` (movie gate-1 lesson); code fixes land
   between runs. Config copies into output directories are atomic (tempfile + `os.replace`) so concurrent shards never hash a partial file.
4. Adapters that replay a seeded Stage-1 reference draw nothing from the global RNG (movie 523397 lesson); the W-A regression phase must
   reproduce the Stage-1 guess sequences of all three teachers on the 400 official rows exactly (section 5, phase C).
5. The agent submits sbatch jobs only after a READY login-node preflight and records every job in `run_manifest.json` and `summary.md` (D11).
6. Tests on the login node only; all rollouts, training and evaluation run in Slurm jobs; the agent may sbatch after a READY preflight.
7. Results are reported as they come out; no ordering is encoded anywhere (the report text is conditional on the measured ordering).

---

# 1. What the paper specifies (verified from the PDF on 2026-09-14) and what it leaves open

Quoted (Section 2.1): "The objective is to guess the secret word in the fewest attempts. We start with 10 unique vocabularies of 40 words.
Each word has 5 letters. Since each word can serve as the secret word in a data point there are a total of 400 configurations. Section A.4
outlines the full instruction for this task." Section 2.1 also states that all tasks "utilize rule-based environments and deterministic
scorers". Table 2: 400 problems, max 40 turns. Appendix A.4 gives the instruction (identical to `data/hf_snapshot/word_guess/instruction.txt`)
and the transcript shape: user instruction with `{vocab}` → model `<attempt>RETRO</attempt>` → user `green, grey, grey, grey, yellow` → …
There is NO appendix describing how the Word Guess vocabularies were generated (A.1 = movie users/movies, A.2 = circuits, A.3 = twenty
questions), and the "normalised attempts" scorer is not given.

"As described in the paper" therefore means, for the training data: vocabularies of 40 distinct five-letter uppercase words; every word of a
vocabulary is the secret exactly once; the rule-based Wordle user (two-pass grey/yellow/green feedback, Stage-1 `feedback.py`, unit-tested
against the SPARK/PROOF example); the A.4 instruction verbatim; a 40-turn budget; attempts as the score. Everything else (word source, bank
size, feedback rendering) is a documented choice below.

Measured on the official rows (Stage-1 audit + today): all 400 secrets are distinct and each vocabulary's 40 words are exactly its 40 secrets;
29.2 % of the words repeat a letter; 382/400 words are in the Wordle answer list (2 315 common words; per vocabulary 90–100 %), 15 are in
the allowed-guess-only list, 3 are in no list (INDUC, JACHT, STRID). Stage-1 teacher results on these rows (reference lines): ELBO+EIG
2.292 ± 0.025 attempts (Success@2 0.682, @3 1.000), ELBO+Random 3.085 ± 0.032 (@3 0.733, @5 0.967), Exact Bayes+EIG 2.292 — identical guess
sequences to ELBO+EIG on all 400 episodes.

---

# 2. Stage-1 assets reused unchanged (`stage2/word/hpc_bundle_word/stage1_word_guess/`)

| module | reused for |
|---|---|
| `feedback.py` | feedback, codes, per-vocabulary 40 × 40 feedback matrices (also for synthetic vocabularies) |
| `env.py` | `WordGuessEnv` — the only object holding the secret (teacher rollouts and the SFT compiler use it; the LLM evaluator gets its own environment with the same feedback function) |
| `beliefs.py` | `ExactBayesBelief`, `CategoricalELBOBelief` (frozen settings) — the teachers' beliefs and the evaluator's shadow posterior |
| `eig.py`, `policies.py` | teacher action selection (EIG / random / commit rule) |
| `run_eval.py::run_episode` (or an adapter around it) | the teacher rollout loop with the belief state exposed per turn |
| `data.py` | official manifest + audit (exclusion list for D1 and the evaluator rows) |
| `results/word_guess/<method>/episodes.jsonl` | Stage-1 guess sequences on the official rows — the regression reference (hard rule 4) |

---

# 3. Decisions (the human confirms these before implementation)

**D1 — synthetic word source and anti-leakage. DECISION (changed in revision 2).** Recommended: pool = the Wordle **answer list**
(`data/word_pool/wordle-answers-alphabetical.txt`, 2 315 words, sha256 5209b35f…, source URL in `data/word_pool/SOURCES.md`) **minus the 400
official words** → 1 933 words. Measured fit to the official words: repeated-letter rate 0.329 (official 0.292), top-10 letter-frequency L1
distance 0.061 — versus 0.372 / 0.151 for the 14 855-word NYT valid list (revision 1's choice; it is dominated by obscure words such as AAHED,
AALII that the official vocabularies essentially never contain). Every synthetic vocabulary = 40 distinct words drawn uniformly without
replacement from the pool, independently per vocabulary (words recur across vocabularies, ≈ 2.3 uses per word over 110 vocabularies; the
official set does not forbid this and it does not leak anything). Guarantees, asserted by tests: no official word in any synthetic vocabulary;
no two synthetic vocabularies identical; no synthetic vocabulary equals an official one. Alternative (not recommended): a 96/4 mixture with
the allowed-guess-only list to mimic the 15 obscure official words — adds noise for a 4 % effect.

**D2 — bank size and split.** Recommended: **110 vocabularies × 40 secrets = 4 400 episodes**, split by vocabulary 90 / 10 / 10 → train
3 600 / val 400 / synthetic_test 400 (the movie bank sizes; every word of a vocabulary is the secret exactly once, as in the official rows).
No vocabulary crosses splits; word overlap between splits is allowed but reported. Seeds fixed (bank seed 0). Bank manifest = sha256 of every
vocabulary + the pool hash + the exclusion list hash.

**D3 — teachers, rollouts and the identical-teacher case. DECISION.** The three Stage-1 teachers with their frozen settings, rolled out on the
synthetic bank with the deterministic environment; ELBO+Random with one seed per episode (`RandomState(10000·episode_id + 0)`). Per turn the
trace records the belief (exact support / ELBO probabilities), the candidate set, the chosen guess, the feedback code, and diagnostics
(exact-EIG optimality and regret of the guess, candidates left, commit-rule fired). Known from Stage 1: ELBO+EIG and Exact Bayes+EIG chose
identical guesses on all 400 official rows, so their synthetic traces will be identical or nearly so (differences can only come from the
ELBO's ε-smoothing at near-ties, tolerance 1e-4 vs 1e-12). Recommended: still roll out and **train all three** (the user's request; a
student costs ≈ 1 h), report the fraction of episodes with identical guess sequences, and — if it is > 99 % — present the Exact-Bayes student
as a training-noise replicate of the ELBO+EIG student (same data, same seed; GPU non-determinism only) rather than as a contrast.
Alternative: skip the Exact-Bayes student when the traces are identical.

**D4 — student-visible prompt and feedback rendering (frozen template). DECISION.** Recommended: the official instruction text verbatim
as the first user message for **all conditions including base** (no system prompt, no scratchpad instruction; the scratchpad of D5 is learned
by SFT only). `[VOCAB]` is rendered as the words in vocabulary order inside square brackets, `, `-separated (`[RADON, RETRO, FROST, …]`).
Environment feedback = the five colour names `, `-separated as in the A.4 transcript (`green, grey, grey, grey, yellow`); the instruction's
own example uses `yellow,yellow,grey,grey,grey.` (no spaces, trailing period) — a whitespace difference, recorded as a protocol choice and
applied identically to every condition. The episode ends on the correct guess (no further user message). Rationale for keeping the prompt
verbatim: the movie v2 prompt, which *asks* for the scratchpad, made `base_v2` score 0.000 (no valid output), so the base-vs-student contrast
there is prompt-confounded; here base and students see byte-identical prompts and the only difference is the adapter.

**D5 — the belief scratchpad (the read-out remedy). DECISION.** Recommended: every assistant turn is
```text
<candidates>WORD, WORD, ...</candidates>
<attempt>WORD</attempt>
```
where `<candidates>` lists the vocabulary words consistent with all feedback so far, in vocabulary order (turn 1: all 40 words, i.e. the
vocabulary verbatim). For the exact teacher this is the posterior support; for the ELBO teachers the words with q ≥ 1e-3 (identical to the
exact support on every Stage-1 update; the compiler asserts equality on ≥ 99.9 % of turns and STOPs otherwise). The attempt may lie outside
the candidates (an information probe), so the tag means "still-possible secrets", not "my shortlist". Why this is the right analogue of the
movie remedy: the movie diagnosis (M-F) showed action-only students never learned the belief → read-out map; writing the belief every turn
(v2) raised the ELBO+EIG student from 0.105 to 0.320 on the gate rows and made `argmax(written belief · x)` exactly predict success (read-out
faithful). In Word Guess the belief *is* the candidate set and the read-out is "guess a candidate once one remains", so a correct
`<candidates>` line makes commitment trivial and eliminated-word guesses visible. Cost: ≈ 130 tokens on turn 1, ≈ 10–30 afterwards.
Alternative (not recommended as the main condition): action-only SFT as in movie v1 — kept as the D6 ablation.

**D6 — ablation.** Recommended: one **action-only** student for the ELBO+EIG teacher (same dialogues without the `<candidates>` line), to
quantify the scratchpad effect on this task in the same run (the movie study needed a separate diagnosis). Cost ≈ 1 h training + 1 GPU-hour eval.

**D7 — SFT recipe (frozen; = circuit/movie Job D).** LoRA r 32 / α 64 / dropout 0.05 on q,k,v,o,gate,up,down; 3 epochs; lr 2e-4 cosine;
warmup 0.03; wd 0.01; global batch 16; grad-norm 1; bf16; gradient checkpointing; assistant-only loss (candidates + attempt + `<|eot_id|>`);
seed 0; best-eval-loss checkpoint; 2 × A100. `max_seq_length` **1 024** (dialogues ≈ 400–800 tokens; 0 truncation asserted by the preflight).
Training data = the 3 600 train traces of one teacher (val 400 for eval loss and the format smoke). Post-training smoke on 8 val prefixes:
attempt well-formed and in the vocabulary; candidates well-formed; candidates == the exact consistent set; guess == the teacher's guess.
`assistant_masking.check_mask` already accepts a scratchpad tag prefix (movie v2 fix); the word port registers `<candidates>`.

**D8 — evaluator protocol (frozen before results). DECISION.** One evaluator for every condition: instruction of D4, greedy decoding
(bf16, SDPA, batch 1, HF transformers + PEFT as in circuit/movie), **256 new tokens per turn** (room for the base model's "think step by step"
prose; students stop at `<|eot_id|>` after ≈ 20–150 tokens), 40-turn budget. Parsing: the LAST `<attempt>…</attempt>` in the output, content
stripped and upper-cased, exact match against the vocabulary. Policies:
- malformed output or a word outside the vocabulary → **invalid attempt**: consumes a turn, feedback `Invalid attempt: guess a word from the
  vocabulary.` (the official simulator's reaction is unknown; recorded as a protocol choice), no repair, no free retry;
- a repeated legal guess → legal (the official rule only requires vocabulary membership), feedback repeated, counts as an attempt, flagged;
- `<candidates>` is optional for scoring (diagnostics only), parsed as a list of vocabulary words when present.
Rows: **official 400 (primary)** for all 5 conditions; **synthetic_test 400 (secondary)** for the 4 students only (in-distribution check;
the generalisation gap official − synthetic is reported). Metrics per condition and row set: mean attempts (unsolved = 40) with bootstrap CI,
median, Success@1/2/3/5/10/40, invalid rate, repeat rate, eliminated-word-guess rate, solve curve; paired (same rows): every student vs base
and every student pair — attempts difference (paired bootstrap, Wilcoxon) and Success@3 / @5 (exact McNemar); cluster bootstrap over
vocabularies. Scratchpad diagnostics per turn (never fed back to the model): candidates parsed; exact-set accuracy (written set == exact
consistent set) and Jaccard; secret retained in the written set; attempt ∈ written set; attempt ∈ true consistent set; exact-EIG optimality
and regret of the guess under the shadow exact posterior; commit behaviour (one candidate left → guessed it). These split any gap into
belief-tracking, policy and commitment errors, as the movie v2 diagnostics did. Reference lines: the three teachers' Stage-1 official
numbers, and their synthetic_test numbers from W-A.

**D9 — seeds.** One training seed (0) per student; greedy evaluation is deterministic; teachers as in Stage 1.

**D10 — 70B teacher.** Not in this plan (Stage-1 Word Guess has three Bayesian teachers; a vLLM port of the circuit/movie 70B teacher is
an optional later addition).

**D11 — submission.** As in the movie task: the agent submits each job after a READY login-node preflight and records it in
`run_manifest.json` and `summary.md`.

**D12 — reporting.** summary.md section per job; final table students vs base vs teachers on the official rows (+ synthetic_test column
for students); scratchpad diagnostics table; a paper-ready Stage-2 Word Guess paragraph drafted for the human to place; the Stage-1 report
gets a pointer.

---

# 4. Transcript format (exact; worked example = official row 0's vocabulary, ELBO+EIG teacher, for illustration only — official rows are
never compiled into SFT)

```text
user     : Let's play word guess. The secret word is from the following vocabulary: [RADON, RETRO, FROST, AWFUL, ... ]
           At each attempt, I will give feedback ... (official instruction verbatim, 1 019 bytes, sha256-pinned)
assistant: <candidates>RADON, RETRO, FROST, AWFUL, ..., (all 40)</candidates>
           <attempt>SLICE</attempt>
user     : grey, grey, grey, grey, grey
assistant: <candidates>RADON, AWFUL, ...</candidates>
           <attempt>RADON</attempt>
(episode ends: the guess was the secret; the environment sends no further message)
```

Serialisation rules (`sft_format_word.py`, round-trip tested): words uppercase, `, `-separated, vocabulary order; tags on their own lines;
the action-only variant drops the `<candidates>` line and nothing else; the SFT transcript for a history is byte-identical to the evaluator's
prompt for the same history (asserted by a shared renderer).

---

# 5. Jobs (each with an in-job preflight; the agent submits after a READY login-node preflight)

| job | what | resources | estimate |
|---|---|---|---|
| **W-A** pre-Job-D (CPU) | A pool + exclusions → B bank 110 × 40, validate, report → **C Stage-1 regression** (replay the 400 official rows through the new trace generator; guess sequences must equal `results/word_guess/*/episodes.jsonl` exactly for all three teachers) → D master traces 3 × 4 400 (multiprocessing) → E trace QC + report (legality, no repeats, solved ≤ 40, secret never eliminated, candidates == brute-force consistent set, teacher attempts on synthetic_test vs Stage-1 official ± 0.3, identical-sequence rate EIG vs Exact) → F SFT compile (scratchpad × 3 teachers + action-only × 1), QC, token stats → G freeze v1 → H readiness report | batch, gpu:1 placeholder, 32 CPU, 128 G, 2 h | ≈ 20–30 min (Stage 1: 2 800 episode-runs in 4.5 min on 16 workers) |
| **W-D1..D4** | four students (ELBO+EIG, ELBO+Random, Exact Bayes+EIG, ELBO+EIG action-only), one job each | 2 × A100, 3 h each | ≈ 45–60 min each (≈ 6× fewer supervised tokens than movie v1) |
| **W-E** | official-400 5 conditions + synthetic_test 4 students; base sharded (40-turn worst case: 400 × 40 turns × ≈ 6 s ≈ 27 h → 8 shards ≈ 3.5 h); each student ≈ 400 × 3–5 turns × ≈ 3 s ≈ 1 h per row set | two jobs: W-E1 base (gpu:8, 6 h), W-E2 students (gpu:8 = 4 conditions × 2 row sets, 4 h); finalizer + compare + report (CPU, afterok) | ≈ 4 h wall |
| report | compare + report + summary.md + paper paragraph | login node / CPU | minutes |

Wall-clock ≈ 6 h of jobs after approval (plus queue); implementation ≈ one working session (most modules are ports of the movie bundle).

---

# 6. Bundle layout (extend `stage2/word/hpc_bundle_word/` in place; mirrors `hpc_bundle_movie/`)

```text
hpc_bundle_word/
├── stage1_word_guess/                 frozen Stage-1 code (untouched); imported by the new modules
├── data/word_pool/                    D1: answer / allowed / NYT lists + sha256.txt + SOURCES.md (already in place, 2026-09-14)
├── word_pool.py                       D1: pool = answers − official (hash-pinned), exclusion report
├── generate_episode_bank_word.py      D2: 110 vocabularies -> 4 400 episodes, split by vocabulary; validate_episode_word.py; report_episode_bank_word.py
├── teacher_adapter_word.py            D3: Stage-1 policies + beliefs behind one interface exposing the candidate set per turn; no global-RNG draws
├── stage1_regression_word.py          hard rule 4: replay the official 400, compare with results/word_guess/*/episodes.jsonl (exact)
├── master_trace_schema_word.py        record schema (episode, teacher, turns [(candidates, guess, code)], diagnostics, attempts, solved)
├── generate_master_traces_word.py     three teachers x 4 400 episodes (CPU pool); validate_master_traces_word.py; report_master_traces_word.py
├── prompts/                           D4: official instruction (hash-pinned) + rendering rules + feedback format
├── sft_format_word.py                 D5: shared renderer (instruction, candidates + attempt turns, feedback turns), parsers; variants scratchpad | action_only
├── compile_sft_dataset_word.py        per teacher and variant (train/val); validate_sft_dataset_word.py (fidelity to traces, candidates == exact
│                                      support, secret never visible except as the final correct attempt, no official word anywhere, 0 tokens > 1 024);
│                                      report_sft_dataset_word.py
├── freeze_pre_job_d_word.py           frozen v1 hash list + manifest; pre_job_d_report_word.py (READY / NOT READY)
├── run_pre_job_d_pipeline_word.sh     phases A–H, restartable with PHASE_FROM
├── training/                          copied from the movie bundle (train_sft.py, dataset.py, assistant_masking.py, validate_training_setup.py,
│                                      post_train_checks.py, write_training_report.py) with schema word_sft_v1, scratchpad tag <candidates>,
│                                      word judges, configs/<teacher>[_action_only]_llama31_8b_lora_seed0.yaml
├── evaluation/official/               D8: interactive_environment_word.py (env owns the secret; renderer shared with sft_format_word),
│                                      evaluate_official_word.py (resumable per episode, --shard K/N, --mode finalize, atomic config copy),
│                                      metrics_word.py, compare_multi_conditions.py, report.py, preflight.py, configs/official400_5cond.yaml,
│                                      configs/synthetic400_4students.yaml, tests/
├── tests/                             pytest (CPU): pool/bank, regression, traces + QC, SFT format/compile/validate, training setup, evaluator (mock model)
├── docs/, logs/, run_manifest.json    preflights, reports, Slurm logs, job registry
└── outputs/stage2_word/               adapters + evaluation outputs (immutable once complete)
scripts/ (stage2/word/scripts, symlinked into ~/paper_distilliation/scripts/): stage2_word_pre_job_d.sbatch (W-A),
  stage2_word_train_<cond>_llama31_8b.sbatch (W-D1..D4), stage2_word_eval_official400_base.sbatch (W-E1),
  stage2_word_eval_students.sbatch (W-E2), stage2_word_eval_finalize.sbatch
```

---

# 7. Tests required before each submission (`pytest -q -p no:cacheprovider`, env `mtp_circuit_train`, login node)

- Pool/bank: pool hash == pinned; pool ∩ official = ∅; vocabularies distinct, 40 distinct five-letter uppercase words, none equal to an
  official vocabulary; every word secret once per vocabulary; split by vocabulary with no crossing; manifest hashes.
- Regression: the three teachers replay the Stage-1 guess sequences on 10 official rows exactly (full 400 in W-A phase C); adapter leaves
  the global RNG untouched.
- Traces: legality, no repeated guesses, every episode solved ≤ 40, secret never eliminated, candidates per turn == brute-force consistent
  set, first guess identical across the 40 secrets of a vocabulary (leakage), teacher attempts within ± 0.3 of the Stage-1 official means (soft).
- SFT: transcript == evaluator prefix for the same history (byte-identical); candidates line == exact support; secret never visible except as
  the final correct attempt; no official word anywhere; both variants; token stats (0 over 1 024).
- Training setup: frozen coverage, recipe identity vs the anchor config, masking (candidates + attempt supervised, user text not), 0 truncation.
- Evaluator (mock model): parsers (last tag, case, invalid, repeat), environment feedback == Stage-1 feedback, scoring (attempts, Success@k),
  scratchpad diagnostics (exact-set accuracy, secret retained, eliminated-word guesses), resume/immutability, atomic config copy, shard +
  finalize, smoke, compare/report on produced outputs.

---

# 8. Failure policy

- W-A phase C (regression) fails → STOP; it is a port bug until proven otherwise (movie lesson: A/B the RNG before accepting "numerics").
- W-A QC fails → STOP, fix the generator/adapter, regenerate; nothing is frozen until QC passes.
- Training OOM → per-device batch 1 × accumulation 8 for all configs (recipe identity).
- Evaluation timeout → resubmit (resumable per episode); evaluator code is never edited for an existing output directory.
- If a student's exact-set accuracy is high but attempts are poor, the failure is the guess policy (EIG imitation), not the read-out —
  diagnose with the per-turn EIG regret before changing anything. If exact-set accuracy is low, the scratchpad did not transfer — report as
  is; a v2 with the feedback restated in the scratchpad (per-letter constraints) would be the next step, decided by the human.

---

# 9. Completion checklist

- [ ] D1–D12 confirmed by the human
- [ ] pool + bank frozen (pool = answers − official; 4 400 episodes; 3 600 / 400 / 400)
- [ ] Stage-1 regression exact on the official 400 for all three teachers
- [ ] master traces for the three teachers, QC PASS, teacher quality + identical-sequence rate reported
- [ ] SFT (scratchpad × 3 + action-only × 1) compiled, QC PASS, frozen v1
- [ ] W-D1..D4 TRAINING COMPLETE, smoke PASS
- [ ] W-E official-400 (5 conditions) + synthetic_test (4 students), one evaluator: results table, paired statistics, scratchpad diagnostics
- [ ] summary.md sections, paper paragraph, run_manifest.json, memory
