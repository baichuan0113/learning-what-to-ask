# Strong 70B teacher → 8B distillation (Stage 2, Movie Recommendation)

Port of `stage2/circuit/hpc_bundle/teacher_70b/` (plan `../../stepbystep/stage2_movie_recommendation_full_pipeline_plan.md`,
section 16).  The fifth teacher of the study: `meta-llama/Llama-3.1-70B-Instruct` rolled out on the SAME frozen
`episode_bank_main` train / val / synthetic_test rows as the four Bayesian teachers, under the same D1 environment and the
same student prompt, then compiled into the same Action-only SFT format and distilled into an 8B student with the frozen
Job M-D recipe (config `../training/configs/llama31_70b_instruct_llama31_8b_lora_seed0.yaml`).

```text
Llama-3.1-70B-Instruct (vLLM, BF16, TP=4, greedy, exact legal-string trie)  →  70B Master Traces (movie_master_trace_v1)
  →  QC + post-hoc particle-EIG diagnostics + teacher report  →  Action-only SFT (movie_sft_70b_v1)  →  QC  →  freeze
  →  8B LoRA student (Job M-D5)  →  official-1000 evaluation as condition 6 of Job M-E
```

## Layout

| What | Where |
|---|---|
| teacher config (model, revision, decoding, engine, smoke, diagnostics, pinned bank hash) | `configs/llama31_70b_instruct_teacher.yaml` |
| rollout (vLLM, TP=4, turn-wise batching, resume / shards, atomic parts) | `generate_70b_master_traces.py`, `teacher_backends.py` (+ `MockTeacher` for CPU tests) |
| legal-output policy (public action grammar only) + exact token-trie logits processor | `structured_decoding.py`, `legal_logits_processor.py` (identical to circuit) |
| post-hoc reference-posterior EIG diagnostics (never seen by the teacher) | `diagnose_70b_traces.py` |
| Master Trace QC / teacher report / SFT compile / SFT QC / freeze | `validate_70b_master_traces.py`, `report_70b_teacher.py`, `compile_70b_sft.py`, `validate_70b_sft.py`, `freeze_70b_sft.py` |
| login-node preflight (READY FOR SBATCH gate) | `preflight_t70.py` → `docs/stage2_movie_t70_preflight.md` |
| unit tests (CPU, mock teacher, miniature bank; plan sec 21) | `tests/` — `MTP_OFFLINE=1 python -m pytest teacher_70b/tests -q -p no:cacheprovider` from `hpc_bundle_movie/` (env `mtp_circuit_train`) |
| Slurm scripts | `../scripts/stage2_movie_70b_teacher_data.sbatch` (M-T70), `../scripts/stage2_movie_70b_sft_compile.sbatch` (M-S70), symlinked from `~/paper_distilliation/scripts/` |
| submission with `afterok` dependencies + job-id manifest | `submit_pipeline.sh` → `../run_manifest.json` |
| reports | `docs/` (preflight, smoke report, teacher data report, D5 training preflight, `environment_t70.txt`) |
| 70B Master Traces | `../data/movie_recommendation/master_traces_70b/{train,val,synthetic_test}/llama31_70b_instruct.jsonl` (+ `parts/`, `smoke/`, `reports/`) |
| 70B Action-only SFT | `../data/movie_recommendation/sft/movie_sft_70b_v1/llama31_70b_instruct/{train,val}.jsonl` |
| frozen manifest / hash list | `../data/movie_recommendation/frozen/movie_70b_teacher_sft_v1_{manifest.json,sha256.txt}` |

## Jobs

| Job | Resources | Does |
|---|---|---|
| M-T70 `stage2_movie_70b_teacher_data.sbatch` | batch, 4 × A100-80GB, 32 CPU, 256 GB, 4 h, resumable | frozen-input + checkpoint checks → unit tests → smoke (20 debug episodes, hard QC, 192-row throughput benchmark) → train / val / synthetic_test rollout (4 400 episodes, atomic 96-episode waves) → diagnostics at merge → Master Trace QC → teacher report |
| M-S70 `stage2_movie_70b_sft_compile.sbatch` | batch, CPU (gpu:1 placeholder), 1 h | SFT compile (frozen compiler, D12 teacher recommendation target) → SFT QC incl. 8B-tokenizer 0-truncation at 4096 → freeze `movie_70b_teacher_sft_v1` → D5 student preflight |
| M-D5 `stage2_movie_train_llama31_70b_instruct_llama31_8b.sbatch` | batch, 2 × A100, 8 h | the frozen M-D recipe on the 70B SFT (see `../training/README.md`) |

Protocol (agent submits, authorised 2026-09-12): `preflight_t70.py` READY → `bash teacher_70b/submit_pipeline.sh [--with-d5]`
→ job ids appended to `../run_manifest.json` → poll `sacct` → verify `docs/` reports against the plan → next job.
A timed-out T70 is resumed with `--resume-t70` (completed waves are kept; the smoke benchmark is skipped once PASS).

## Protocol decisions carried over from the circuit run (no silent change)

* Teacher checkpoint = the instruction-tuned release at the pinned HF revision, full BF16, never quantized.
* Teacher-visible information = exactly the student prompt (system instruction, public configuration message, its own
  previous outputs, the environment's Yes / No / No Preference feedback).  No hints, no chain-of-thought, action-only output.
* Legal-output constraint = our exact token-trie logits processor over the PUBLIC legal strings (question turns: every
  not-yet-asked ordered pair as the full canonical sentence; final turn: the 40 `<recommend>TITLE</recommend>` strings).
  vLLM's xgrammar `choice` backend is not used (over-permissive in the circuit run).  Greedy under the mask = highest-scoring
  legal completion token by token.  Fallback `none` (strict parser + frozen invalid / repeat rule) exists but is not used.
* Outputs outside the legal set are never retried, only recorded; the Master Trace QC requires a valid-question rate of 1.000.
* The 70B SFT differs from the Bayesian SFT only in the teacher-induced questions / answers / recommendation (asserted by
  `validate_70b_sft.py` against the frozen ELBO+EIG SFT: same episode IDs and order, same system / configuration /
  last-turn messages, same role structure, same prompt hash).
* Post-hoc particle-EIG diagnostics (200 000 grid particles, seed 0, tau 0.1) are identical to the Bayesian traces' and are
  computed after generation from the recorded interactions.

## Status / run log

* 2026-09-12: code ported (generator, backends, decoding, diagnostics, QC, report, compile, SFT QC, freeze) and completed
  with the unit tests (18, CPU, miniature bank), `preflight_t70.py`, the M-T70 / M-S70 Slurm scripts and `submit_pipeline.sh`.
  Waiting on Job M-A (frozen `movie_pre_job_d_v1`, Bayesian reference traces / SFT) before the preflight can be READY.
* The 70B checkpoint (30 shards, ~131 GiB) is on `$SCRATCH` (`~/.cache/huggingface/hub/... -> /lustre/.../hf_cache`);
  scratch is purged after 60 days (downloaded 2026-09-10), so T70 must run before ~2026-11-09 or the download is repeated.
* Optional (plan 16.4): a direct 70B run on the official 1 000 rows for the teacher comparison table is NOT implemented
  (the generator only rolls bank splits); the 8B←70B student is evaluated on the official rows by Job M-E.
* **T70 #1 = Slurm 523819** (batch, 4 × A100, 2026-09-12 23:15 CDT): model load 223 s; smoke 20 debug-bank episodes with
  invalid 0.000 / repeat 0.000 / final parse 1.000 (the exact-trie constraint holds); throughput benchmark wave 96: 9 676 ep/h,
  99 862 tok/s processed, estimated full run 0.45 h. Smoke **QC FAIL** for a QC-configuration reason only: the smoke QC paired the
  debug-bank episode IDs against the main bank's Bayesian reference traces (10 vs 3 600 rows). Fixed (`check_reference=False` for the
  debug-bank smoke; the full run keeps the hard pairing check) with a reproducing test; S70/D5 cancelled and the chain resubmitted.
