# Read-out diagnostics (after Job M-E)

Why: on the official rows the students' recommendations sit near the 1/40 chance level although their first question is
informative; the running M-E diagnostics suggest that (a) later questions ignore the answers and (b) the final choice is
close to random given the evidence.  Two probes separate the two failures (agent proposal 2026-09-13, user approved).

| probe | what the model sees | what it tells |
|---|---|---|
| D2 teacher-prefix read-out (`--part prefix`) | a teacher's 10 questions + the user's answers (own teacher; Particle-Bayes+EIG), then the last-turn prompt | read-out quality with good questions: compared with the teacher's own recommendation and with the reference-posterior oracle (posterior mode of the best unseen movie = Bayes-optimal for Success@10) |
| D1 attribute swap (`--part swap`) | the same transcript, but the 40 unseen attribute rows permuted among the unchanged titles (per-row derangement) | whether the pick follows the attribute vector (reads the numbers) or the title |

Supporting CPU parts: `--part teacher_rollouts` (the four Bayesian teachers on the official rows, deterministic user, seed
10000·row as in M-A; must reproduce the M-A reference Success@10 within 0.01) and `--part oracle` (reference posterior on
every prefix and on the students' own official transcripts).  Model / adapters / decoding are the frozen official
evaluation config; the official evaluator's `generate_greedy` / `score_final` are reused.  Outputs under
`outputs/stage2_movie/readout_diagnostics_seed0/` (`prefix/`, `swap/`, `oracle/`, `teacher_rollouts/`, `report.md`, `results.json`).

Run: `python -m pytest evaluation/diagnostics/tests -q -p no:cacheprovider` (env mtp_circuit_train) → `preflight_readout.py`
→ `sbatch --dependency=afterok:<M-E> ~/paper_distilliation/scripts/stage2_movie_readout_diagnostics.sbatch` (batch, 6 × A100, 4 h).
