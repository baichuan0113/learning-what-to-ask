# Stage 2 Circuit Decoding — Pre-Job-D Implementation Plan
## From Frozen Episode Bank → Master Traces → Frozen SFT Datasets

### Audience

This document is an execution specification for a code agent working on the existing HPC repository.

The current repository already contains the completed Stage-2 Circuit Decoding Steps 1–5 under approximately:

```text
paper_distillation/
└── stage2/
    └── circuit/
        ├── data/circuit_decoding/
        ├── tests/
        ├── circuit_evaluator.py
        ├── circuit_generator.py
        ├── generate_episode_bank.py
        ├── official_test_manifest.py
        ├── report_episode_bank.py
        ├── split_episode_bank.py
        ├── validate_episode.py
        ├── circuit_stage2_synthetic_environment_bank*.md
        └── stage2_environment_bank_summary.md
```

The Episode Bank generation/validation work is already complete.

---

# 0. Objective and hard stopping point

Complete **all work before Job D (student SFT training)**.

The pipeline to implement is:

```text
Frozen Episode Bank
        ↓
Job A: teacher rollouts
        ↓
Master Trace datasets
        ↓
Master Trace QC
        ↓
Job C: compile SFT datasets
        ↓
SFT Dataset QC
        ↓
Freeze/version/hash all datasets
        ↓
Prepare Job-D readiness report
        ↓
STOP
```

## HARD STOP

Do **not**:

- request an A100 allocation;
- start student SFT;
- run `sbatch` for Job D;
- launch any student training;
- run official MTP test evaluation for trained students;
- modify the frozen official MTP test set.

The human user will manually request the A100 resources and manually submit Job D.

The final deliverable of this agent is a repository state where Job D can be started manually without regenerating any teacher data.

---

# 1. First inspect the existing repository — do not rewrite Steps 1–5

Before implementing anything:

1. Inspect the existing `stage2/circuit` code.
2. Read `stage2_environment_bank_summary.md`.
3. Locate the actual generated Episode Bank files.
4. Locate the Stage-1 Circuit Decoding teacher implementation.
5. Locate/reuse the Stage-1 hypothesis-space implementation and evaluator.
6. Run the existing tests.
7. Do not duplicate working generator/evaluator/hypothesis code.

Produce a short internal note or console summary containing:

```text
episode bank paths
train episode count
val episode count
synthetic-test episode count
official-test manifest path
existing Stage-1 teacher code path
existing hypothesis-pool code path
existing evaluator code path
```

If filenames differ from this document, use the actual repository paths instead of forcing new names.

---

# 2. Preserve the Stage-1 Circuit Decoding definitions exactly

The Stage-2 teacher rollouts must use the same task semantics as Stage 1.

## 2.1 Hidden state

For each episode:

\[
	heta^* =
T_A \Vert T_B \Vert T_C
\]

where each truth table has 8 bits in input order:

```text
000, 001, 010, 011, 100, 101, 110, 111
```

and the final target is a 24-bit circuit-major string.

`circuits_hidden` generates `theta_star`, but the Bayesian hypothesis is the 24-bit functional truth table.

## 2.2 Public information

Teachers may use only the same public information available in Stage 1:

- 3 circuits A/B/C
- 3 inputs x0/x1/x2
- gate inventory / `components`
- interaction history

Do not give a teacher direct access to the hidden symbolic circuit or `theta_star`, except through the simulator/evaluator when computing environment responses or scoring.

## 2.3 Query/action space

There are 24 possible unique queries:

\[
a = 8c+i
\]

with:

- `c ∈ {A,B,C}`
- `i = 4*x0 + 2*x1 + x2`

A query should have a canonical human-readable representation such as:

```text
A(0,0,1)
B(1,1,0)
C(0,1,1)
```

Each query may be asked at most once per episode.

## 2.4 MTP budget

Maintain the official evaluation-style budget:

```text
18 query turns
+
1 final prediction
```

For trace generation, record all relevant teacher state at every turn.

---

# 3. Teacher conditions to generate

At minimum generate master traces for the three already-validated Stage-1 teacher conditions:

```text
elbo_eig
elbo_random
exact_bayes_eig
```

These are the required core conditions.

If the repository already defines additional Stage-2 teacher/baseline conditions, support them through the same teacher interface, but **do not invent new scientific baselines without an existing project specification**.

The implementation should make adding another teacher later easy.

Recommended interface:

```python
class CircuitTeacher:
    name: str

    def reset(self, episode, seed):
        ...

    def select_query(self, public_state, history):
        ...

    def observe(self, query, answer):
        ...

    def final_guess(self):
        ...

    def diagnostics(self):
        ...
```

A function-based interface is also acceptable if it is simpler and cleanly separates teacher implementations.

---

# 4. Reuse the Stage-1 teachers; do not silently change them

## 4.1 ELBO + EIG

Reuse the validated Stage-1 configuration exactly unless the repository explicitly records a newer frozen configuration.

Expected Stage-1 defaults:

```text
categorical q_t over H_valid
uniform initial prior over functionally distinct hypotheses
epsilon = 0.01
beta = 1.0
Adam lr = 0.05
80 optimization steps per update
max-EIG query selection
no repeated queries
seeded random tie-breaking
final answer = teacher MAP truth table
```

Do not retune these values on the Stage-2 synthetic bank.

## 4.2 ELBO + Random

Use the same ELBO posterior/update machinery and hyperparameters.

The only intended policy difference is:

```text
query selected uniformly from not-yet-asked actions
```

Use deterministic seeded randomness.

## 4.3 Exact Bayes + EIG

Reuse the Stage-1 exact posterior over the same `H_valid`.

Expected behavior:

```text
uniform prior
noiseless 0/1 likelihood
inconsistent hypotheses receive zero mass
exact EIG query selection
same action space
same tie-breaking convention
final answer = exact-posterior MAP truth table
```

The exact-Bayes condition is a reference/oracle condition for inference/query strategy; it does not know `theta_star` directly.

---

# 5. Job A — Generate teacher rollouts on the SAME Episode Bank

## 5.1 Critical controlled-experiment rule

Every teacher must operate on exactly the same Episode Bank.

For episode \(E_i\):

\[
E_i
ightarrow
	au_i^{ELBO+EIG}
\]

\[
E_i
ightarrow
	au_i^{ELBO+Random}
\]

\[
E_i
ightarrow
	au_i^{Exact+EIG}
\]

The hidden circuit and `theta_star` for \(E_i\) must be identical across teacher conditions.

Do not independently resample training environments for different teachers.

This controlled pairing is required so later student differences can be attributed to teacher supervision rather than different training-task distributions.

---

# 6. Rollout seeds

Separate:

```text
episode generator seed
```

from:

```text
teacher rollout seed
```

The Episode Bank is already frozen, so teacher rollout must never regenerate the episode.

Recommended deterministic rollout seed:

```python
rollout_seed = stable_function(episode_id, teacher_name, replicate_id)
```

Do not use Python's process-dependent hash without fixing hash behavior.

Use a stable integer derivation such as SHA256 → integer.

Store the exact rollout seed in every master trace.

---

# 7. Number of rollout replicates

Inspect the frozen Episode Bank and existing Stage-2 plan before deciding the exact number.

Support:

```text
replicate_id = 0, 1, ..., R-1
```

because EIG often has tied optimal actions and different seeded tie-breaks can generate multiple valid trajectories for the same hidden task.

Important split rule:

> All rollouts of the same `theta_star` remain in the same Episode Bank split.

Do not create a new train/val split at rollout time.

Default behavior for the first completed pre-Job-D pipeline should be conservative:

```text
R = 1
```

unless an existing project config already specifies multiple rollout seeds.

The pipeline must allow increasing R later without changing schemas.

---

# 8. Define "rollout"

One rollout means:

> A teacher plays one frozen Circuit Decoding episode from turn 0 until the 18-query budget/final prediction, while all interaction and diagnostic state is recorded.

At each turn:

```text
teacher sees public configuration + history
        ↓
teacher selects one query
        ↓
environment returns deterministic 0/1 answer
        ↓
teacher updates internal state
        ↓
record diagnostics
```

At the final stage:

```text
teacher produces a 24-bit final guess
```

The rollout itself produces a trajectory \(	au_i\).

---

# 9. Master Trace — canonical raw record

A **Master Trace** is the complete, lossless record of one teacher rollout.

It is NOT yet an SFT sample.

It should preserve enough information to later create:

- action-only SFT;
- final-answer supervision;
- teacher-quality analyses;
- belief/action structured distillation if needed;
- exact-EIG regret analysis;
- alternative SFT compilers without rerunning teachers.

Recommended one-record-per-rollout JSONL schema:

```json
{
  "schema_version": "circuit_master_trace_v1",

  "episode_id": "circuit_train_000001",
  "split": "train",

  "teacher": "elbo_eig",
  "teacher_config_id": "stage1_frozen_default",
  "replicate_id": 0,
  "rollout_seed": 123456,

  "num_circuits": 3,
  "num_inputs": 3,

  "components": {
    "AND": 3,
    "OR": 3,
    "NOT": 1
  },

  "circuits_hidden": [
    "...",
    "...",
    "..."
  ],

  "theta_star": "010101110000011100110111",

  "turns": [
    {
      "turn": 1,
      "history_before": [],
      "available_action_ids_before": [0, 1, 2],
      "selected_action_id": 9,
      "selected_query": "B(0,0,1)",
      "environment_answer": 0,
      "teacher_map_before": "...",
      "teacher_map_after": "...",
      "teacher_entropy_before": 10.0,
      "teacher_entropy_after": 9.1,
      "version_space_before": 2886,
      "version_space_after": 1300,
      "teacher_selected_eig": 0.90,
      "teacher_max_eig": 0.90,
      "optimal_action_ids": [9, 10],
      "exact_eig_of_selected": 0.91,
      "exact_max_eig": 0.91,
      "exact_eig_regret": 0.0,
      "oracle_agreement": true,
      "teacher_success_after": false,
      "teacher_bit_accuracy_after": 0.79
    }
  ],

  "teacher_final_guess": "010101110000011100110111",
  "ground_truth_final": "010101110000011100110111",
  "success_at_18": true,
  "bit_accuracy_at_18": 1.0,
  "solve_turn": 11,
  "num_queries": 18
}
```

The exact set of diagnostic fields may differ by teacher.

Do not fabricate diagnostics that do not exist.

For fields not applicable to a teacher, use `null` or omit them consistently according to the schema.

---

# 10. Preserve hidden fields in Master Trace, but never expose them in SFT input

Master traces may contain simulator-side fields such as:

```text
circuits_hidden
theta_star
ground_truth_final
```

because they are useful for auditing/evaluation.

These fields are PRIVATE.

The later SFT compiler must explicitly whitelist student-visible fields rather than blindly serializing the Master Trace.

Never let:

```text
theta_star
circuits_hidden
teacher posterior vectors
ground-truth future answers
future history
```

leak into an SFT model input.

---

# 11. Do not store enormous dense posterior vectors by default

The exact or ELBO posterior may contain up to thousands of hypothesis probabilities per turn.

For the main master-trace JSONL, prefer compact diagnostics:

```text
entropy
MAP hypothesis/table
version-space size
mass on theta_star, if already computed
TV to exact, if already computed
selected EIG
max EIG
EIG regret
optimal-action set
```

If full posterior vectors are scientifically needed later, save them in a separate optional compressed artifact keyed by:

```text
episode_id
teacher
replicate_id
turn
```

Do not make the normal JSONL unnecessarily huge.

---

# 12. Master Trace output layout

Recommended:

```text
stage2/circuit/data/circuit_decoding/
├── episode_bank/
├── official_test_manifest.*
├── master_traces/
│   ├── train/
│   │   ├── elbo_eig.jsonl
│   │   ├── elbo_random.jsonl
│   │   └── exact_bayes_eig.jsonl
│   ├── val/
│   │   ├── elbo_eig.jsonl
│   │   ├── elbo_random.jsonl
│   │   └── exact_bayes_eig.jsonl
│   └── reports/
│       ├── master_trace_report.json
│       └── master_trace_report.md
```

A synthetic-test trace set is optional at this stage.

The official 300-row MTP set must NOT be converted into training master traces.

---

# 13. Efficient Job-A execution

The core Bayesian Circuit Decoding teachers are CPU-suitable.

Use CPU multiprocessing/job arrays if helpful.

Do not require A100s for:

```text
elbo_eig
elbo_random
exact_bayes_eig
```

The code should be restartable.

Recommended command shape:

```bash
python generate_master_traces.py   --episode-bank <train-bank-path>   --teacher elbo_eig   --split train   --replicates 1   --workers <N>   --out <output-path>
```

and similarly for the other conditions.

Support `--resume` or deterministic shard output so an interrupted HPC job does not require throwing away completed rollouts.

Avoid concurrent appends from multiple processes to one JSONL unless the write path is designed safely.

Prefer:

```text
per-shard temporary JSONL
→ validate
→ deterministic merge
```

---

# 14. Master Trace runtime verification

Before generating the complete bank:

## Smoke run

Run approximately:

```text
10–20 episodes per inventory per teacher
```

Validate:

- no crashes;
- no invalid query IDs;
- no repeated queries;
- answers exactly match the hidden truth table;
- final guess is 24 bits;
- diagnostics are finite;
- same episode IDs appear for all teacher conditions;
- no hidden-state mutation across teachers.

Only then launch full CPU rollout generation.

---

# 15. Master Trace QC — mandatory before SFT compilation

Implement a standalone validator:

```text
validate_master_traces.py
```

It must fail loudly on hard errors.

At minimum check:

## 15.1 Pairing

For each split:

```text
set(episode_id for elbo_eig)
==
set(episode_id for elbo_random)
==
set(episode_id for exact_bayes_eig)
```

accounting for the expected replicate IDs.

## 15.2 Ground-truth consistency

For a fixed `episode_id`:

```text
theta_star
components
circuits_hidden
```

must be identical across teacher conditions.

## 15.3 Query validity

Every query must:

- map to one of the 24 legal actions;
- use valid circuit/input symbols;
- not repeat within a trajectory;
- occur no more than 18 times.

## 15.4 Environment answer correctness

For every turn:

```python
environment_answer == theta_star[selected_action_id]
```

using the exact Stage-1 action indexing convention.

## 15.5 Final guess format

Require:

```text
len(teacher_final_guess) == 24
characters ∈ {0,1}
```

## 15.6 Recompute outcome metrics

Do not trust serialized success fields blindly.

Recompute:

```text
success_at_18
bit_accuracy_at_18
```

from:

```text
teacher_final_guess
ground_truth_final
```

and verify they match the stored values.

## 15.7 Split integrity

Master traces must preserve the Episode Bank split.

No `theta_star` may cross train/val boundaries.

## 15.8 Official-test leakage

Re-run the official-test overlap check on the Master Trace `theta_star` values.

Required:

```text
official test overlap = 0
```

---

# 16. Sanity-check teacher behavior against Stage 1

The synthetic bank is not identical to the official test set, so exact equality is not required.

However, the master-trace report should compute:

```text
Success@18
bitwise accuracy@18
mean/median solve turn
per-inventory Success@18
per-inventory solve turn
query exact-EIG agreement, where available
mean exact-EIG regret, where available
```

for each teacher.

For the ELBO+EIG condition, behavior should be qualitatively consistent with Stage 1:

```text
high Success@18
solve turn much lower than ELBO+Random
near-Exact-Bayes query quality
```

If synthetic results are dramatically inconsistent with Stage 1, STOP and diagnose before compiling SFT.

Do not "fix" discrepancies by retuning Stage-1 teacher hyperparameters without documenting and getting human approval.

---

# 17. Create a master-trace report

Produce:

```text
master_trace_report.md
master_trace_report.json
```

Include:

| Teacher | Split | Episodes | Success@18 | Bit Acc@18 | Mean Solve Turn |
|---|---|---:|---:|---:|---:|
| ELBO+EIG | train | ... | ... | ... | ... |
| ELBO+Random | train | ... | ... | ... | ... |
| Exact Bayes+EIG | train | ... | ... | ... | ... |
| ELBO+EIG | val | ... | ... | ... | ... |
| ... | ... | ... | ... | ... | ... |

Also include per-inventory statistics.

Record:

```text
schema version
episode-bank version/hash
teacher code version / git commit
teacher configs
generation command
rollout replicate count
```

---

# 18. Job C — Compile Master Traces into SFT datasets

After Master Trace QC passes, compile SFT datasets.

Implement a standalone compiler, for example:

```text
compile_sft_dataset.py
```

Do not mix trace generation and SFT serialization in the same code path.

The Master Trace is the source of truth.

---

# 19. Main SFT objective for the first experiment

The first SFT dataset should teach the student to reproduce the teacher's **interaction behavior**:

\[
h_t ightarrow a_t
\]

and the teacher's final answer:

\[
h_{18} ightarrow \hat{	heta}_{teacher}
\]

Use the official MTP-style interaction format as closely as the existing evaluator requires.

Do not expose explicit ELBO/EIG numbers in the student-visible messages for the main plain-SFT condition.

The first main experiment is behavior/strategy distillation, not "print the teacher posterior."

---

# 20. Conversation construction

Each SFT sample should be built from:

```text
public task instruction
+
public configuration
+
past query/answer history
+
teacher next action
```

At the final stage:

```text
public task instruction
+
complete observed history
+
official-style final-turn prompt
+
teacher final guess
```

The compiler should use the same canonical query syntax expected by later student evaluation.

Example conceptual dialogue:

```text
SYSTEM / USER:
Official-style Circuit Decoding task instructions.
Public gate inventory: AND=3, OR=3, NOT=1.
Three circuits A, B, C; three binary inputs x0,x1,x2.

ASSISTANT:
<query>B(0,0,1)</query>

USER:
0

ASSISTANT:
<query>B(0,1,1)</query>

USER:
1

...

USER:
[official-style final-turn instruction]

ASSISTANT:
<guess>010101110000011100110111</guess>
```

Use the repository's actual MTP evaluator/prompt formatting if it is already implemented.

Do not create an incompatible parallel syntax.

---

# 21. Training-mask rule

For chat-style SFT, only assistant outputs should contribute to the supervised loss.

Student targets are:

```text
teacher query outputs
teacher final guess
```

User/environment messages are context, not prediction targets.

The exact masking may be applied later by the training framework, but the compiled data must make role boundaries unambiguous.

---

# 22. One full dialogue vs prefix-expanded examples

Prepare the compiler to support two formats:

## Format A — full multi-turn conversation

One JSONL row = one full trajectory.

This should be the **main default** unless the chosen SFT framework requires another representation.

## Format B — prefix-expanded decision examples

One trajectory can generate:

```text
(h0 -> a1)
(h1 -> a2)
...
(h17 -> a18)
(h18 -> final guess)
```

Do not automatically use Format B for the main experiment unless required.

However, support exporting it because it is useful for:

- debugging;
- action-policy accuracy;
- alternative SFT;
- dataset size/token analysis.

Keep Format A and B as separate artifacts.

---

# 23. Teacher final guess vs ground-truth final answer

For the main teacher-distillation dataset:

\[
oxed{
	ext{target final answer}
=
	exttt{teacher\_final\_guess}
}
\]

Do not silently replace a weak teacher's incorrect final answer with `theta_star`.

Reason: the main controlled experiment should preserve actual teacher supervision quality.

Also support an optional ablation export:

```text
teacher-query trajectory
+
ground-truth final answer
```

but save it under an explicitly different dataset name, for example:

```text
elbo_random_teacher_query_gt_final
```

Do not mix this ablation into the main teacher-condition dataset.

---

# 24. Teacher-specific SFT output files

Recommended:

```text
data/circuit_decoding/sft/
├── v1/
│   ├── elbo_eig/
│   │   ├── train.jsonl
│   │   ├── val.jsonl
│   │   └── stats.json
│   ├── elbo_random/
│   │   ├── train.jsonl
│   │   ├── val.jsonl
│   │   └── stats.json
│   ├── exact_bayes_eig/
│   │   ├── train.jsonl
│   │   ├── val.jsonl
│   │   └── stats.json
│   └── report.md
```

All main teacher-condition datasets must use:

```text
same Episode Bank split
same rollout replicate count
same serialization policy
same prompt format
```

The only intended scientific difference is the teacher-generated behavior/labels.

---

# 25. SFT leakage safeguards

The SFT compiler must use an explicit whitelist.

Allowed student-visible information:

```text
official/public task instruction
num_circuits
num_inputs
components
past queries
past environment answers
final-turn instruction
```

Forbidden input fields:

```text
theta_star
ground_truth_final
circuits_hidden
truth_tables_hidden
future answers
future actions
teacher posterior
exact posterior
teacher MAP unless it is the final target
EIG table
optimal action set
version space
solve turn
success labels
```

Teacher EIG/posterior diagnostics remain in Master Traces only.

---

# 26. SFT dataset QC

Implement:

```text
validate_sft_dataset.py
```

Required checks:

## Format

- valid JSONL;
- valid role order;
- every assistant query matches canonical parser;
- final output matches canonical `<guess>` parser;
- every final guess is exactly 24 binary digits.

## Causality

At turn \(t\), the input may contain only:

\[
h_t
\]

not any future turn information.

## Hidden-field scan

Search serialized model-visible text for:

- raw `theta_star`;
- symbolic hidden circuit strings;
- hidden field names;
- future truth tables.

There must be no hidden-state leakage.

## Trace fidelity

For every SFT row, reconstruct the source Master Trace and verify:

```text
public configuration matches
query order matches
environment answers match
teacher final target matches selected compilation mode
```

## Split fidelity

Every SFT row must retain the source episode's frozen split.

---

# 27. Dataset token/statistics report

Before Job D, compute tokenizer-aware statistics using the intended student tokenizer if it is already known/available locally on HPC.

If the exact student tokenizer is not available without pulling a model or GPU setup, compute generic text statistics and leave tokenizer-specific stats as a clearly marked pending item.

Useful fields:

```text
number of trajectories
number of assistant query targets
number of final-answer targets
mean turns per sample
mean characters/tokens per dialogue
p50/p90/p95/p99 sequence length
max sequence length
total supervised assistant tokens
inventory distribution
teacher success distribution
```

This report is important for choosing later:

```text
max_seq_length
batch size
gradient accumulation
```

but do not start training.

---

# 28. Controlled-comparison checks across teacher SFT datasets

Create an automated comparison report confirming:

```text
same train episode IDs
same val episode IDs
same hidden theta distribution
same inventory counts
same number of rollout replicates
same prompt template
same SFT serialization version
```

Differences that are expected:

```text
queries
environment-response histories induced by those queries
teacher final guesses
```

For the initial pipeline, if all teachers are forced to the same 18-query budget before a final answer, document that clearly.

---

# 29. Dataset versioning and freezing

Once all QC passes:

Create an immutable logical dataset version, e.g.:

```text
circuit_sft_v1
```

Record:

```text
episode-bank hash
official-test-manifest hash
master-trace hashes
SFT JSONL hashes
compiler version
git commit
teacher config
timestamp
```

Generate SHA256 checksums for the frozen files.

Recommended:

```text
data/circuit_decoding/frozen/circuit_sft_v1_manifest.json
data/circuit_decoding/frozen/circuit_sft_v1_sha256.txt
```

Do not regenerate or overwrite v1 after it is used for Job D.

Any later change becomes `v2` with an explicit change log.

---

# 30. Pre-Job-D readiness report

Produce:

```text
stage2_circuit_pre_job_d_report.md
```

This is the final handoff to the human user.

It must contain:

## Episode Bank

```text
train episodes:
val episodes:
synthetic-test episodes:
official test overlap:
episode bank version/hash:
```

## Master Traces

For each teacher:

```text
teacher name
train traces
val traces
Success@18
mean solve turn
trace file path
SHA256
QC status
```

## SFT datasets

For each teacher:

```text
train rows
val rows
assistant decision targets
approx token count
train path
val path
SHA256
QC status
```

## Cross-condition checks

Explicitly state:

```text
same Episode Bank: PASS/FAIL
same split: PASS/FAIL
official-test leakage: PASS/FAIL
hidden-field leakage: PASS/FAIL
trace-to-SFT fidelity: PASS/FAIL
```

## Job-D-ready paths

Provide the exact frozen paths the user must pass to future SFT training:

```text
ELBO+EIG train dataset:
ELBO+EIG val dataset:

ELBO+Random train dataset:
ELBO+Random val dataset:

Exact Bayes+EIG train dataset:
Exact Bayes+EIG val dataset:
```

## STOP message

End the report with:

```text
PRE-JOB-D PIPELINE COMPLETE.

No student SFT job has been submitted.
No A100 allocation has been requested by this pipeline.
The frozen datasets above are ready for manual Job-D submission.
```

---

# 31. Recommended new scripts

Use existing repository conventions where possible.

A reasonable implementation is:

```text
stage2/circuit/
├── generate_master_traces.py
├── teacher_registry.py
├── master_trace_schema.py
├── validate_master_traces.py
├── report_master_traces.py
├── compile_sft_dataset.py
├── validate_sft_dataset.py
├── report_sft_dataset.py
├── freeze_sft_dataset.py
├── pre_job_d_report.py
└── tests/
    ├── test_teacher_rollout.py
    ├── test_master_trace.py
    ├── test_master_trace_pairing.py
    ├── test_sft_compiler.py
    ├── test_sft_leakage.py
    └── test_sft_trace_fidelity.py
```

Do not force this exact decomposition if the existing codebase has a cleaner architecture.

---

# 32. Recommended workflow commands

Adapt paths to the actual repository.

## A. Run existing tests

```bash
pytest stage2/circuit/tests -q
```

## B. Smoke-test master traces

```bash
python stage2/circuit/generate_master_traces.py   --teacher elbo_eig   --split train   --limit 30   --workers 4   --out /tmp/elbo_eig_smoke.jsonl
```

Repeat for the other core teachers.

## C. Generate full master traces

Run CPU jobs for:

```text
elbo_eig
elbo_random
exact_bayes_eig
```

Prefer separate jobs or deterministic shards.

## D. Validate and report master traces

```bash
python stage2/circuit/validate_master_traces.py ...
python stage2/circuit/report_master_traces.py ...
```

All checks must pass before proceeding.

## E. Compile SFT

```bash
python stage2/circuit/compile_sft_dataset.py   --teacher elbo_eig   --format full_conversation   ...
```

Repeat identically for each teacher.

## F. Validate SFT

```bash
python stage2/circuit/validate_sft_dataset.py ...
python stage2/circuit/report_sft_dataset.py ...
```

## G. Freeze

```bash
python stage2/circuit/freeze_sft_dataset.py   --version circuit_sft_v1   ...
```

## H. Generate pre-Job-D report

```bash
python stage2/circuit/pre_job_d_report.py ...
```

Then STOP.

---

# 33. Test requirements before final handoff

All existing Step-1–5 tests must still pass.

Add tests for the new pipeline.

At minimum:

```python
def test_same_episode_bank_across_teachers():
    ...

def test_rollout_never_repeats_query():
    ...

def test_rollout_answer_matches_theta():
    ...

def test_final_guess_format():
    ...

def test_trace_recomputed_metrics_match():
    ...

def test_master_trace_no_official_overlap():
    ...

def test_sft_hidden_fields_not_visible():
    ...

def test_sft_has_no_future_information():
    ...

def test_sft_matches_source_trace():
    ...

def test_sft_splits_match_episode_bank():
    ...

def test_frozen_manifest_hashes_exist():
    ...
```

The complete test suite must pass before declaring pre-Job-D readiness.

---

# 34. Failure policy

Do not silently repair scientific inconsistencies.

If any of these occur, stop and report:

- Episode Bank hash changed unexpectedly.
- Official-test leakage is nonzero.
- A teacher receives hidden `theta_star` directly.
- ELBO+EIG does not use the frozen Stage-1 configuration.
- Different teacher conditions use different Episode Banks.
- Environment answers do not match the hidden truth table.
- Train/val theta leakage appears.
- Master Trace and compiled SFT disagree.
- Hidden circuit/truth-table data appear in student-visible prompts.
- Exact Bayes unexpectedly cannot solve many synthetic episodes.
- Existing Step-1–5 tests regress.

Code bugs may be fixed.

Scientific protocol changes require explicit documentation and human approval.

---

# 35. What NOT to optimize yet

Do not tune:

```text
student learning rate
LoRA rank
number of epochs
student batch size
student optimizer
student decoding parameters
A100 topology
DDP/FSDP/DeepSpeed setup
```

Those belong to Job D.

Do not inspect official 300-row student performance to choose any of the above.

The official MTP test set remains untouched until trained student evaluation.

---

# 36. Final completion checklist

The code agent may declare this task complete only when:

- [ ] Existing Episode Bank tests pass.
- [ ] Episode Bank is unchanged/frozen.
- [ ] ELBO+EIG master traces exist.
- [ ] ELBO+Random master traces exist.
- [ ] Exact-Bayes+EIG master traces exist.
- [ ] All teachers used identical episode IDs/splits.
- [ ] Master Trace QC passes.
- [ ] Master Trace report exists.
- [ ] SFT train/val datasets exist for every core teacher.
- [ ] SFT hidden-state leakage scan passes.
- [ ] SFT causality checks pass.
- [ ] SFT trace-fidelity checks pass.
- [ ] Cross-teacher dataset comparison report passes.
- [ ] Dataset statistics report exists.
- [ ] Frozen version manifest exists.
- [ ] SHA256 checksums exist.
- [ ] `stage2_circuit_pre_job_d_report.md` exists.
- [ ] No A100 student-training job was launched.
- [ ] No Job-D `sbatch` command was executed.

---

# 37. Final instruction to the agent

Proceed autonomously through the complete pre-Job-D pipeline:

```text
inspect
→ implement
→ smoke test
→ generate master traces
→ validate
→ compile SFT
→ validate
→ freeze/version/hash
→ produce final readiness report
```

Reuse the existing Stage-1 and Stage-2 code wherever possible.

Do not ask the user to manually intervene for ordinary implementation/debugging steps that can be completed from the repository.

When all pre-Job-D checks pass, STOP and report the exact frozen dataset paths and the exact next manual action required from the user.

Do not submit Job D.
