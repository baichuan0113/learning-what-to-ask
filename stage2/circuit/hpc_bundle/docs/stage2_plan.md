# Stage 2 — Circuit Decoding Synthetic Environment Bank
## Implementation Plan for Steps 1–5

### Goal

Implement the **teacher-independent synthetic Circuit Decoding environment bank** that will later be used to generate SFT trajectories from multiple teachers.

This stage should **not yet implement SFT, LLM training, or teacher rollout**.

The output of this stage is a validated collection of synthetic Circuit Decoding episodes:

\[
E_1, E_2, \ldots, E_N
\]

where every episode \(E_i\) is a hidden Circuit Decoding problem generated independently of the teacher that will later solve it.

The central design principle is:

> **Generate the task independently, then run different teachers on exactly the same hidden tasks.**

---

# 1. Stage-1 facts that must remain unchanged

The Stage-1 Circuit Decoding validation used the MTP Circuit Decoding setting with the following structure:

- 3 circuits: `A`, `B`, `C`
- 3 binary inputs: `x0`, `x1`, `x2`
- each circuit therefore has 8 possible input combinations
- the hidden target is the joint 24-bit truth table
- input ordering is:

\[
i = 4x_0 + 2x_1 + x_2
\]

so each circuit's truth table is ordered:

```text
000, 001, 010, 011, 100, 101, 110, 111
```

and the full hidden state is circuit-major:

```text
A[8 bits] | B[8 bits] | C[8 bits]
```

Thus:

\[
\boxed{\theta^* = \text{24-bit joint truth table}}
\]

The symbolic circuits are the hidden programs that generate \(\theta^*\), but they are **not** the latent hypothesis used by the Stage-1 teacher.

Use:

```text
circuits_hidden
```

for the hidden symbolic programs and:

```text
theta_star
```

for the joint truth table.

Conceptually:

\[
\texttt{circuits\_hidden}
\rightarrow
\texttt{theta\_star}
\]

where `theta_star` is obtained by evaluating all three circuits on all 8 binary inputs.

---

# 2. Scope of this implementation

Implement only:

1. Freeze the official MTP Circuit Decoding test set.
2. Implement/reuse the synthetic circuit generator.
3. Generate synthetic episodes disjoint from the official test set.
4. Validate every generated episode.
5. Build and save a teacher-independent episode bank.

Do **not** implement yet:

- ELBO+EIG rollout
- Exact Bayes rollout
- Random rollout
- Master trace generation
- SFT JSONL compilation
- LoRA/SFT training
- student-model evaluation

Those are the next phase.

---

# 3. Step 1 — Freeze the official MTP test set

The official Hugging Face Circuit Decoding split contains 300 test episodes.

These 300 rows must remain evaluation-only.

## 3.1 Load all 300 official episodes

For each row, extract at minimum:

```text
components
circuit_joint_lookup
```

Normalize the official joint lookup into exactly one canonical 24-bit string.

Example:

```text
010101110000011100110111
```

## 3.2 Build the official truth-table exclusion set

Create:

```python
official_test_theta = set(...)
```

containing all unique official 24-bit truth tables.

Every synthetic episode must satisfy:

\[
\boxed{
\theta^*_{\text{synthetic}}
\notin
H_{\text{official-test}}
}
\]

This check must be performed on the **24-bit functional truth table**, not on the symbolic circuit expression.

Reason:

Two different symbolic circuits can be functionally equivalent.

Therefore:

```text
different circuit syntax
```

does not imply:

```text
different task
```

for this benchmark.

## 3.3 Save a frozen test manifest

Recommended output:

```text
data/circuit_decoding/official_test_manifest.json
```

Suggested fields:

```json
{
  "dataset": "arianhosseini/mt_puzzles",
  "subset": "circuit_decoding",
  "split": "test",
  "num_rows": 300,
  "unique_theta_count": 300,
  "theta_star_hashes": [
    "..."
  ]
}
```

Also save the canonical truth tables or stable hashes used for exclusion.

The generation code should load this manifest every time synthetic data are generated.

---

# 4. Step 2 — Implement or reuse the MTP-style circuit generator

The synthetic environment should be generated from the MTP Circuit Decoding construction rules rather than sampling uniformly from the enumerated hypothesis pool.

The Stage-1 implementation already inferred a grammar consistent with the published circuit generator:

- one circuit combines the three inputs into one output
- binary gates are `AND` and `OR`
- unary gates are `NOT`
- signals are combined layer by layer
- unused signals are carried forward
- all allocated gates are used
- NOT gates may occur on leaves, intermediate nodes, or the root
- multiple symbolic programs may map to the same truth table

If reusable generator code already exists in the project, prefer reusing or refactoring it rather than independently implementing a different grammar.

## 4.1 Keep the Stage-1 task dimensions fixed

For the first Stage-2 dataset:

```text
num_circuits = 3
num_inputs = 3
```

Do not introduce:

- 4 inputs
- 4 circuits
- new gate types
- larger circuits

in the main Stage-2 Circuit Decoding dataset.

Those would change the task distribution.

## 4.2 Use the same three gate inventories as the official benchmark

Generate only:

| AND | OR | NOT |
|---:|---:|---:|
| 3 | 3 | 0 |
| 3 | 3 | 1 |
| 1 | 5 | 2 |

Represent one inventory as:

```json
{
  "AND": 3,
  "OR": 3,
  "NOT": 1
}
```

## 4.3 Important distribution rule

Do **not** generate the training environment by uniformly sampling a truth table from `H_valid`.

Instead:

1. sample/generate a symbolic circuit collection using the MTP-style generator
2. evaluate the generated circuits
3. obtain the resulting 24-bit `theta_star`

This preserves the distinction:

\[
p_{\text{environment}}(\theta)
\neq
q_0(\theta)
\]

The environment generation distribution and the later teacher prior are separate objects.

The Stage-1 teacher may still use a uniform prior over functionally distinct hypotheses later.

---

# 5. Step 3 — Define one synthetic episode \(E_i\)

An episode is one hidden Circuit Decoding problem.

Use:

\[
E_i
=
(
\text{public configuration},
\text{hidden circuits},
\theta_i^*
)
\]

Recommended schema:

```json
{
  "episode_id": "circuit_train_000001",
  "generator_seed": 18372,

  "num_circuits": 3,
  "num_inputs": 3,

  "components": {
    "AND": 3,
    "OR": 3,
    "NOT": 1
  },

  "circuits_hidden": [
    "symbolic circuit A",
    "symbolic circuit B",
    "symbolic circuit C"
  ],

  "theta_star": "010101110000011100110111",

  "truth_tables_hidden": {
    "A": "01010111",
    "B": "00000111",
    "C": "00110111"
  }
}
```

The following are hidden simulator/evaluator fields:

```text
circuits_hidden
theta_star
truth_tables_hidden
```

They must never be shown to a future student model.

The student-visible public task information will eventually contain only fields such as:

```text
num_circuits
num_inputs
components
interaction history
```

---

# 6. Step 4 — Canonical truth-table evaluation

Implement one trusted function:

```python
evaluate_joint_truth_table(circuits) -> str
```

It must evaluate each circuit on exactly these inputs:

```text
000
001
010
011
100
101
110
111
```

For each circuit:

```python
A_bits = ...
B_bits = ...
C_bits = ...
```

Then return:

```python
theta_star = A_bits + B_bits + C_bits
```

Required assertions:

```python
assert len(A_bits) == 8
assert len(B_bits) == 8
assert len(C_bits) == 8
assert len(theta_star) == 24
assert set(theta_star) <= {"0", "1"}
```

This function should be treated as the canonical simulator-side truth-table implementation.

---

# 7. Step 5 — Validate every generated episode

Every generated candidate must pass all checks below before entering the episode bank.

## 7.1 Gate inventory check

For the three generated symbolic circuits combined:

```python
count_AND == components["AND"]
count_OR  == components["OR"]
count_NOT == components["NOT"]
```

All allocated gates must be used.

## 7.2 Input structure check

Each circuit must be a valid program under the selected generator grammar.

Validate that the circuit construction satisfies the same input/gate constraints used in Stage 1.

## 7.3 Non-constant output check

Reject circuits that violate the MTP Circuit Decoding rules, including invalid constant-output circuits if the generator produces them.

For each circuit truth table:

```python
assert bits != "00000000"
assert bits != "11111111"
```

if this matches the project’s existing interpretation of the MTP rules.

## 7.4 Truth-table reproducibility check

After generating symbolic circuits:

```python
theta_1 = evaluate_joint_truth_table(circuits)
theta_2 = evaluate_joint_truth_table(circuits)
assert theta_1 == theta_2
```

The simulator must be deterministic.

## 7.5 Hypothesis-space membership check

Reuse the existing Stage-1 hypothesis enumeration:

```python
H_valid = get_hypothesis_pool(components)
```

and assert:

\[
\boxed{
\theta^* \in H_{\text{valid}}
}
\]

This is an important consistency check between:

```text
synthetic generator
```

and:

```text
Stage-1 teacher hypothesis space
```

If this assertion fails, do not silently accept the episode.

Treat it as a generator/hypothesis-space mismatch.

## 7.6 Official-test leakage check

Reject:

```python
if theta_star in official_test_theta:
    reject()
```

The final synthetic data must have:

\[
\boxed{
\Theta_{\text{synthetic}}
\cap
\Theta_{\text{official}}
=
\varnothing
}
\]

## 7.7 Duplicate handling

Track both:

```text
symbolic circuit duplicate
functional truth-table duplicate
```

Functional duplication is more important.

The dataset code should support two modes:

### `unique_theta=True`

Only one episode per unique 24-bit `theta_star`.

Useful for:

- validation
- dataset audits
- synthetic holdout sets

### `unique_theta=False`

Allow repeated `theta_star` with different valid symbolic programs/seeds.

Potentially useful later for training data volume.

However, all dataset splitting must be performed by `theta_star`, not by generated episode row.

---

# 8. Build the teacher-independent Episode Bank

Do not attach any teacher behavior yet.

The episode bank should contain only hidden tasks.

Recommended structure:

```text
data/circuit_decoding/episode_bank/
├── train.jsonl
├── val.jsonl
├── synthetic_test.jsonl
└── dataset_report.json
```

## 8.1 Split by \(\theta^*\), not by row

First group all episodes by:

```text
theta_star
```

Then assign each unique truth table to exactly one split.

Required:

\[
\Theta_{\text{train}}
\cap
\Theta_{\text{val}}
=
\varnothing
\]

\[
\Theta_{\text{train}}
\cap
\Theta_{\text{synthetic-test}}
=
\varnothing
\]

\[
\Theta_{\text{val}}
\cap
\Theta_{\text{synthetic-test}}
=
\varnothing
\]

and all three must also be disjoint from the official MTP test set.

Never allow:

```text
same theta_star + different seed
```

to appear in different splits.

---

# 9. Recommended generation stages

Do not immediately generate the full training bank.

## Debug bank

```text
~100 episodes
```

Purpose:

- generator correctness
- schema validation
- truth-table evaluation
- leakage checks
- hypothesis membership checks

Do not use this bank for the final paper experiment.

## Pilot bank

```text
~1,000 episodes
```

Purpose:

- validate downstream teacher rollout
- validate SFT compilation later
- estimate runtime and storage
- rough hyperparameter/debug work

Do not treat this as the final Stage-2 training set.

## Main bank

Target after the pipeline is validated:

```text
~5,000–10,000 episodes
```

Exact size can be chosen later using a data-size ablation.

Important:

For inventory `3/3/0`, the Stage-1 functionally distinct hypothesis pool has only 252 joint truth tables.

Therefore the number of unique training truth tables for this inventory is inherently limited, especially after excluding official-test truth tables.

Do not fabricate artificial uniqueness.

Later, multiple teacher trajectories over the same `theta_star` may be generated using different valid tie-breaking seeds, but those trajectories must remain within the same data split.

---

# 10. Inventory balancing

For the first main dataset, use a controlled inventory distribution.

A reasonable initial target is approximately balanced:

```text
1/3 : 3/3/0
1/3 : 3/3/1
1/3 : 1/5/2
```

Do not let rejection sampling silently create a heavily skewed dataset.

Record exact counts in the dataset report.

---

# 11. Reproducibility requirements

Every episode must contain:

```text
generator_seed
generator_version
```

Recommended additional metadata:

```json
{
  "generator_version": "mtp_circuit_v1",
  "created_with_git_commit": "...",
  "hypothesis_pool_version": "...",
  "official_test_manifest_hash": "..."
}
```

Generation should be deterministic:

```python
episode = generate(seed=s, inventory=inventory)
```

must produce exactly the same result when rerun with the same code/version.

---

# 12. Required dataset report

Before any teacher rollout starts, generate:

```text
dataset_report.md
```

or:

```text
dataset_report.json
```

The report must include at least:

### Counts

- total generated candidates
- accepted episodes
- rejected episodes
- rejection reasons

### Per inventory

- number of accepted episodes
- number of unique `theta_star`
- number of duplicate truth tables
- fraction of total data

### Leakage

```text
official-test theta overlap = 0
train/val theta overlap = 0
train/synthetic-test theta overlap = 0
val/synthetic-test theta overlap = 0
```

### Structural validity

```text
invalid gate inventory = 0
invalid truth-table length = 0
invalid symbols = 0
hypothesis-pool membership failures = 0
```

### Circuit validity

- constant circuit rejection count
- generator exceptions
- malformed circuit count

---

# 13. Required automated tests

Implement unit/integration tests before creating the main bank.

Suggested tests:

```python
def test_truth_table_ordering():
    ...

def test_joint_truth_table_length():
    ...

def test_gate_inventory_exact():
    ...

def test_generator_deterministic_by_seed():
    ...

def test_theta_in_hypothesis_pool():
    ...

def test_no_official_test_overlap():
    ...

def test_split_disjoint_by_theta():
    ...

def test_hidden_fields_are_marked_private():
    ...
```

Add a smoke test:

```python
generate 100 episodes
validate all 100
assert zero leakage
assert zero hypothesis-space mismatch
```

---

# 14. Suggested code layout

A clean implementation could use:

```text
distilling_paper/
└── stage2/
    └── circuit/
        ├── generate_episode_bank.py
        ├── circuit_generator.py
        ├── circuit_evaluator.py
        ├── official_test_manifest.py
        ├── validate_episode.py
        ├── split_episode_bank.py
        ├── report_episode_bank.py
        └── tests/
            ├── test_generator.py
            ├── test_evaluator.py
            ├── test_leakage.py
            └── test_splits.py
```

Reuse existing Stage-1 code where possible, especially:

```text
circuit_hypotheses.py
```

and any existing circuit parser/evaluator.

Avoid creating a second inconsistent truth-table implementation if a trusted Stage-1 implementation already exists.

---

# 15. Suggested internal API

## Generate one episode

```python
def generate_episode(
    inventory: tuple[int, int, int],
    seed: int,
) -> dict:
    ...
```

## Evaluate hidden circuits

```python
def evaluate_joint_truth_table(
    circuits,
) -> str:
    ...
```

## Validate one episode

```python
def validate_episode(
    episode: dict,
    official_test_theta: set[str],
    hypothesis_pool: set[str],
) -> dict:
    # Return validation results.
    # Raise or mark rejected for any hard failure.
    ...
```

## Generate bank

```python
def generate_bank(
    n_target: int,
    inventory_weights: dict,
    seed: int,
    unique_theta: bool,
) -> list[dict]:
    ...
```

## Split bank

```python
def split_by_theta(
    episodes,
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1,
    seed=0,
):
    ...
```

---

# 16. Acceptance criteria for Steps 1–5

Do not proceed to teacher rollout until all of the following are true:

- [ ] official 300-row test set is frozen and hashed
- [ ] synthetic generator is deterministic by seed
- [ ] only the three intended inventories are used
- [ ] all generated truth tables are exactly 24 bits
- [ ] truth-table ordering matches Stage 1
- [ ] every accepted `theta_star` belongs to the Stage-1 `H_valid`
- [ ] official-test functional overlap is exactly zero
- [ ] train/val/synthetic-test overlap by `theta_star` is exactly zero
- [ ] gate-count validation passes for every accepted episode
- [ ] hidden circuits and `theta_star` are stored but explicitly private
- [ ] episode-bank generation is independent of teacher choice
- [ ] dataset report is generated automatically
- [ ] 100-episode smoke test passes with zero hard failures

Only after these conditions pass should the next phase begin:

```text
same Episode Bank
    ↓
ELBO+EIG rollout
Random rollout
Exact-Bayes+EIG rollout
    ↓
Master traces
    ↓
SFT compilation
```

---

# 17. Key conceptual definitions

## Episode \(E_i\)

The \(i\)-th hidden Circuit Decoding problem.

It contains the public configuration plus simulator-only hidden circuits and `theta_star`.

## \(\theta_i^*\)

The hidden 24-bit joint truth table:

\[
\boxed{
\theta_i^*
=
T_A \Vert T_B \Vert T_C
}
\]

It is the latent state used by the Stage-1 Bayesian teacher.

## `circuits_hidden`

The symbolic Boolean programs that generate `theta_star`.

They are simulator-side ground truth, not the Stage-1 latent hypothesis itself.

## Episode Bank

A collection of hidden tasks:

\[
\boxed{
\mathcal E
=
\{E_1,\ldots,E_N\}
}
\]

constructed before any teacher interacts with them.

This same bank will later be reused across teacher conditions so that Stage-2 teacher comparisons are controlled.

---

# 18. First implementation milestone

The immediate milestone is:

```text
Generate 100 synthetic episodes
        ↓
all structural checks pass
        ↓
all theta_star ∈ H_valid
        ↓
official-test overlap = 0
        ↓
save debug episode bank
        ↓
produce dataset report
```

Do not start teacher rollout until this milestone is complete.
