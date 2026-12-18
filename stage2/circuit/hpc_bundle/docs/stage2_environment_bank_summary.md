# Stage 2, Steps 1–5 — Circuit Decoding synthetic environment bank: what was done

This document records the implementation of
`circuit_stage2_synthetic_environment_bank_plan.md` (Steps 1–5: freeze the
official test set, MTP-style generator, episode schema, canonical evaluator,
validation, teacher-independent episode bank). No teacher rollout, trace
generation, SFT compilation or training was implemented, as the plan requires.

Everything lives in `distilling_paper/stage2/circuit/`:

```
circuit_evaluator.py          Step 4  canonical theta* evaluation (wraps the Stage-1 evaluator)
circuit_generator.py          Step 2  MTP-style layered generator + episode schema (Step 3)
official_test_manifest.py     Step 1  frozen official 300-row test set + exclusion set
validate_episode.py           Step 5  every per-episode check, hard vs soft failures
split_episode_bank.py                 split by theta*, stratified by inventory
report_episode_bank.py                dataset_report.{json,md} + distribution audit
generate_episode_bank.py              bank builder (generate → validate → split → report → save)
tests/                                21 pytest tests incl. the 100-episode smoke test
data/circuit_decoding/
  official_test_manifest.json         the frozen exclusion set (sha256 71c7e184…2343c)
  episode_bank_debug/                 100 episodes, unique theta*
  episode_bank_pilot/                 962 episodes
  episode_bank_main/                  4 296 episodes  (plan-conformant, allocation = paper)
  episode_bank_main_poolweighted/     4 296 episodes  (alternate allocation, see §6)
  generation_run.log                  console output of the whole chain
tests_run.log                         pytest -v output (21 passed)
```

Each bank directory holds `train.jsonl`, `val.jsonl`, `synthetic_test.jsonl`,
`bank_manifest.json` (config, generation statistics, hashes) and
`dataset_report.json` / `dataset_report.md`.

---

## 1. Step 1 — the official MTP test set is frozen

`official_test_manifest.py` loads all 300 rows of
`arianhosseini/mt_puzzles` / `circuit_decoding` / `test`, canonicalises every
`circuit_joint_lookup` to one 24-bit string, asserts that the published
symbolic circuits reproduce it under the canonical evaluator (300/300), and
writes the manifest with: dataset/subset/split, `num_rows = 300`,
`unique_theta_count = 300`, per-inventory counts (100 each of 3/3/0, 3/3/1,
1/5/2), the sorted list of canonical tables, their sha256 hashes, the
exclusion-set hash `manifest_sha256`, and the per-row records (key,
components, circuits, table, hash). `load_manifest()` re-verifies the hash
every time it is called, and `generate_episode_bank.py` loads it on every run;
its hash is stamped into every synthetic episode.

## 2. Step 2 — the generator

No generator code existed in the project (Stage 1 only enumerates H_valid), so
`circuit_generator.py` implements the MTP construction from the paper with the
grammar Stage 1 verified on all 900 official circuits:

- **Fixed dimensions**: 3 circuits, 3 inputs; only the three benchmark
  inventories are accepted (`generate_episode` raises on anything else).
- **Allocation across circuits** (`allocation="paper"`, the default and the
  literal reading of the paper): each AND/OR gate is assigned to a uniformly
  random circuit, redrawn until every circuit has ≥ ⌈log₂3⌉ = 2 binary gates
  (with six binary gates that means exactly two each); each NOT goes to a
  uniformly random circuit.
- **Layered construction inside a circuit**: start from `[x0, x1, x2]`; while
  gates remain, pick one of the remaining gate *instances* uniformly; a binary
  gate consumes two uniformly chosen signals (kept in list order) and appends
  `( s_i op s_j )`, a NOT consumes one signal and appends `( not s )`; the
  rest are carried forward. All gates are used, every input is used exactly
  once, one signal remains. NOTs can therefore sit on a leaf, an inner node or
  the root and can stack — exactly the placements seen in the official data.
- **Printing** uses the dataset's own format (`( x[1] & ( x[0] | x[2] ) )`),
  so the Stage-1 parser/evaluator applies unchanged.
- **Determinism**: `generate_episode(inventory, seed)` draws only from
  `random.Random(seed)`; the test suite asserts bit-identical re-generation.
- The truth table is computed twice, independently: from the AST's bit masks
  and by the canonical string evaluator; the two must agree (asserted per
  episode and in the tests).

A second allocation mode, `pool_weighted`, is provided for the reason given in
§6; it changes only how the inventory is split across the three circuits, not
the layered construction.

## 3. Step 3 — the episode schema

One episode (`generate_episode`) is the plan's schema plus reproducibility
metadata:

```
episode_id, generator_seed, generator_version = "mtp_circuit_v1", allocation_mode,
num_circuits = 3, num_inputs = 3, components = {AND, OR, NOT},
circuits_hidden = [A, B, C]  (symbolic programs),
theta_star = 24-bit joint table, truth_tables_hidden = {A, B, C},
gate_allocation_hidden, private_fields = [circuits_hidden, theta_star,
truth_tables_hidden, gate_allocation_hidden],
bank_name, created_with_git_commit, python_version,
hypothesis_pool_version (sha256 of the inventory's H_valid), official_test_manifest_hash
```

`public_view(episode)` strips every field listed in `private_fields`; the test
suite checks that the public view contains neither `theta_star` nor the
circuits.

## 4. Step 4 — canonical truth-table evaluation

`circuit_evaluator.evaluate_joint_truth_table(circuits)` is the single trusted
implementation. It wraps Stage 1's `eval_symbolic` (no second implementation
was written), fixes the input order 000, 001, …, 111 with x0 the most
significant bit (i = 4·x0 + 2·x1 + x2), concatenates A‖B‖C, and carries the
plan's assertions (three 8-bit tables, 24 bits, symbols ⊆ {0, 1}).
`canonicalize_theta` normalises lookup strings. Ordering is tested against the
300 official rows and against hand-computed tables (`x[0]` → `00001111`,
`x[2]` → `01010101`).

## 5. Step 5 — validation, duplicates, splitting, reporting

`validate_episode(episode, official_test_theta, hypothesis_pool)` runs, in
order: schema → dimensions → inventory allowed → circuit structure (tokens,
balanced parentheses, each input exactly once, exactly two binary gates) →
exact gate inventory → evaluation (twice) → 24-bit length and symbols →
non-constant per-circuit tables → reproducibility and agreement with the
stored `theta_star` / `truth_tables_hidden` → **membership in the Stage-1
H_valid** → **official-test overlap** → private fields marked. Every failure
except the official overlap is a *hard* failure; the bank builder raises on
hard failures instead of skipping them (a hard failure would mean a
generator / hypothesis-space mismatch). Across all 93 537 validated candidates
in the four banks, every hard check passed (all counts 0 in the reports).

Duplicate handling in `generate_bank`: identical symbolic programs are always
rejected; identical truth tables with different programs are rejected when
`unique_theta=True` and accepted (and counted) when `unique_theta=False`.
Generation for an inventory stops at its target, at the attempt budget, or
when 20 000 consecutive candidates yield nothing new (program space
exhausted); shortfalls are recorded, never filled with fabricated rows.

`split_by_theta` groups episodes by `theta_star`, shuffles the unique tables
of each inventory with the split seed, and assigns each table to exactly one
of train / val / synthetic_test (80/10/10, at least one table per split per
inventory). `check_split_disjoint` asserts pairwise-empty intersections, and
every split is disjoint from the official set by construction.

`report_episode_bank` writes the required report: candidate/accepted/rejected
counts with reasons, per-inventory accepted episodes, unique tables, duplicate
tables, fraction of the bank, pool size, official tables, maximum unique
available, the four leakage overlaps, the structural-validity counters, the
split sizes, and the distribution audit of §6.

## 6. The three banks, and two findings that shape the next phase

Commands actually run (all logged in `data/circuit_decoding/generation_run.log`):

```
official_test_manifest.py
generate_episode_bank.py --bank-name debug            --n-target 100  --seed 1 --unique-theta
generate_episode_bank.py --bank-name pilot            --n-target 1000 --seed 2
generate_episode_bank.py --bank-name main             --n-target 6000 --seed 3
generate_episode_bank.py --bank-name main_poolweighted --n-target 6000 --seed 3 --allocation pool_weighted
```

| bank | target | accepted | unique θ* | per inventory 3/3/0 · 3/3/1 · 1/5/2 | candidates | rejected: official overlap · duplicate program · duplicate θ* | splits train/val/test | leakage |
|---|---|---|---|---|---|---|---|---|
| debug (unique θ*) | 100 | 100 | 100 | 34 · 33 · 33 | 133 | 25 · 0 · 8 | 82 / 9 / 9 | 0 |
| pilot | 1 000 | 962 | 743 | 296 · 333 · 333 | 25 554 | 11 197 · 13 395 · 0 | 790 / 96 / 76 | 0 |
| main (paper) | 6 000 | 4 296 | 2 630 | 296 · 2 000 · 2 000 | 28 015 | 10 775 · 12 944 · 0 | 3 397 / 435 / 464 | 0 |
| main_poolweighted | 6 000 | 4 296 | 3 126 | 296 · 2 000 · 2 000 | 39 835 | 14 002 · 21 537 · 0 | 3 460 / 411 / 425 | 0 |

The whole chain (manifest + four banks) ran in about two minutes.

**Finding 1 — the 3/3/0 inventory is capacity-limited at 296 episodes, and
this is exact, not a sampling failure.** An exhaustive enumeration of the
generator's program space (every gate order, signal choice and NOT placement)
gives, per inventory: 3/3/0 → 540 distinct programs over 252 tables; 3/3/1 →
9 720 over 3 924; 1/5/2 → 27 702 over 2 886. The generator reaches exactly
the Stage-1 H_valid in all three cases (an independent consistency check of
the enumeration, in addition to the per-episode membership test). After
excluding the 100 official tables per inventory, 3/3/0 has 152 tables and
only **296 distinct programs** left (134 balanced tables × 1 printed form +
18 unbalanced tables × 9 forms); the pilot and both main banks each found all
296 and then stalled. The plan's balanced 1/3 target is therefore
unattainable for 3/3/0 without fabricating duplicates (which the plan
forbids); the main banks hold 296 / 2 000 / 2 000 episodes (6.9 % / 46.6 % /
46.6 %), recorded as a shortfall of 1 704 in the report. Recommendation for
the rollout phase: rebalance 3/3/0 with more tie-breaking seeds per task
(the plan already foresees multiple teacher trajectories per `theta_star`,
kept inside one split) rather than with more environment rows.

**Finding 2 — the official test set is distributed like uniform sampling over
H_valid, and the paper-literal allocation is not.** For each inventory the
frequencies of gate-allocation types among the 100 official episodes match,
within sampling noise, the frequencies implied by drawing joint tables
uniformly from H_valid (3/3/0: 82 % fully balanced vs 85.7 % expected; 3/3/1:
80 % vs 82.6 %; 1/5/2: 44/34/18/4 % vs 43/30/23/3 %). A generator that sends
each gate to a random circuit puts only ~40 % on the balanced allocation. The
distribution audit in every `dataset_report.md` makes this visible:

| inventory | allocation type | main (paper) | main_poolweighted | official | uniform over H_valid |
|---|---|---|---|---|---|
| 3/3/1 | one AND + one OR per circuit, NOT anywhere | 40.2 % | 78.3 % | 80.0 % | 82.6 % |
| 3/3/1 | unbalanced types (three, summed) | 59.8 % | 21.7 % | 20.0 % | 17.4 % |
| 1/5/2 | (0,2,1),(0,2,1),(1,1,0) | 23.2 % | 29.0 % | 34.0 % | 30.2 % |
| 1/5/2 | (0,2,0),(0,2,0),(1,1,2) | 10.6 % | 3.4 % | 4.0 % | 3.3 % |
| 3/3/0 | fully balanced | 45.3 % | 45.3 % | 82.0 % | 85.7 % |

The `pool_weighted` allocation (draw the ordered allocation with probability
proportional to the number of tables it can realise, then run the same
layered construction) reproduces the official allocation frequencies for
3/3/1 and 1/5/2. For 3/3/0 both modes give 45.3 % because the bank contains
the *entire* available program space, so its composition is fixed by
capacity, not by sampling — matching the official 82 % there is again a
rollout-time weighting question. NOT placement (leaf vs subtree) is close to
the official data in both modes (52–54 % on a leaf vs 56 % for 3/3/1; 49 % vs
51 % for 1/5/2).

What this means for the plan's section 4.3: the intended distinction
p_environment(θ) ≠ q₀(θ) does hold for the `paper` bank, but in the direction
of a *train/test shift* against the official benchmark, whose episodes look
uniform over H_valid — the same distribution the Stage-1 teacher uses as its
prior. `episode_bank_main` is the plan-conformant deliverable;
`episode_bank_main_poolweighted` is the alternate I recommend considering for
the SFT data if the official test set is the evaluation target. Both banks
use the same seeds, the same exclusion set and the same splitting rule, so
the choice can be made (or ablated) later without regenerating anything.

## 7. Tests

`tests/` (run with `.venv/bin/python -m pytest distilling_paper/stage2/circuit/tests`;
pytest 9.1.1 was installed into the venv for this) — 21 tests, all passing
(`tests_run.log`):

- evaluator: input ordering, official rows reproduce their lookups, 24-bit
  joint table and its assertions, canonicalisation, AST-vs-string agreement
  on 500 random circuits;
- generator: deterministic by seed, exact gate inventory for both allocation
  modes, only the three inventories accepted, each input used once with two
  binary gates, paper-mode allocation constraint, every generated θ* in
  H_valid (both modes, 300 seeds × 3 inventories), dataset string format,
  private fields stripped by `public_view`;
- leakage: manifest frozen and hashed (300 rows, 300 unique tables, 100 per
  inventory), no official overlap among accepted episodes, the validator
  rejects an injected official task as a soft failure and flags corrupted
  tables / gate counts / inventories as hard failures;
- splits: disjoint by θ* with duplicated tables present, deterministic in the
  split seed, and the **100-episode smoke test** (generate, validate all,
  zero hard failures, zero leakage, zero pool mismatches, disjoint splits).

## 8. Acceptance criteria (plan section 16)

- [x] official 300-row test set frozen and hashed (`official_test_manifest.json`, sha256 `71c7e184…2343c`)
- [x] synthetic generator deterministic by seed (test + per-episode `generator_seed`, `generator_version`, git commit, Python version)
- [x] only the three intended inventories used (generator raises otherwise; report counts)
- [x] all generated truth tables exactly 24 bits (validator; 0 failures over 93 537 candidates)
- [x] truth-table ordering matches Stage 1 (shared evaluator; 300/300 official rows reproduced)
- [x] every accepted θ* belongs to the Stage-1 H_valid (0 membership failures; generator provably reaches exactly H_valid)
- [x] official-test functional overlap exactly zero (0 in every bank; 35 999 overlapping candidates were rejected across the four banks)
- [x] train/val/synthetic-test overlap by θ* exactly zero (0 in every bank)
- [x] gate-count validation passes for every accepted episode (0 failures)
- [x] hidden circuits and θ* stored but explicitly private (`private_fields`, `public_view`, test)
- [x] episode-bank generation independent of teacher choice (no teacher code is imported anywhere in stage2/)
- [x] dataset report generated automatically (`dataset_report.json` + `.md` per bank)
- [x] 100-episode smoke test passes with zero hard failures (`test_smoke_100_episodes`)

Deviation from the plan's numbers, stated rather than hidden: the pilot has
962 instead of 1 000 episodes and the main banks 4 296 instead of 6 000,
entirely because of the 3/3/0 capacity limit (Finding 1). The three-way
balance requested in section 10 is met for the debug bank and for the two
large inventories, and cannot be met for 3/3/0 with distinct programs.

## 9. Using the bank

```python
import sys; sys.path.insert(0, "distilling_paper/stage2/circuit")
from generate_episode_bank import load_bank
from circuit_generator import public_view
splits = load_bank("distilling_paper/stage2/circuit/data/circuit_decoding/episode_bank_main")
ep = splits["train"][0]
public_view(ep)        # what a student may see: num_circuits, num_inputs, components, ids, metadata
ep["theta_star"]       # simulator/evaluator only: answers y = theta_star[8*c + i]
```

The next phase (ELBO+EIG, Random and Exact-Bayes+EIG rollouts over the same
bank, master traces, SFT compilation) starts from these files unchanged.

## 10. HPC hand-off: `hpc_bundle/`

`stage2/circuit/` alone is not self-contained: the three teachers (ELBO + EIG,
ELBO + Random, exact Bayes + EIG) live in `section2.1/circuit/`, and the
official rows come from the Hugging Face dataset. `build_hpc_bundle.py`
assembles **`stage2/circuit/hpc_bundle/`** (46 files, 9.2 MB), a flat
directory holding only what the pre-Job-D plan needs:

- Stage-1 teachers: `circuit_hypotheses.py` (H_valid, evaluator, official
  rows) and `circuit_validation.py` (the three models, `run_episode`);
- the Stage-2 bank code and `bank_adapter.py` (bank episode → teacher input);
- `tests/` (the 21 Step 1–5 tests);
- `data/circuit_decoding/` (frozen manifest, the four banks, generation log);
- `docs/` (Stage-1 report, Stage-2 plan and this summary, the pre-Job-D
  agent plan);
- `requirements.txt` (numpy, torch on CPU, pytest; datasets optional).

Two source changes make the flat copy work: the Stage-2 modules look for the
Stage-1 code next to themselves before falling back to the repo layout, and
`circuit_hypotheses.official_rows()` reads the 300 official rows from the
frozen manifest whenever the dataset is unreachable (or `MTP_OFFLINE=1` is
set), so nothing on a compute node needs internet. The manifest rows were
extended with `avg_reveals` and `truth_table_length` for this; its exclusion
hash is unchanged (`71c7e184…2343c`). Verified by copying the bundle to an
empty directory and running with `MTP_OFFLINE=1`: 21/21 tests pass, the
teachers run on synthetic bank episodes through `bank_adapter.py`, and the
Stage-1 validation runs from the manifest. Rebuild after any code or data
change with `.venv/bin/python distilling_paper/stage2/circuit/build_hpc_bundle.py`.
