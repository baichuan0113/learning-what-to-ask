# Evaluation: comparison against published baselines

This folder scopes a head-to-head comparison of **our latent-preference
inference engine** (iterative `latent_pref/` and amortized `neural/`) against
models drawn from well-reputed literature, all run on the **same** benchmark our
[`test/`](../test) harness already uses: `arianhosseini/mt_puzzles`, config
`movie_recommendation` (1000 users, hidden linear utility over 8 attributes,
20 seen / 40 unseen movies).

The headline opportunity: the mt_puzzles paper **itself** evaluates frontier
LLMs (Gemini 2.5 Pro, Claude 3.5 Sonnet, GPT-4o) on this task and reports
"significant headroom." That gives us a *published, third-party baseline on the
exact dataset and metric* to measure our model against — and a lightweight
Bayesian elicitation engine matching or beating multi-billion-parameter LLMs at
a fraction of the cost/latency is the story this evaluation is built to tell.

Documents:

| file | what it is |
|---|---|
| [`BASELINES.md`](BASELINES.md) | the catalog — candidate models/LLMs from the literature, grouped by family, with citations, how each maps onto mt_puzzles, and why it's a fair comparison |
| [`PLAN.md`](PLAN.md) | the evaluation protocol — shared harness, metrics, experiment grid, pre-registered hypotheses, cost accounting, milestones |
| [`result.md`](result.md) | **results** of the first run — ours vs official PABBO / PEBOL / Logistic MAP / Mean-of-liked on 100 mt_puzzles users, with charts, tables, and honest caveats |
| [`PABBO_OFFICIAL_HOWTO.md`](PABBO_OFFICIAL_HOWTO.md) | how the **official** PABBO ([xinyuzc/PABBO](https://github.com/xinyuzc/PABBO), AGPL-3.0) was cloned, CPU-patched, trained, and evaluated in an isolated env — its code kept out of this repo |
| [`pabbo_hpc/`](pabbo_hpc) | self-contained bundle to **train the official PABBO on an HPC GPU** (SLURM script, requirements, eval adapter, step-by-step instructions) |

## Implemented & run

A first head-to-head (no-API tier: Families B / C / E) is implemented and run.
Reproduce:

```bash
source .venv/bin/activate
PYTHONPATH="$PWD:$PWD/evaluation" python evaluation/run_eval.py --users 100   # -> results.json
PYTHONPATH="$PWD:$PWD/evaluation" python evaluation/make_figures.py  # -> figs/*.png
```

Code (all documented at module level): `harness.py` (episodes + user sim +
metrics + dialogue loop), `competitors.py` (the four in-harness models),
`run_eval.py`, `make_figures.py`.
Headline: **ours 0.904 NDCG@10, median 4 turns to target** — best quality and by
far the best sample efficiency. Full analysis in [`result.md`](result.md).

The **official PABBO** (authors' published code) is run separately in an isolated
env; on a CPU training budget it is undertrained and ranks near the floor (0.614)
— a training-budget artifact, not a method comparison. Train it properly on a GPU
via [`pabbo_hpc/`](pabbo_hpc); see [`PABBO_OFFICIAL_HOWTO.md`](PABBO_OFFICIAL_HOWTO.md).
Its AGPL-3.0 source is **not** committed here; only its `pabbo_official.json`
results and the HPC bundle are.

The frontier-LLM head-to-head (Family A) remains a follow-up — it needs API
budget (see [`PLAN.md`](PLAN.md) §7).
