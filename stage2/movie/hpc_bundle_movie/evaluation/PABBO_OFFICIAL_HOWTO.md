# Running the official PABBO (xinyuzc/PABBO) on mt_puzzles

This documents how the **`PABBO (official, ICLR'25)`** row in [`result.md`](result.md)
was produced — by running the authors' published code, not our re-implementation.

> **License boundary.** PABBO is **AGPL-3.0** (strong copyleft). To avoid
> relicensing this project, the upstream code is **never vendored into this
> repo**. It is cloned and run in a *separate* directory + Python environment;
> only the resulting numbers (`evaluation/pabbo_official.json`) and this HOWTO are
> committed here. If you reproduce it, keep the clone outside this repo.

## Environment (one-time)

PABBO pins a CUDA/py3.9 stack incompatible with this project's `.venv`
(py3.14 / torch2.11). Build a separate CPU env:

```bash
cd ..                                   # sibling of multi_turn, OUTSIDE this repo
git clone https://github.com/xinyuzc/PABBO.git PABBO_upstream
python3.9 -m venv pabbo_env
pabbo_env/bin/pip install torch==2.2.2          # 2.3.0 has no py3.9/arm64 wheel
pabbo_env/bin/pip install gpytorch==1.11 botorch==0.10.0 "numpy<2" scipy \
    scikit-learn pandas omegaconf==2.3.0 hydra-core python-dotenv sobol_seq \
    flatten_dict tqdm matplotlib wandb datasets torchrl==0.3.1 tensordict==0.3.1
```

Two small **CPU-compatibility patches** to the clone (the code assumes ≥1 GPU and
torchrl 0.4.0, neither available here):

1. `train.py` — `n_gpus = torch.cuda.device_count()` → `max(1, …)`
   (0 GPUs made `query_pair_idx.tile(0,1)` empty, breaking the query-pair mask).
2. `policy_learning.py` — replace `torchrl.modules.MaskedCategorical` with a plain
   masked `torch.distributions.Categorical` (identical semantics; torchrl 0.4.0,
   their pin, has no py3.9/torch2.2 wheel).

## Train (CPU)

PABBO is built for multi-GPU training (8000 steps on 4×V100 in the paper). On CPU
that is impractical, so we train a **reduced, CPU-budget** model for `d_x=8`
(matching mt_puzzles' 8 attributes), on their synthetic GP function sampler:

```bash
cd PABBO_upstream
../pabbo_env/bin/python train.py --config-name=train \
  experiment.expid=PABBO_GP8D experiment.device=cpu experiment.wandb=false \
  data.name=GP8D data.d_x=8 \
  data.x_range='[[-1,1],[-1,1],[-1,1],[-1,1],[-1,1],[-1,1],[-1,1],[-1,1]]' \
  data.min_num_ctx=1 data.max_num_ctx=30 \
  train.num_query_points=40 train.num_prediction_points=40 train.n_random_pairs=40 \
  train.n_steps=1000 train.n_burnin=600 train.n_trajectories=6 train.max_T=15 \
  train.train_batch_size=16 train.ac_train_batch_size=8 \
  train.eval_freq=1000000000 hydra.run.dir=. hydra.output_subdir=null hydra.job.chdir=False
# -> results/PABBO/PABBO_GP8D/ckpt.tar
```

## Evaluate on mt_puzzles

`pabbo_official_eval.py` (in the clone — our adapter; not committed here because it
imports the AGPL model) drives the trained model through the *same* mt_puzzles
protocol as `evaluation/run_eval.py`:

- **query selection** — `forward(ctx, eval_pos=seen, acquire=True, t, T)` → the
  learned acquisition head scores all 190 seen-pairs → argmax pair.
- **ranking** — `forward(ctx, eval_pos=unseen, acquire=False)` → predicted utility
  `eval_f` (averaged over MC samples) → rank unseen (higher = better, matching
  PABBO's maximization `preference_cls_loss`).
- Items are min-max scaled to `[-1,1]` per episode (PABBO's training domain); the
  linear-utility ranking is invariant to that per-dim affine map.

```bash
../pabbo_env/bin/python pabbo_official_eval.py \
  --ckpt results/PABBO/PABBO_GP8D/ckpt.tar --users 100 \
  --out /ABS/PATH/multi_turn/evaluation/pabbo_official.json
```

Then `make_figures.py` auto-merges `evaluation/pabbo_official.json` as the
`PABBO (official, ICLR'25)` row.

## Honest caveat

The paper trains PABBO for 8000 steps on 4 GPUs; the local CPU run documented
above is **budget-limited** (reduced steps/batch/points), so its number reflects
an *undertrained* model, **not** PABBO's full capability — read the official row as
"the real PABBO architecture + acquisition, trained within a CPU budget." For a
fair quality comparison, train it on a GPU with [`pabbo_hpc/`](pabbo_hpc) (full
8000-step config) and re-run the eval adapter.
