"""Assemble the self-contained HPC bundle for the Movie Recommendation task.

    .venv/bin/python distilling_paper/stage2/movie/build_hpc_bundle_movie.py

Writes distilling_paper/stage2/movie/hpc_bundle_movie/ with everything needed
to work on Stage 2 for movie recommendation on a cluster: the Stage-1 method
code, its results and logs, the frozen official test set (offline), and every
related document.  Layout (flat where the imports need it):

  latent_pref/                     the inference package (ELBO, EIG, likelihoods, ...)
  run_experiment.py                the Stage-1 harness (test/run_experiment.py: episodes,
                                   simulated user, metrics, EIG query selection)
  constrained_elbo.py              tau-aware range-constrained ELBO (the teacher's posterior)
  mtp_validation.py                Stage-1 validation entry point: ELBO+EIG, ELBO+Random,
                                   ELBO+Uncertainty, discrete-Bayes+EIG particle oracle
  official_test_manifest_movie.py  freezes the 1,000 official rows (needs internet once)
  data/movie_recommendation/official_test_manifest.json   the frozen rows (used offline)
  results/                         Stage-1 result JSONs (10-turn, 5-turn, ablation stages) + logs
  docs/                            Stage-1 report, research plan, earlier experiment docs,
                                   training/baseline notes, and the circuit Stage-2
                                   plan/summary/pre-Job-D plan as the template to follow
  earlier_experiment/              the June 150-user experiment (results, figure code, figures)
  evaluation/                      the baseline-comparison round (reference only)
  README.md, requirements.txt
"""

from __future__ import annotations

import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
S21 = os.path.join(REPO, "distilling_paper", "section2.1")
S2C = os.path.join(REPO, "distilling_paper", "stage2", "circuit")
BUNDLE = os.path.join(HERE, "hpc_bundle_movie")

CODE = [(os.path.join(REPO, "test", "run_experiment.py"), "run_experiment.py"),
        (os.path.join(S21, "mtp_validation.py"), "mtp_validation.py"),
        (os.path.join(S21, "constrained_elbo.py"), "constrained_elbo.py"),
        (os.path.join(HERE, "official_test_manifest_movie.py"), "official_test_manifest_movie.py")]
RESULTS = ["results_mtp.json", "results_mtp_constrained.json", "results_mtp_tau.json",
           "results_mtp_tau_5turns.json", "mtp_run.log", "mtp_constrained_run.log",
           "mtp_tau_run.log", "mtp_tau_5turns_run.log"]
DOCS = [(os.path.join(S21, "summary.md"), "docs/stage1_movie_summary.md"),
        (os.path.join(S21, "elbo_distillation_research_plan_1.2.tex"), "docs/elbo_distillation_research_plan_1.2.tex"),
        (os.path.join(REPO, "test", "EXPERIMENT.md"), "docs/earlier_experiment_EXPERIMENT.md"),
        (os.path.join(REPO, "test", "results.md"), "docs/earlier_experiment_results.md"),
        (os.path.join(REPO, "training.md"), "docs/training.md"),
        (os.path.join(REPO, "baselines_total.md"), "docs/baselines_total.md"),
        (os.path.join(S2C, "circuit_stage2_synthetic_environment_bank_plan.md"), "docs/template_stage2_circuit_plan.md"),
        (os.path.join(S2C, "stage2_environment_bank_summary.md"), "docs/template_stage2_circuit_environment_bank_summary.md"),
        (os.path.join(S2C, "hpc_bundle", "docs", "stage2_circuit_pre_job_d_agent_plan.md"),
         "docs/template_stage2_circuit_pre_job_d_agent_plan.md")]
EARLIER = ["results.json", "make_figures.py", "explore_dataset.py"]
EVAL_SKIP = {"__pycache__", ".DS_Store", "pabbo_hpc", "pabbo_official.json.cpu_bak"}

README = """# Movie Recommendation — self-contained HPC bundle

Everything for the Stage-2 work on the MTP movie-recommendation task, in one
directory: the Stage-1 method code, its results, the frozen official test set,
and the related documents.  No file outside this directory is referenced and
nothing needs internet (the official rows are read from
`data/movie_recommendation/official_test_manifest.json`; set `MTP_OFFLINE=1`
to force that on compute nodes).

## The Stage-1 method (see docs/stage1_movie_summary.md)

Hidden state theta* = 8-dim linear preference weights on the grid {0.0,...,0.9}^8;
20 seen movies are queried pairwise (10 questions in the benchmark, 5 in the
ablation), the recommendation is scored on 40 unseen movies (top-1 accuracy).
Teacher = tau-aware range-constrained mean-field Gaussian ELBO + EIG
(`constrained_elbo.py`, run through `mtp_validation.py --tau-aware`);
baselines = same posterior with random / uncertainty query selection; oracle =
discrete Bayes + EIG over 200k grid particles.  Headline (10 turns, 1,000
episodes): ELBO+EIG 0.42, Random 0.34, Uncertainty 0.42, oracle 0.51.

## Contents

| path | role |
|---|---|
| `latent_pref/` | inference package: `MeanFieldGaussian`, `LatentPreferenceModel`, likelihoods, EIG (`active.py`); the text modules (embeddings/generation/user_simulator/system) need `transformers` and are optional |
| `run_experiment.py` | Stage-1 harness: episode tensors, simulated user (tau = 0.1), metrics, EIG query selection |
| `constrained_elbo.py` | the teacher posterior: theta = 0.9*sigmoid(z), sequential ELBO, tau-aware likelihood |
| `mtp_validation.py` | entry point for the four models; `--tau-aware --turns 10|5`; records every interaction |
| `official_test_manifest_movie.py` | freezes the 1,000 official rows with hashes (already done: see data/) |
| `data/movie_recommendation/official_test_manifest.json` | the frozen rows: preference vectors, movie names, attribute scores, attribute names |
| `results/` | `results_mtp_tau.json` (10-turn headline), `results_mtp_tau_5turns.json` (5-turn, with interactions), `results_mtp.json` (original N(0,I) ELBO + the oracle rows), `results_mtp_constrained.json` (range-constrained, tau=1), run logs |
| `docs/` | Stage-1 report, research plan (LaTeX), earlier-experiment docs, training/baseline notes, and the circuit Stage-2 plan, summary and pre-Job-D plan as the template for the movie Stage 2 |
| `earlier_experiment/` | the June 150-user experiment (results JSON, figure code, figures) |
| `evaluation/` | the baseline-comparison round (GBS oracle, competitors, PABBO); reference only, its scripts are not wired into this bundle |

## Dependencies

numpy, torch (CPU is enough), and optionally datasets (re-download), matplotlib
(figures), transformers (only for the text-embedding path of `latent_pref`).

## Entry point of the Stage-1 method

    python mtp_validation.py --tau-aware --turns 10 --workers 8 --out results_mtp_tau.json

reproduces `results/results_mtp_tau.json` for the three ELBO rows (the oracle
rows come from `results_mtp.json`; add `oracle` to `--models` to re-run it,
about an hour on 8 cores).
"""

REQUIREMENTS = """numpy>=2.0
torch>=2.2          # CPU only is sufficient
datasets>=3.0       # optional: only to re-download the official rows; the frozen manifest is shipped
matplotlib>=3.8     # optional: figures
transformers>=4.40  # optional: only for latent_pref's text-embedding / generation modules
"""


def copy(src: str, rel: str) -> None:
    dst = os.path.join(BUNDLE, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def copy_tree(src_dir: str, rel_dir: str, skip=frozenset()) -> None:
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in dirs if d not in skip]
        for f in files:
            if f in skip or f.endswith(".pyc"):
                continue
            src = os.path.join(root, f)
            copy(src, os.path.join(rel_dir, os.path.relpath(src, src_dir)))


def main():
    if os.path.exists(BUNDLE):
        shutil.rmtree(BUNDLE)
    os.makedirs(BUNDLE)
    copy_tree(os.path.join(REPO, "latent_pref"), "latent_pref", skip={"__pycache__"})
    for src, rel in CODE:
        copy(src, rel)
    manifest = os.path.join(HERE, "data", "movie_recommendation", "official_test_manifest.json")
    if not os.path.exists(manifest):
        raise FileNotFoundError("run official_test_manifest_movie.py first (needs internet once)")
    copy(manifest, "data/movie_recommendation/official_test_manifest.json")
    for f in RESULTS:
        copy(os.path.join(S21, f), os.path.join("results", f))
    for src, rel in DOCS:
        if os.path.exists(src):
            copy(src, rel)
        else:
            print(f"  (skipped missing doc {src})")
    for f in EARLIER:
        copy(os.path.join(REPO, "test", f), os.path.join("earlier_experiment", f))
    copy_tree(os.path.join(REPO, "test", "figs"), "earlier_experiment/figs")
    copy_tree(os.path.join(REPO, "evaluation"), "evaluation", skip=EVAL_SKIP)
    with open(os.path.join(BUNDLE, "README.md"), "w") as f:
        f.write(README)
    with open(os.path.join(BUNDLE, "requirements.txt"), "w") as f:
        f.write(REQUIREMENTS)
    n = sum(len(fs) for _, _, fs in os.walk(BUNDLE))
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(BUNDLE) for f in fs)
    print(f"bundle -> {BUNDLE}: {n} files, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
