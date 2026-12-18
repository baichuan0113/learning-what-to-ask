# Stage 2 — Movie Recommendation (MTP `movie_recommendation`): index

```text
stage2/movie/
├── README.md                     this index
├── stepbystep/                   plans — stage2_movie_recommendation_full_pipeline_plan.md (2026-09-12; decisions confirmed, implementation in progress, agent may sbatch)
├── data/movie_recommendation/    official_test_manifest.json — the frozen 1 000 official rows (Step 1 done)
├── official_test_manifest_movie.py   builder of that manifest (needs internet once; already run)
├── build_hpc_bundle_movie.py     builder of hpc_bundle_movie/ from the research repo — do NOT re-run (deletes and recreates the bundle)
└── hpc_bundle_movie/             Stage-1 code + results + docs (README.md inside); Stage-2 modules will be added here, mirroring stage2/circuit/hpc_bundle/
```

Stage-1 headline (τ = 0.1 Bradley–Terry user, 10 questions, 1 000 official episodes, top-1 of 40): ELBO+EIG 0.42, ELBO+Random 0.34,
ELBO+Uncertainty 0.42, Particle-Bayes+EIG ("oracle", 200k particles) 0.51 — `hpc_bundle_movie/docs/stage1_movie_summary.md`.
Circuit counterpart (finished): `stage2/circuit/README.md`. Project results log: `~/paper_distilliation/summary.md`.
