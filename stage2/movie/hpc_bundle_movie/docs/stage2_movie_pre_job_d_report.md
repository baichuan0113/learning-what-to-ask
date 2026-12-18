# Stage 2 Movie Recommendation — Pre-Job-D readiness report

Generated: 2026-09-13T03:14:44+00:00  
Overall status: **READY**

## Environment source

```text
execution root:        /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie
active bank:           /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/episode_bank_main  (bank_name=main, 4400 episodes, 4400 unique theta*)
bank manifest hash:    2fbd73ca081c5c61c5b93b3e5d5091599acc115f5bdcf4febc03fc09ad57315c
official manifest:     41c5a8172ae86ed3b3f1c02532ba38cc091b42f0e383924868f5dadf0ae6a17b (file) / 1a53575975cd21d9a65037a0478b86e1441b786bb998207c4bf3c24e563bd972 (manifest)
user model:            deterministic (paper protocol, D1); teacher tau 0.1 (D2); ELBO transform theta = 0.9*sigmoid(z) (10.1)
python:                3.11.16
```

## Teacher source files (Stage-1 code reused unchanged + Stage-2 adapter/environment)

| file | sha256 |
|---|---|
| `mtp_validation.py` | `dd3001df2722f2135adae0a7cfb7dfe36ac24235a5b59f6e6c063aa46e4c5f7f` |
| `constrained_elbo.py` | `f736af8dc2a000c98513a9c63299012844531a95b6eb4ba3283301a441cafbee` |
| `run_experiment.py` | `628747ed6207df0160bb23c5ee690d56334e6ad44101246d2d9c86757336f380` |
| `latent_pref/__init__.py` | `e8777576882091b73549c2838bc2ba2ccd53e0436459970db06565724b905870` |
| `latent_pref/active.py` | `8785548774ec9108da22a8cd2a6089203286f2391b07074cd56cf3628b7b02ab` |
| `latent_pref/variational.py` | `def08ad4ce63e8f19c6869c16f9a9bcf0a87cd5c019f335876f1b4388f0855a7` |
| `latent_pref/likelihoods.py` | `67970e446f83c14dd02def2aa4aece14a59b07b634e5163c482cc4d3e009d894` |
| `latent_pref/inference.py` | `670e4678017cf0d9248ac3f9bcbcb6abd118bf5697a7cca1ed5d25616912083e` |
| `teacher_adapter.py` | `d5b1da85e5ac1b4f47c8ea08e74aa576856c362d1c023864bdbeb3c01ea43b5a` |
| `movie_environment.py` | `bd8b61bbf2175cc3ec3a19156548347c0bb42a4235167f17d230b90de9d253a8` |
| `movie_task.py` | `3c27592b0f864dcc6d625eb06f4e3efc26f11732701f293c372678f3593df27c` |
| `particle_eig_diagnostics.py` | `eca2c7a4e4d2d7f4fc6523626dde8e384fbda7604ac3864669c879c013e988d0` |

## Stage-1 regression (official 1 000 rows)

| teacher | exact trajectories (BT, 5 turns) | required exact | 10-turn top-1 ours vs Stage-1 | ok |
|---|---:|---|---|---|
| ELBO+EIG | 1.00 | yes | 0.416 vs 0.416 | PASS |
| ELBO+Random | 1.00 | yes | 0.339 vs 0.339 | PASS |
| ELBO+Uncertainty | 1.00 | yes | 0.417 vs 0.417 | PASS |
| Particle-Bayes+EIG | 1.00 | yes | 0.512 vs 0.512 | PASS |

Stage-2 reference (deterministic user, official rows): ELBO+EIG Success@10 0.410; ELBO+Random Success@10 0.373; ELBO+Uncertainty Success@10 0.428; Particle-Bayes+EIG Success@10 0.562

## Master Trace results (movie_master_trace_v1)

| teacher | split | traces | Success@10 | norm rank | ref-EIG optimal | ref-EIG regret | wall s/episode | sha256 | QC |
|---|---|---:|---|---|---|---|---|---|---|
| ELBO+EIG | train | 3600 | 0.434 ± 0.008 | 0.063 ± 0.002 | 0.142 ± 0.002 | 0.055 ± 0.000 | 3.3 ± 0.0 | `6b0635dfb093dab6…` | PASS |
| ELBO+EIG | val | 400 | 0.415 ± 0.025 | 0.069 ± 0.006 | 0.149 ± 0.006 | 0.052 ± 0.001 | 3.1 ± 0.1 | `70e6651f9dc4776b…` | PASS |
| ELBO+EIG | synthetic_test | 400 | 0.472 ± 0.025 | 0.066 ± 0.007 | 0.142 ± 0.005 | 0.058 ± 0.001 | 3.3 ± 0.1 | `199f1f1cbf1bdfa4…` | PASS |
| ELBO+Random | train | 3600 | 0.385 ± 0.008 | 0.082 ± 0.002 | 0.005 ± 0.000 | 0.203 ± 0.001 | 3.0 ± 0.0 | `32e15f7f15aab45b…` | PASS |
| ELBO+Random | val | 400 | 0.398 ± 0.024 | 0.077 ± 0.006 | 0.005 ± 0.001 | 0.200 ± 0.002 | 2.9 ± 0.0 | `3a7b414592f821c9…` | PASS |
| ELBO+Random | synthetic_test | 400 | 0.420 ± 0.025 | 0.081 ± 0.007 | 0.006 ± 0.001 | 0.202 ± 0.002 | 3.0 ± 0.0 | `2d40e19f330bac2b…` | PASS |
| ELBO+Uncertainty | train | 3600 | 0.444 ± 0.008 | 0.060 ± 0.002 | 0.015 ± 0.001 | 0.122 ± 0.000 | 3.1 ± 0.0 | `9e66d19753c3cf9d…` | PASS |
| ELBO+Uncertainty | val | 400 | 0.470 ± 0.025 | 0.059 ± 0.005 | 0.020 ± 0.002 | 0.127 ± 0.002 | 3.0 ± 0.0 | `bae9b3ff539131a3…` | PASS |
| ELBO+Uncertainty | synthetic_test | 400 | 0.485 ± 0.025 | 0.049 ± 0.005 | 0.012 ± 0.002 | 0.123 ± 0.001 | 3.0 ± 0.0 | `a8694fb9fb741483…` | PASS |
| Particle-Bayes+EIG | train | 3600 | 0.546 ± 0.008 | 0.040 ± 0.001 | 0.841 ± 0.002 | 0.001 ± 0.000 | 53.9 ± 0.1 | `39c55e5c817b1abc…` | PASS |
| Particle-Bayes+EIG | val | 400 | 0.562 ± 0.025 | 0.034 ± 0.003 | 0.838 ± 0.006 | 0.001 ± 0.000 | 51.5 ± 0.4 | `69ade943cd8cd432…` | PASS |
| Particle-Bayes+EIG | synthetic_test | 400 | 0.562 ± 0.025 | 0.036 ± 0.004 | 0.838 ± 0.006 | 0.001 ± 0.000 | 51.5 ± 0.4 | `62ffa4a8756185f1…` | PASS |

Master Trace QC: **PASS** (43 checks). Ordering checks: elbo_eig_vs_random=PASS; particle_vs_elbo_eig=PASS; all_above_chance=PASS

## SFT datasets (movie_sft_v1)

| teacher | split | rows | question targets | final targets | chars mean / max | tokens mean / max (Llama-3.1) | over 4096 | sha256 | QC |
|---|---|---:|---:|---:|---|---|---:|---|---|
| ELBO+EIG | train | 3600 | 36000 | 3600 | 6872 / 7005 | 3574 / 3614 | 0 | `768e97e852a3010b…` | PASS |
| ELBO+EIG | val | 400 | 4000 | 400 | 6866 / 6963 | 3571 / 3600 | 0 | `10936aa3872f65b4…` | PASS |
| ELBO+Random | train | 3600 | 36000 | 3600 | 6871 / 7012 | 3574 / 3618 | 0 | `646d7032d1bfd033…` | PASS |
| ELBO+Random | val | 400 | 4000 | 400 | 6859 / 6971 | 3570 / 3610 | 0 | `9f4bc918b0b680db…` | PASS |
| ELBO+Uncertainty | train | 3600 | 36000 | 3600 | 6872 / 7019 | 3574 / 3624 | 0 | `d6e9c346ce19722e…` | PASS |
| ELBO+Uncertainty | val | 400 | 4000 | 400 | 6860 / 7049 | 3570 / 3606 | 0 | `2fdfdabd95ec4456…` | PASS |
| Particle-Bayes+EIG | train | 3600 | 36000 | 3600 | 6875 / 7049 | 3575 / 3621 | 0 | `9b34ff7d0603fa91…` | PASS |
| Particle-Bayes+EIG | val | 400 | 4000 | 400 | 6866 / 7029 | 3571 / 3608 | 0 | `d3df9c5a3de92795…` | PASS |

## Controlled checks
```text
bank validated (schema/exclusions):            PASS
bank matches official statistics:              PASS
Stage-1 regression PASS:                       PASS
Master Trace QC:                               PASS
teacher ordering sanity:                       PASS
SFT QC (format/fidelity/causality/leakage):    PASS
same episodes / prompt across teachers:        PASS
0 dialogues over max_seq_length 4096:          PASS
all tests passing:                             PASS
tests: 26 passed in 69.00s (0:01:08)
```

## Prompt template

- prompt-template sha256: `6a81e1a97d19e80c1c1db0b4f9027388ce75047e5905345d82fe9e858fefff68` (see `prompts/README.md`)
- `prompts/movie_recommendation_instruction.txt`: `2bd42f3dc6f8cc9d5da69aeb612fe4d64ebc2edf03c1f9609357e1715e49544b`
- `prompts/movie_recommendation_last_turn_prompt.txt`: `dc7f3aa8ab607bca9bb6d9c68e8528ea3585086f1747e25f9fbcb1fb0577f1bb`

## Scope guard

No student training started, no student evaluated on the official rows, official manifest unmodified (file sha256 `41c5a8172ae86ed3b3f1c02532ba38cc091b42f0e383924868f5dadf0ae6a17b`); teacher reference runs on the official rows are not training. One rollout replicate (s = 0). The CPU-only job carries --gres=gpu:1 with CUDA_VISIBLE_DEVICES emptied (CUDA_VISIBLE_DEVICES='').

## Job-D-ready paths
```text
ELBO+EIG train:                  /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/sft/movie_sft_v1/elbo_eig/train.jsonl
ELBO+EIG val:                    /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/sft/movie_sft_v1/elbo_eig/val.jsonl
ELBO+Random train:               /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/sft/movie_sft_v1/elbo_random/train.jsonl
ELBO+Random val:                 /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/sft/movie_sft_v1/elbo_random/val.jsonl
ELBO+Uncertainty train:          /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/sft/movie_sft_v1/elbo_unc/train.jsonl
ELBO+Uncertainty val:            /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/sft/movie_sft_v1/elbo_unc/val.jsonl
Particle-Bayes+EIG train:        /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/sft/movie_sft_v1/particle_bayes_eig/train.jsonl
Particle-Bayes+EIG val:          /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/sft/movie_sft_v1/particle_bayes_eig/val.jsonl
prompt-template hash:            6a81e1a97d19e80c1c1db0b4f9027388ce75047e5905345d82fe9e858fefff68
frozen manifest:                 /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/frozen/movie_pre_job_d_v1_manifest.json
```
