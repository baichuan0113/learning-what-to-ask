# Stage-3 frozen subsets

Generated 2026-09-16T01:03:28-0500 on slogin-01; seed 0; n 1800 per task

## circuit

- source `/path/to/REPO_ROOT/stage2/circuit/hpc_bundle/data/circuit_decoding/sft/circuit_sft_v1/elbo_eig/train.jsonl` (sha256 80bc20c2d7088ac4…, 3397 rows, frozen-list entry verified)
- rule: distinct truth tables first, proportional per inventory (largest remainder), seeded group shuffle
- subset `/path/to/REPO_ROOT/stage3/data/subsets/circuit_1800_seed0.jsonl` (sha256 774f5eb9bb8289b1…, 1800 rows)
- groups: {"1/5/2": 832, "3/3/0": 128, "3/3/1": 840}
- notes: {"selected": 1800, "distinct_tables_in_subset": 1794, "duplicate_table_rows": 6}
  - inventory 1/5/2: {"train_rows": 1570, "distinct_tables": 944, "allocated": 832, "distinct_tables_used": 832, "second_episodes_of_a_used_table": 0}
  - inventory 3/3/0: {"train_rows": 242, "distinct_tables": 122, "allocated": 128, "distinct_tables_used": 122, "second_episodes_of_a_used_table": 6}
  - inventory 3/3/1: {"train_rows": 1585, "distinct_tables": 1038, "allocated": 840, "distinct_tables_used": 840, "second_episodes_of_a_used_table": 0}

## movie

- source `/path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/data/movie_recommendation/sft/movie_sft_v2/elbo_eig/train.jsonl` (sha256 4bfd29f6143640b8…, 3600 rows, frozen-list entry verified)
- rule: 10 rows of every group (per-group seeded permutation)
- subset `/path/to/REPO_ROOT/stage3/data/subsets/movie_1800_seed0.jsonl` (sha256 15cd2cc91545180a…, 1800 rows)
- groups: {"n_groups": 180, "per_group": [10]}
- notes: {"selected": 1800, "groups_covered": 180}

## word

- source `/path/to/REPO_ROOT/stage2/word/hpc_bundle_word/data/word_guess_stage2/sft/word_sft_v2/elbo_eig/train.jsonl` (sha256 8f5b404f1c57660b…, 3600 rows, frozen-list entry verified)
- rule: 20 rows of every group (per-group seeded permutation)
- subset `/path/to/REPO_ROOT/stage3/data/subsets/word_1800_seed0.jsonl` (sha256 b4d3ad41c1dac6b4…, 1800 rows)
- groups: {"n_groups": 90, "per_group": [20]}
- notes: {"selected": 1800, "groups_covered": 90}
