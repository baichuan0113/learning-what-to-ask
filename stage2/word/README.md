# Stage 1 / Stage 2 — Word Guess (MTP `word_guess`): index

```text
stage2/word/
├── README.md              this index
├── hpc_bundle_word/       THE self-contained, relocatable bundle (README.md inside): Stage-1 teachers, Stage-2 data pipeline,
│                          LoRA training, the frozen official-400 evaluator, collaborator job scripts, environment spec, tests, docs
└── scripts/               stage2_word_stage1_eval.sbatch — the Stage-1 teacher evaluation on the official 400 rows
```

Task: guess a hidden five-letter word in as few attempts as possible from green / yellow / grey letter feedback; the
benchmark rows come with their own vocabulary. Metrics: mean attempts (unsolved = 40) and Success@k, paired on the same rows.

Teachers (`hpc_bundle_word/stage1_word_guess/`): exact posterior over the consistent candidate set with EIG query selection
(Exact-Bayes+EIG), the sequential variational belief with EIG (ELBO+EIG) and with random guesses (ELBO+Random).
Students: Llama-3.1-8B-Instruct trained on action-only targets or on the v2 letter-level belief scratchpad
(`<feedback>` / `<check>` / `<candidates>` / `<attempt>`), evaluated under the official instruction verbatim.

Headline (official 400 rows): base 31.97 attempts → ELBO+EIG student 3.37 (Success@3 0.917), Exact-Bayes+EIG student 3.10;
teachers 2.29. Reports: `hpc_bundle_word/docs/`.

Entry point for running everything from scratch: `hpc_bundle_word/collab/README.md` (environment → job 1 → job 2).
