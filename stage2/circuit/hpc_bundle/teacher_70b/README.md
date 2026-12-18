# Strong 70B teacher → 8B distillation (Stage 2, Circuit Decoding)

Everything for the strong-teacher baseline lives in this folder (also reachable as
`stage2/circuit/strong_teacher_70b` → symlink). Plan followed step by step:
`stage2/circuit/stepbystep/stage2_circuit_llama31_70b_instruct_teacher_to_8b_full_pipeline_plan.md`.

```text
Llama-3.1-70B-Instruct teacher  →  matched synthetic trajectories (same frozen episode_bank_main train/val rows
as ELBO+EIG)  →  Action-only SFT  →  Llama-3.1-8B-Instruct LoRA (exact D1 recipe)  →  official-300 evaluation
(Base / 8B←ELBO+EIG / 8B←70B under ONE frozen evaluator)
```

## Layout

| What | Where |
|---|---|
| teacher config (model, revision, decoding, engine) | `configs/llama31_70b_instruct_teacher.yaml` |
| rollout (vLLM, TP=4, turn-wise batching, structured outputs, resume/shards) | `generate_70b_master_traces.py`, `teacher_backends.py`, `structured_decoding.py` |
| QC / reports / SFT compile / SFT QC / freeze | `validate_70b_master_traces.py`, `report_70b_teacher.py`, `compile_70b_sft.py`, `validate_70b_sft.py`, `freeze_70b_sft.py` |
| E70 preflight, final summary | `preflight_e70.py`, `write_70b_summary.py` |
| unit tests (CPU, mock teacher; plan sec 37) | `tests/` — `python -m pytest teacher_70b/tests -q` from `hpc_bundle/` |
| Slurm scripts T70 / S70 / E70 | `scripts/*.sbatch` (symlinked from `~/paper_distilliation/scripts/`) |
| submission with dependencies + job-id manifest | `submit_pipeline.sh`, `run_manifest.json` |
| reports | `docs/` (smoke report, teacher data report, training preflight, final summary) |
| Slurm / download logs | `logs/` |
| 8B student training config (D1 recipe) | `../training/configs/llama3_70b_teacher_to_llama31_8b_seed0.yaml` |
| 3-condition evaluation config | `../evaluation/configs/official300_base_elboeig_70bdistill.yaml` |
| 70B Master Traces | `../data/circuit_decoding/master_traces_70b/{train,val}/llama31_70b_instruct.jsonl` (+ `parts/`, `smoke/`, `reports/`) |
| 70B Action-only SFT | `../data/circuit_decoding/sft/circuit_sft_70b_v1/llama31_70b_instruct/` |
| frozen manifest / hashes | `../data/circuit_decoding/frozen/circuit_70b_teacher_sft_v1_{manifest.json,sha256.txt}` |
| distilled 8B student | `../outputs/stage2_circuit/llama31_70b_instruct_teacher_llama31_8b_lora_seed0/` |
| official-300 evaluation (3 conditions) | `../outputs/stage2_circuit/eval_official300_base_elboeig_70bdistill_seed0/` |

## Jobs

| Job | Resources | Does |
|---|---|---|
| T70 `scripts/stage2_circuit_70b_teacher_data.sbatch` | batch, 4 × A100-80GB, 32 CPU, 256 GB, 4 h, resumable (short QOS caps a user at 2 GPUs / 1 job) | tests → smoke benchmark → train+val rollout → QC → report → SFT → SFT QC → freeze → S70 preflight |
| S70 `scripts/stage2_circuit_train_70b_distilled_8b.sbatch` | short, 2 × A100, 4 h | verify frozen 70B SFT + recipe identity → D1 launcher (torchrun) → freeze adapter → training report |
| E70 `scripts/stage2_circuit_eval_70b_distilled_official300.sbatch` | short, 2 × A100, 4 h, resumable per episode | preflight → smoke → Base / ELBO+EIG / 70B-distilled on official-300 → paired stats → report → summary |

`bash teacher_70b/submit_pipeline.sh` submits T70 → S70 → E70 with `afterok` dependencies and appends the job ids to
`run_manifest.json`. A timed-out T70 is resumed by re-submitting the same script (completed waves are kept).
Cluster facts checked on 2026-09-10: `short` = 2 nodes, 4 h, QOS `shortqos` MaxTRESPerUser gres/gpu=2, cpu=32, mem=256G,
MaxJobsPerUser=1; `batch` = 18 nodes, 2 days, QOS normal (no per-user GPU cap; 4-GPU jobs accepted).

## Environment / checkpoint notes

* 70B inference reuses `mtp_circuit_train` (vLLM 0.11.0, torch 2.8.0+cu128, xgrammar) read-only; nothing was
  installed into it. A separate clone (`mtp_circuit_70b_teacher`) was started but aborted on the home-directory
  quota; it is unused.
* `meta-llama/Llama-3.1-70B-Instruct` @ `1605565b47bb9346c5515c34102e054115b4f98b` (safetensors only, ~141 GB) is
  stored on `$SCRATCH/hf_cache/hub/` and symlinked into `~/.cache/huggingface/hub/` because the home quota was hit.
  Scratch is purged after 60 days: the frozen traces / SFT / adapter (all in home) do not depend on it, but a re-run
  of T70 would need the checkpoint downloaded again.

## Protocol decisions (documented, no silent change)

* Teacher checkpoint exactly as requested; plan section 3 calls it a "base pretrained checkpoint" but it is the
  instruction-tuned release (verified from the HF repo card / chat template); no substitution was made.
* Constrained decoding: query turns constrained to the remaining legal `<query>…</query>` strings, final turn to
  `<guess>` + 24 bits; greedy under the mask = highest-scoring legal completion token by token. The constraint only
  uses the public action grammar. **Enforcement is our own exact token-trie / bit-automaton logits processor**
  (`legal_logits_processor.py`, `engine.constraint_engine: trie_logits_processor`) because vLLM's xgrammar
  structured-output backend was found to be over-permissive for these literal-choice grammars (see run log).
  Fallback (`none`) exists and goes through the frozen strict parser + invalid/repeat policy, but was not needed.
* The existing evaluator was generalised to N conditions (`evaluation/model_loader.py`,
  `evaluation/evaluate_official_circuit.py`, new `compare_multi_conditions.py` / `report_multi_evaluation.py`);
  the frozen two-condition config/tests still pass unchanged. Because the evaluator hash changed, Base and the
  ELBO+EIG student are re-evaluated together with the 70B-distilled student under one frozen configuration
  (plan section 28), which also gives a reproducibility check against Slurm 516651.

## Run log

* **T70 #1 = Slurm 519293** (batch, bcm-dgxa100-0007, 4 × A100, 20 min): smoke PASS (model load 242 s; 3134 / 8118 ep/h at
  wave 8 / 24; est. 0.47 h), train 3397 rows in 9.3 min (~22 000 ep/h, wave 256), val 435 rows in 1.3 min. Master Trace QC
  **FAIL on exactly one episode** (`circuit_syn_03026984`, train row 2698, wave 10 = rows 2560-2816): at turn 12 the teacher
  emitted `<query>B(1,1,1)</query>` although that string was excluded from the constrained choice list (asked at turn 5), i.e.
  the xgrammar mask was not enforced for 1 of 61 146 constrained generations. Under the frozen policy the repeat consumed the
  turn, leaving 17 distinct queries, which the QC (plan sec 18) rejects. Handling: no retry inside the generator (plan sec 10);
  the part file of that wave was set aside as `parts/train/part_002560_002816.jsonl.superseded_519293` and the wave is
  regenerated under the identical teacher/decoding config by a resumed T70 (plan sec 35). Greedy decoding under vLLM is not
  perfectly batch-invariant (smoke: 17/24 identical trajectories between wave sizes 8 and 24), so other episodes of that wave
  may also change; all of them are valid samples of the same deterministic policy. Preliminary teacher metrics from #1:
  Success@18 0.001, Bit Acc 0.686, EIG-optimal 0.30, mean regret 0.34, exact posterior identified@18 0.44 (train).
* **T70 #2 = Slurm 519540** (batch, resume): regenerates wave 10 only, then QC → report → SFT → SFT QC → freeze → S70
  preflight; S70 = 519541, E70 = 519542 chained with `afterok`.
* **Root cause (CPU reproduction, xgrammar + Llama-3.1 tokenizer):** for the 13-string choice grammar of that state the
  xgrammar token mask allows `1` after `<query>B(1,1,` although only `B(1,1,0)` is in the list, i.e. the mask is
  over-permissive and `<query>B(1,1,1)</query>` is accepted (the matcher does not even terminate). An over-permissive mask
  can only alter outputs that end up illegal (every legal masked-greedy output equals the exact constrained greedy), so
  the deterministic violators cannot be fixed by re-running and the rest of the traces are unaffected in principle.
  Fix: exact constraint implemented as a vLLM v1 logits processor (`legal_logits_processor.py`, unit-tested on CPU:
  the adversarial B(1,1,1) case now yields `B(1,1,0)`, random constrained decodes always land in the legal set, the
  final guess is always 24 bits). The xgrammar-era traces, parts, smoke report and run metadata were moved to
  `data/circuit_decoding/master_traces_70b/superseded_xgrammar_519293_519540/` (kept for the record, not used).
* **T70 #3**: full rollout with the exact constraint (smoke → train → val → QC → SFT → freeze), then S70 → E70.
