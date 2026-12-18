# Job M-D preflight report — movie_elbo_eig_v2_llama31_8b_lora_seed0

Generated: 2026-09-14T02:50:14+00:00 on slogin-01 (python /path/to/conda/envs/mtp_circuit_train/bin/python)

```text
Frozen input hashes:                                             PASS   33 files verified
Frozen list covers train/val files:                              PASS   train.jsonl, val.jsonl listed
Dataset paths exist:                                             PASS   data/movie_recommendation/sft/movie_sft_v2/elbo_eig/train.jsonl, data/movie_recommendation/sft/movie_sft_v2/elbo_eig/val.jsonl
Config uses the configured teacher only:                         PASS   teacher=elbo_eig
inventory_rebalancing is false:                                  PASS   False
packing is false:                                                PASS   False
training seed = 0:                                               PASS   seed=0 data_seed=0
Train rows:                                                      PASS   3600 (expected 3600)
Val rows:                                                        PASS   400 (expected 400)
Rows are teacher/split-consistent:                               PASS   24 messages per dialogue
SFT rows carry the movie_sft_v2 schema (protocol v2):            PASS   movie_sft_v2
Prompt template hash consistent:                                 PASS   rows=['d2e2469071e477e5...'] frozen=d2e2469071e477e5... live prompts/=d2e2469071e477e5...
Config differs from the ELBO+EIG anchor only in the allowed keys: PASS   diff=['experiment_name', 'frozen_manifest', 'frozen_sha256', 'max_seq_length', 'output_dir', 'post_training', 'protocol', 'train_file', 'val_file'] allowed=['expected_train_rows', 'expected_val_rows', 'experiment_name', 'frozen_manifest', 'frozen_sha256', 'max_seq_length', 'output_dir', 'post_training', 'protocol', 'teacher', 'train_file', 'val_file'] anchor=training/configs/elbo_eig_llama31_8b_lora_seed0.yaml
max_seq_length = 6144 (D8 / v2 D6, protocol v2):                 PASS   6144
Global batch = 16 dialogues/update:                              PASS   2 GPUs x 2 x 4 = 16
Recipe constants:                                                PASS   LoRA r32/a64/d0.05 on q,k,v,o,gate,up,down; 3 epochs; lr 2e-4 cosine; warmup 0.03; wd 0.01; grad-norm 1; bf16; ckpt; best by eval_loss
Model checkpoint locally accessible:                             PASS   meta-llama/Llama-3.1-8B-Instruct: 4 safetensors shards cached
Tokenizer:                                                       PASS   PreTrainedTokenizerFast, vocab 128256, pad=<|finetune_right_pad_id|> (id 128004), eos=<|eot_id|> (id 128009)
Sequence-length scan:                                            PASS   train min/mean/p50/p90/p95/p99/max = 4590/4652.2/4652/4679/4686/4696/4709; val max = 4686
Chosen max_seq_length:                                           PASS   6144
Examples truncated:                                              PASS   0 of 4000 over 6144
Assistant-only masking:                                          PASS   any_supervised=True, supervised_spans_equal_assistant_messages=True, no_system_tokens_supervised=True, no_user_tokens_supervised=True, assistant_question_content_supervised=True, assistant_final_recommendation_supervised=True, no_environment_answer_supervised=True, no_user_message_text_supervised=True, header_not_supervised=True
LoRA target modules validated:                                   PASS   {'q_proj': 32, 'k_proj': 32, 'v_proj': 32, 'o_proj': 32, 'gate_proj': 32, 'up_proj': 32, 'down_proj': 32} (layers=32)
Training config saved:                                           PASS   training/configs/elbo_eig_v2_llama31_8b_lora_seed0.yaml
Slurm script saved (symlink in ~/paper_distilliation/scripts):   PASS   /path/to/REPO_ROOT/scripts/stage2_movie_train_elbo_eig_v2_llama31_8b.sbatch -> /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/scripts/stage2_movie_train_elbo_eig_v2_llama31_8b.sbatch
Slurm script requests 2 GPUs and the batch partition:            PASS   --gres=gpu:2, --partition=batch, torchrun --nproc_per_node=2
Slurm script trains this config:                                 PASS   elbo_eig_v2_llama31_8b_lora_seed0.yaml
Slurm script has no official evaluation:                         PASS   no official-test references
Output directory is unique (no completed run):                   PASS   /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_eig_v2_llama31_8b_lora_seed0
Training packages import:                                        PASS   torch 2.8.0+cu128 (cuda 12.8), transformers 4.57.1, peft 0.17.1, accelerate 1.10.1

Mean sequence length:      4652.2
P99 sequence length:       4696
Max sequence length:       4709
Chosen max_seq_length:     6144
Supervised train tokens:   4,150,580 (1153/dialogue)
```

## Decoded supervised spans (first examples)

- `main_s0000_u00` (4625 tokens, 1134 supervised): `<belief>0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45</belief>
<question>Would you prefer watching The Hidden Voyage over The Marble Oracle?</question><|eot_id|>` | `<belief>0.48, 0.42, 0.45, 0.44, 0.44, 0.45, 0.59, 0.32</belief>
<question>Would you prefer watching The Clockwork Covenant over The Copper Tempest?</question><|eot_id|>` | `<belief>0.54, 0.36, 0.41, 0.41, 0.40, 0.61, 0.60, 0.32</belief>
<question>Would you prefer watching The Broken Oracle over The Copper Symphony?</question><|eot_id|>` … `<belief>0.33, 0.32, 0.48, 0.65, 0.20, 0.67, 0.51, 0.49</belief>
<scores>Shadows of the Hidden Valley: 3.90; The Iron Wolf's Lament: 3.97; Beneath the Midnight Rain: 3.84; The Scarlet Harbor: 3.64; A Song of Rain and Time: 3.95; The Sapphire Archive: 3.82; The Ivory Pilgrim: 4.13; A Song of Time and Smoke: 3.88; A Song of Iron and Silence: 3.67; The Obsidian Tempest: 3.76; The Shattered Warrior: 3.61; The Hollow Owl's Oath: 4.09; A Song of Stone and Despair: 3.94; The Velvet Heron's Fall: 3.55; The Scarlet Fox's Oath: 3.92; The Velvet Oracle: 3.76; Beneath the Iron Dawn: 4.11; A Song of Fate and Wind: 4.18; Beneath the Crimson Sky: 3.87; The Gilded Fortress: 4.15; The Hidden Orchard: 4.16; Beneath the Quiet Stars: 3.79; Shadows of the Sapphire Road: 3.69; Whispers of the Burning Rain: 3.69; The Sapphire Oracle: 3.81; A Song of Iron and Ghosts: 3.87; The Midnight Serpent's Vow: 4.05; A Song of Salt and Dusk: 3.81; The Quiet Serpent's Dream: 3.88; A Dance with Hope: 3.74; Echoes in the Observatory: 3.86; The Silver Meridian: 3.77; Shadows of the Last Cellar: 3.86; Whispers of the Forgotten Comet: 3.72; The Paper Legend: 3.64; Beneath the Golden Comet: 3.42; The Wandering Horizon: 3.83; The Copper Parade: 4.16; Beneath the Violet Frost: 3.69; The Wandering Raven's Kiss: 3.82</scores>
<recommend>A Song of Fate and Wind</recommend><|eot_id|>`
- `main_s0000_u01` (4629 tokens, 1138 supervised): `<belief>0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45</belief>
<question>Would you prefer watching The Hidden Voyage over The Marble Oracle?</question><|eot_id|>` | `<belief>0.43, 0.47, 0.45, 0.44, 0.45, 0.45, 0.32, 0.57</belief>
<question>Would you prefer watching The Hidden Voyage over The Clockwork Covenant?</question><|eot_id|>` | `<belief>0.39, 0.50, 0.45, 0.45, 0.45, 0.36, 0.33, 0.63</belief>
<question>Would you prefer watching The Clockwork Covenant over A Song of Iron and Fate?</question><|eot_id|>` … `<belief>0.36, 0.65, 0.46, 0.39, 0.68, 0.39, 0.23, 0.63</belief>
<scores>Shadows of the Hidden Valley: 4.33; The Iron Wolf's Lament: 3.91; Beneath the Midnight Rain: 4.11; The Scarlet Harbor: 4.30; A Song of Rain and Time: 4.19; The Sapphire Archive: 3.68; The Ivory Pilgrim: 3.57; A Song of Time and Smoke: 4.25; A Song of Iron and Silence: 4.11; The Obsidian Tempest: 3.79; The Shattered Warrior: 3.88; The Hollow Owl's Oath: 4.22; A Song of Stone and Despair: 3.68; The Velvet Heron's Fall: 4.11; The Scarlet Fox's Oath: 3.84; The Velvet Oracle: 3.96; Beneath the Iron Dawn: 4.27; A Song of Fate and Wind: 4.38; Beneath the Crimson Sky: 4.02; The Gilded Fortress: 4.03; The Hidden Orchard: 4.03; Beneath the Quiet Stars: 3.96; Shadows of the Sapphire Road: 4.09; Whispers of the Burning Rain: 4.35; The Sapphire Oracle: 4.31; A Song of Iron and Ghosts: 3.76; The Midnight Serpent's Vow: 4.19; A Song of Salt and Dusk: 3.74; The Quiet Serpent's Dream: 4.14; A Dance with Hope: 3.86; Echoes in the Observatory: 4.24; The Silver Meridian: 4.44; Shadows of the Last Cellar: 4.08; Whispers of the Forgotten Comet: 4.07; The Paper Legend: 3.66; Beneath the Golden Comet: 4.46; The Wandering Horizon: 4.08; The Copper Parade: 3.89; Beneath the Violet Frost: 3.81; The Wandering Raven's Kiss: 3.86</scores>
<recommend>Beneath the Golden Comet</recommend><|eot_id|>`
- `main_s0000_u02` (4621 tokens, 1130 supervised): `<belief>0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45</belief>
<question>Would you prefer watching The Hidden Voyage over The Clockwork Covenant?</question><|eot_id|>` | `<belief>0.50, 0.42, 0.44, 0.44, 0.45, 0.55, 0.44, 0.34</belief>
<question>Would you prefer watching The Obsidian Kingdom over The Broken Oracle?</question><|eot_id|>` | `<belief>0.48, 0.42, 0.44, 0.58, 0.44, 0.58, 0.33, 0.34</belief>
<question>Would you prefer watching The Hidden Voyage over The Last Voyage?</question><|eot_id|>` … `<belief>0.47, 0.28, 0.46, 0.73, 0.30, 0.57, 0.36, 0.22</belief>
<scores>Shadows of the Hidden Valley: 3.28; The Iron Wolf's Lament: 3.69; Beneath the Midnight Rain: 3.65; The Scarlet Harbor: 3.24; A Song of Rain and Time: 3.61; The Sapphire Archive: 3.45; The Ivory Pilgrim: 4.05; A Song of Time and Smoke: 3.63; A Song of Iron and Silence: 3.38; The Obsidian Tempest: 3.49; The Shattered Warrior: 3.36; The Hollow Owl's Oath: 3.75; A Song of Stone and Despair: 3.53; The Velvet Heron's Fall: 3.29; The Scarlet Fox's Oath: 3.41; The Velvet Oracle: 3.51; Beneath the Iron Dawn: 3.79; A Song of Fate and Wind: 3.66; Beneath the Crimson Sky: 3.36; The Gilded Fortress: 4.02; The Hidden Orchard: 3.90; Beneath the Quiet Stars: 3.72; Shadows of the Sapphire Road: 3.25; Whispers of the Burning Rain: 3.48; The Sapphire Oracle: 3.24; A Song of Iron and Ghosts: 3.62; The Midnight Serpent's Vow: 3.66; A Song of Salt and Dusk: 3.47; The Quiet Serpent's Dream: 3.69; A Dance with Hope: 3.50; Echoes in the Observatory: 3.62; The Silver Meridian: 3.47; Shadows of the Last Cellar: 3.51; Whispers of the Forgotten Comet: 3.52; The Paper Legend: 3.42; Beneath the Golden Comet: 3.22; The Wandering Horizon: 3.60; The Copper Parade: 3.84; Beneath the Violet Frost: 3.31; The Wandering Raven's Kiss: 3.63</scores>
<recommend>The Ivory Pilgrim</recommend><|eot_id|>`

Prompt template sha256: `d2e2469071e477e5300e9f405b38b79930d415a3a1487f9537b8b1c5d4736cc8`

**READY FOR SBATCH**
