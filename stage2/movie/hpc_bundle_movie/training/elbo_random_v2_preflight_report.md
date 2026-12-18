# Job M-D preflight report — movie_elbo_random_v2_llama31_8b_lora_seed0

Generated: 2026-09-14T14:45:12+00:00 on slogin-01 (python /path/to/conda/envs/mtp_circuit_train/bin/python)

```text
Frozen input hashes:                                             PASS   33 files verified
Frozen list covers train/val files:                              PASS   train.jsonl, val.jsonl listed
Dataset paths exist:                                             PASS   data/movie_recommendation/sft/movie_sft_v2/elbo_random/train.jsonl, data/movie_recommendation/sft/movie_sft_v2/elbo_random/val.jsonl
Config uses the configured teacher only:                         PASS   teacher=elbo_random
inventory_rebalancing is false:                                  PASS   False
packing is false:                                                PASS   False
training seed = 0:                                               PASS   seed=0 data_seed=0
Train rows:                                                      PASS   3600 (expected 3600)
Val rows:                                                        PASS   400 (expected 400)
Rows are teacher/split-consistent:                               PASS   24 messages per dialogue
SFT rows carry the movie_sft_v2 schema (protocol v2):            PASS   movie_sft_v2
Prompt template hash consistent:                                 PASS   rows=['d2e2469071e477e5...'] frozen=d2e2469071e477e5... live prompts/=d2e2469071e477e5...
Config differs from the ELBO+EIG anchor only in the allowed keys: PASS   diff=['experiment_name', 'frozen_manifest', 'frozen_sha256', 'max_seq_length', 'output_dir', 'post_training', 'protocol', 'teacher', 'train_file', 'val_file'] allowed=['expected_train_rows', 'expected_val_rows', 'experiment_name', 'frozen_manifest', 'frozen_sha256', 'max_seq_length', 'output_dir', 'post_training', 'protocol', 'teacher', 'train_file', 'val_file'] anchor=training/configs/elbo_eig_llama31_8b_lora_seed0.yaml
max_seq_length = 6144 (D8 / v2 D6, protocol v2):                 PASS   6144
Global batch = 16 dialogues/update:                              PASS   2 GPUs x 2 x 4 = 16
Recipe constants:                                                PASS   LoRA r32/a64/d0.05 on q,k,v,o,gate,up,down; 3 epochs; lr 2e-4 cosine; warmup 0.03; wd 0.01; grad-norm 1; bf16; ckpt; best by eval_loss
Model checkpoint locally accessible:                             PASS   meta-llama/Llama-3.1-8B-Instruct: 4 safetensors shards cached
Tokenizer:                                                       PASS   PreTrainedTokenizerFast, vocab 128256, pad=<|finetune_right_pad_id|> (id 128004), eos=<|eot_id|> (id 128009)
Sequence-length scan:                                            PASS   train min/mean/p50/p90/p95/p99/max = 4587/4652.0/4652/4677/4684/4695/4709; val max = 4696
Chosen max_seq_length:                                           PASS   6144
Examples truncated:                                              PASS   0 of 4000 over 6144
Assistant-only masking:                                          PASS   any_supervised=True, supervised_spans_equal_assistant_messages=True, no_system_tokens_supervised=True, no_user_tokens_supervised=True, assistant_question_content_supervised=True, assistant_final_recommendation_supervised=True, no_environment_answer_supervised=True, no_user_message_text_supervised=True, header_not_supervised=True
LoRA target modules validated:                                   PASS   {'q_proj': 32, 'k_proj': 32, 'v_proj': 32, 'o_proj': 32, 'gate_proj': 32, 'up_proj': 32, 'down_proj': 32} (layers=32)
Training config saved:                                           PASS   training/configs/elbo_random_v2_llama31_8b_lora_seed0.yaml
Slurm script saved (symlink in ~/paper_distilliation/scripts):   PASS   /path/to/REPO_ROOT/scripts/stage2_movie_train_elbo_random_v2_llama31_8b.sbatch -> /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/scripts/stage2_movie_train_elbo_random_v2_llama31_8b.sbatch
Slurm script requests 2 GPUs and the batch partition:            PASS   --gres=gpu:2, --partition=batch, torchrun --nproc_per_node=2
Slurm script trains this config:                                 PASS   elbo_random_v2_llama31_8b_lora_seed0.yaml
Slurm script has no official evaluation:                         PASS   no official-test references
Output directory is unique (no completed run):                   PASS   /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/elbo_random_v2_llama31_8b_lora_seed0
Training packages import:                                        PASS   torch 2.8.0+cu128 (cuda 12.8), transformers 4.57.1, peft 0.17.1, accelerate 1.10.1

Mean sequence length:      4652.0
P99 sequence length:       4695
Max sequence length:       4709
Chosen max_seq_length:     6144
Supervised train tokens:   4,150,082 (1153/dialogue)
```

## Decoded supervised spans (first examples)

- `main_s0000_u00` (4643 tokens, 1152 supervised): `<belief>0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45</belief>
<question>Would you prefer watching The Obsidian Phoenix's Rise over The Violet Carnival?</question><|eot_id|>` | `<belief>0.44, 0.40, 0.45, 0.41, 0.52, 0.45, 0.41, 0.53</belief>
<question>Would you prefer watching The Obsidian Kingdom over The Obsidian Phoenix's Rise?</question><|eot_id|>` | `<belief>0.45, 0.37, 0.46, 0.34, 0.52, 0.47, 0.50, 0.52</belief>
<question>Would you prefer watching The Clockwork Covenant over The Obsidian Phoenix's Rise?</question><|eot_id|>` … `<belief>0.37, 0.28, 0.54, 0.45, 0.44, 0.48, 0.67, 0.44</belief>
<scores>Shadows of the Hidden Valley: 3.76; The Iron Wolf's Lament: 3.89; Beneath the Midnight Rain: 3.94; The Scarlet Harbor: 3.77; A Song of Rain and Time: 3.89; The Sapphire Archive: 4.08; The Ivory Pilgrim: 3.78; A Song of Time and Smoke: 4.01; A Song of Iron and Silence: 3.81; The Obsidian Tempest: 3.64; The Shattered Warrior: 3.77; The Hollow Owl's Oath: 3.88; A Song of Stone and Despair: 4.12; The Velvet Heron's Fall: 3.55; The Scarlet Fox's Oath: 3.76; The Velvet Oracle: 3.73; Beneath the Iron Dawn: 4.08; A Song of Fate and Wind: 3.98; Beneath the Crimson Sky: 3.82; The Gilded Fortress: 3.98; The Hidden Orchard: 3.91; Beneath the Quiet Stars: 3.85; Shadows of the Sapphire Road: 3.73; Whispers of the Burning Rain: 3.94; The Sapphire Oracle: 3.95; A Song of Iron and Ghosts: 3.70; The Midnight Serpent's Vow: 4.00; A Song of Salt and Dusk: 3.89; The Quiet Serpent's Dream: 4.07; A Dance with Hope: 3.66; Echoes in the Observatory: 3.81; The Silver Meridian: 3.91; Shadows of the Last Cellar: 4.05; Whispers of the Forgotten Comet: 3.87; The Paper Legend: 3.77; Beneath the Golden Comet: 3.58; The Wandering Horizon: 3.88; The Copper Parade: 3.82; Beneath the Violet Frost: 3.91; The Wandering Raven's Kiss: 3.61</scores>
<recommend>A Song of Stone and Despair</recommend><|eot_id|>`
- `main_s0000_u01` (4640 tokens, 1149 supervised): `<belief>0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45</belief>
<question>Would you prefer watching Echoes in the Temple over The Eternal Fox's Path?</question><|eot_id|>` | `<belief>0.36, 0.45, 0.45, 0.54, 0.55, 0.49, 0.27, 0.38</belief>
<question>Would you prefer watching The Obsidian Kingdom over A Song of Iron and Fate?</question><|eot_id|>` | `<belief>0.35, 0.45, 0.46, 0.60, 0.54, 0.48, 0.24, 0.40</belief>
<question>Would you prefer watching The Last Voyage over The Violet Carnival?</question><|eot_id|>` … `<belief>0.24, 0.42, 0.47, 0.67, 0.53, 0.42, 0.21, 0.60</belief>
<scores>Shadows of the Hidden Valley: 3.96; The Iron Wolf's Lament: 3.59; Beneath the Midnight Rain: 3.91; The Scarlet Harbor: 3.90; A Song of Rain and Time: 3.81; The Sapphire Archive: 3.43; The Ivory Pilgrim: 3.87; A Song of Time and Smoke: 3.95; A Song of Iron and Silence: 3.73; The Obsidian Tempest: 3.54; The Shattered Warrior: 3.63; The Hollow Owl's Oath: 3.85; A Song of Stone and Despair: 3.34; The Velvet Heron's Fall: 3.74; The Scarlet Fox's Oath: 3.64; The Velvet Oracle: 3.67; Beneath the Iron Dawn: 4.09; A Song of Fate and Wind: 4.14; Beneath the Crimson Sky: 3.69; The Gilded Fortress: 4.22; The Hidden Orchard: 4.00; Beneath the Quiet Stars: 3.79; Shadows of the Sapphire Road: 3.76; Whispers of the Burning Rain: 3.92; The Sapphire Oracle: 4.04; A Song of Iron and Ghosts: 3.71; The Midnight Serpent's Vow: 3.91; A Song of Salt and Dusk: 3.51; The Quiet Serpent's Dream: 3.89; A Dance with Hope: 3.81; Echoes in the Observatory: 3.72; The Silver Meridian: 4.02; Shadows of the Last Cellar: 3.82; Whispers of the Forgotten Comet: 3.78; The Paper Legend: 3.39; Beneath the Golden Comet: 3.84; The Wandering Horizon: 3.89; The Copper Parade: 3.88; Beneath the Violet Frost: 3.37; The Wandering Raven's Kiss: 3.79</scores>
<recommend>The Gilded Fortress</recommend><|eot_id|>`
- `main_s0000_u02` (4640 tokens, 1149 supervised): `<belief>0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45</belief>
<question>Would you prefer watching The Hidden Reckoning over The Violet Carnival?</question><|eot_id|>` | `<belief>0.43, 0.42, 0.42, 0.42, 0.52, 0.43, 0.46, 0.55</belief>
<question>Would you prefer watching The Clockwork Covenant over The Shattered Sanctuary?</question><|eot_id|>` | `<belief>0.46, 0.39, 0.40, 0.43, 0.52, 0.51, 0.46, 0.54</belief>
<question>Would you prefer watching Beneath the Velvet Stars over The Eternal Fox's Path?</question><|eot_id|>` … `<belief>0.31, 0.28, 0.58, 0.64, 0.54, 0.50, 0.26, 0.55</belief>
<scores>Shadows of the Hidden Valley: 3.95; The Iron Wolf's Lament: 3.80; Beneath the Midnight Rain: 4.02; The Scarlet Harbor: 3.92; A Song of Rain and Time: 3.93; The Sapphire Archive: 3.57; The Ivory Pilgrim: 3.96; A Song of Time and Smoke: 4.12; A Song of Iron and Silence: 3.87; The Obsidian Tempest: 3.57; The Shattered Warrior: 3.83; The Hollow Owl's Oath: 3.89; A Song of Stone and Despair: 3.42; The Velvet Heron's Fall: 3.69; The Scarlet Fox's Oath: 3.79; The Velvet Oracle: 3.68; Beneath the Iron Dawn: 4.15; A Song of Fate and Wind: 4.05; Beneath the Crimson Sky: 3.76; The Gilded Fortress: 4.28; The Hidden Orchard: 4.08; Beneath the Quiet Stars: 3.91; Shadows of the Sapphire Road: 3.83; Whispers of the Burning Rain: 4.04; The Sapphire Oracle: 4.13; A Song of Iron and Ghosts: 3.86; The Midnight Serpent's Vow: 4.04; A Song of Salt and Dusk: 3.73; The Quiet Serpent's Dream: 4.13; A Dance with Hope: 3.80; Echoes in the Observatory: 3.79; The Silver Meridian: 4.09; Shadows of the Last Cellar: 3.97; Whispers of the Forgotten Comet: 3.99; The Paper Legend: 3.61; Beneath the Golden Comet: 3.74; The Wandering Horizon: 3.88; The Copper Parade: 3.94; Beneath the Violet Frost: 3.43; The Wandering Raven's Kiss: 3.85</scores>
<recommend>The Gilded Fortress</recommend><|eot_id|>`

Prompt template sha256: `d2e2469071e477e5300e9f405b38b79930d415a3a1487f9537b8b1c5d4736cc8`

**READY FOR SBATCH**
