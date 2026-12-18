# Job M-D preflight report — movie_particle_bayes_eig_v2_llama31_8b_lora_seed0

Generated: 2026-09-14T14:47:40+00:00 on slogin-01 (python /path/to/conda/envs/mtp_circuit_train/bin/python)

```text
Frozen input hashes:                                             PASS   33 files verified
Frozen list covers train/val files:                              PASS   train.jsonl, val.jsonl listed
Dataset paths exist:                                             PASS   data/movie_recommendation/sft/movie_sft_v2/particle_bayes_eig/train.jsonl, data/movie_recommendation/sft/movie_sft_v2/particle_bayes_eig/val.jsonl
Config uses the configured teacher only:                         PASS   teacher=particle_bayes_eig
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
Sequence-length scan:                                            PASS   train min/mean/p50/p90/p95/p99/max = 4592/4652.5/4652/4679/4686/4696/4706; val max = 4690
Chosen max_seq_length:                                           PASS   6144
Examples truncated:                                              PASS   0 of 4000 over 6144
Assistant-only masking:                                          PASS   any_supervised=True, supervised_spans_equal_assistant_messages=True, no_system_tokens_supervised=True, no_user_tokens_supervised=True, assistant_question_content_supervised=True, assistant_final_recommendation_supervised=True, no_environment_answer_supervised=True, no_user_message_text_supervised=True, header_not_supervised=True
LoRA target modules validated:                                   PASS   {'q_proj': 32, 'k_proj': 32, 'v_proj': 32, 'o_proj': 32, 'gate_proj': 32, 'up_proj': 32, 'down_proj': 32} (layers=32)
Training config saved:                                           PASS   training/configs/particle_bayes_eig_v2_llama31_8b_lora_seed0.yaml
Slurm script saved (symlink in ~/paper_distilliation/scripts):   PASS   /path/to/REPO_ROOT/scripts/stage2_movie_train_particle_bayes_eig_v2_llama31_8b.sbatch -> /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/scripts/stage2_movie_train_particle_bayes_eig_v2_llama31_8b.sbatch
Slurm script requests 2 GPUs and the batch partition:            PASS   --gres=gpu:2, --partition=batch, torchrun --nproc_per_node=2
Slurm script trains this config:                                 PASS   particle_bayes_eig_v2_llama31_8b_lora_seed0.yaml
Slurm script has no official evaluation:                         PASS   no official-test references
Output directory is unique (no completed run):                   PASS   /path/to/REPO_ROOT/stage2/movie/hpc_bundle_movie/outputs/stage2_movie/particle_bayes_eig_v2_llama31_8b_lora_seed0
Training packages import:                                        PASS   torch 2.8.0+cu128 (cuda 12.8), transformers 4.57.1, peft 0.17.1, accelerate 1.10.1

Mean sequence length:      4652.5
P99 sequence length:       4696
Max sequence length:       4706
Chosen max_seq_length:     6144
Supervised train tokens:   4,150,926 (1153/dialogue)
```

## Decoded supervised spans (first examples)

- `main_s0000_u00` (4624 tokens, 1133 supervised): `<belief>0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45</belief>
<question>Would you prefer watching The Hidden Voyage over The Marble Oracle?</question><|eot_id|>` | `<belief>0.48, 0.41, 0.45, 0.46, 0.43, 0.45, 0.62, 0.29</belief>
<question>Would you prefer watching The Clockwork Covenant over The Copper Tempest?</question><|eot_id|>` | `<belief>0.55, 0.34, 0.41, 0.41, 0.39, 0.62, 0.60, 0.30</belief>
<question>Would you prefer watching The Broken Oracle over The Copper Symphony?</question><|eot_id|>` … `<belief>0.30, 0.18, 0.39, 0.54, 0.28, 0.82, 0.47, 0.45</belief>
<scores>Shadows of the Hidden Valley: 3.63; The Iron Wolf's Lament: 4.05; Beneath the Midnight Rain: 3.74; The Scarlet Harbor: 3.39; A Song of Rain and Time: 3.63; The Sapphire Archive: 3.55; The Ivory Pilgrim: 3.84; A Song of Time and Smoke: 3.81; A Song of Iron and Silence: 3.43; The Obsidian Tempest: 3.48; The Shattered Warrior: 3.35; The Hollow Owl's Oath: 3.84; A Song of Stone and Despair: 3.61; The Velvet Heron's Fall: 3.24; The Scarlet Fox's Oath: 3.84; The Velvet Oracle: 3.37; Beneath the Iron Dawn: 3.89; A Song of Fate and Wind: 3.82; Beneath the Crimson Sky: 3.70; The Gilded Fortress: 3.82; The Hidden Orchard: 4.00; Beneath the Quiet Stars: 3.65; Shadows of the Sapphire Road: 3.48; Whispers of the Burning Rain: 3.48; The Sapphire Oracle: 3.56; A Song of Iron and Ghosts: 3.63; The Midnight Serpent's Vow: 3.87; A Song of Salt and Dusk: 3.77; The Quiet Serpent's Dream: 3.78; A Dance with Hope: 3.45; Echoes in the Observatory: 3.54; The Silver Meridian: 3.69; Shadows of the Last Cellar: 3.66; Whispers of the Forgotten Comet: 3.45; The Paper Legend: 3.47; Beneath the Golden Comet: 3.18; The Wandering Horizon: 3.56; The Copper Parade: 3.95; Beneath the Violet Frost: 3.30; The Wandering Raven's Kiss: 3.56</scores>
<recommend>The Iron Wolf's Lament</recommend><|eot_id|>`
- `main_s0000_u01` (4629 tokens, 1138 supervised): `<belief>0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45</belief>
<question>Would you prefer watching The Hidden Voyage over The Marble Oracle?</question><|eot_id|>` | `<belief>0.42, 0.49, 0.45, 0.44, 0.47, 0.45, 0.29, 0.60</belief>
<question>Would you prefer watching The Clockwork Covenant over The Copper Tempest?</question><|eot_id|>` | `<belief>0.34, 0.56, 0.50, 0.50, 0.51, 0.25, 0.31, 0.59</belief>
<question>Would you prefer watching The Broken Oracle over The Copper Symphony?</question><|eot_id|>` … `<belief>0.19, 0.69, 0.47, 0.37, 0.69, 0.53, 0.12, 0.68</belief>
<scores>Shadows of the Hidden Valley: 4.43; The Iron Wolf's Lament: 4.00; Beneath the Midnight Rain: 4.11; The Scarlet Harbor: 4.32; A Song of Rain and Time: 4.11; The Sapphire Archive: 3.48; The Ivory Pilgrim: 3.46; A Song of Time and Smoke: 4.32; A Song of Iron and Silence: 4.02; The Obsidian Tempest: 3.72; The Shattered Warrior: 3.83; The Hollow Owl's Oath: 4.33; A Song of Stone and Despair: 3.43; The Velvet Heron's Fall: 4.14; The Scarlet Fox's Oath: 3.92; The Velvet Oracle: 3.78; Beneath the Iron Dawn: 4.20; A Song of Fate and Wind: 4.44; Beneath the Crimson Sky: 4.02; The Gilded Fortress: 3.98; The Hidden Orchard: 4.11; Beneath the Quiet Stars: 3.86; Shadows of the Sapphire Road: 3.97; Whispers of the Burning Rain: 4.27; The Sapphire Oracle: 4.33; A Song of Iron and Ghosts: 3.78; The Midnight Serpent's Vow: 4.29; A Song of Salt and Dusk: 3.80; The Quiet Serpent's Dream: 4.17; A Dance with Hope: 3.82; Echoes in the Observatory: 4.14; The Silver Meridian: 4.55; Shadows of the Last Cellar: 4.03; Whispers of the Forgotten Comet: 4.03; The Paper Legend: 3.58; Beneath the Golden Comet: 4.52; The Wandering Horizon: 4.03; The Copper Parade: 3.97; Beneath the Violet Frost: 3.67; The Wandering Raven's Kiss: 3.86</scores>
<recommend>The Silver Meridian</recommend><|eot_id|>`
- `main_s0000_u02` (4627 tokens, 1136 supervised): `<belief>0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45</belief>
<question>Would you prefer watching The Hidden Voyage over The Marble Oracle?</question><|eot_id|>` | `<belief>0.48, 0.41, 0.45, 0.46, 0.43, 0.45, 0.62, 0.29</belief>
<question>Would you prefer watching The Clockwork Covenant over The Copper Tempest?</question><|eot_id|>` | `<belief>0.55, 0.34, 0.41, 0.41, 0.39, 0.62, 0.60, 0.30</belief>
<question>Would you prefer watching The Broken Oracle over The Copper Symphony?</question><|eot_id|>` … `<belief>0.33, 0.09, 0.58, 0.70, 0.56, 0.73, 0.54, 0.40</belief>
<scores>Shadows of the Hidden Valley: 3.86; The Iron Wolf's Lament: 4.40; Beneath the Midnight Rain: 4.44; The Scarlet Harbor: 3.91; A Song of Rain and Time: 4.00; The Sapphire Archive: 4.13; The Ivory Pilgrim: 4.44; A Song of Time and Smoke: 4.48; A Song of Iron and Silence: 3.97; The Obsidian Tempest: 3.81; The Shattered Warrior: 4.02; The Hollow Owl's Oath: 4.12; A Song of Stone and Despair: 4.00; The Velvet Heron's Fall: 3.70; The Scarlet Fox's Oath: 4.11; The Velvet Oracle: 3.78; Beneath the Iron Dawn: 4.44; A Song of Fate and Wind: 4.15; Beneath the Crimson Sky: 3.98; The Gilded Fortress: 4.61; The Hidden Orchard: 4.49; Beneath the Quiet Stars: 4.32; Shadows of the Sapphire Road: 3.86; Whispers of the Burning Rain: 4.16; The Sapphire Oracle: 4.14; A Song of Iron and Ghosts: 4.14; The Midnight Serpent's Vow: 4.34; A Song of Salt and Dusk: 4.30; The Quiet Serpent's Dream: 4.56; A Dance with Hope: 4.02; Echoes in the Observatory: 3.83; The Silver Meridian: 4.29; Shadows of the Last Cellar: 4.30; Whispers of the Forgotten Comet: 4.14; The Paper Legend: 4.02; Beneath the Golden Comet: 3.68; The Wandering Horizon: 4.18; The Copper Parade: 4.32; Beneath the Violet Frost: 3.75; The Wandering Raven's Kiss: 4.05</scores>
<recommend>The Gilded Fortress</recommend><|eot_id|>`

Prompt template sha256: `d2e2469071e477e5300e9f405b38b79930d415a3a1487f9537b8b1c5d4736cc8`

**READY FOR SBATCH**
