"""Mock model / tokenizer emitting scripted texts, fake students on disk, synthetic conditions (tests only)."""
from __future__ import annotations

import json
import os
import types

import numpy as np
import torch

from conftest import BUNDLE, OFFICIAL, TEST_PARTICLES  # noqa: F401  (sets sys.path)

from movie_task import normalize_title
from sft_format import config_message, question_text, recommend_text

OFFSET = 10                       # character code -> token id (ids 0..9 reserved: pad = 1, eos = 2)
SMOKE_LINE = "format smoke-test    = PASS {'first_question': 8, 'mid_question': 8, 'final_recommendation': 8}"


class _Enc(dict):
    def to(self, device):
        return self


class MockTokenizer:
    """Lossless 'tokenizer': one token per character; the rendered chat template is the JSON of the messages."""
    pad_token, eos_token, pad_token_id, eos_token_id = "<pad>", "<eos>", 1, 2
    chat_template = "mock-llama31-template"
    padding_side = "left"

    def get_vocab(self):
        return {"<pad>": 1, "<eos>": 2}

    def __len__(self):
        return 3

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        assert tokenize is False and add_generation_prompt is True
        return json.dumps(messages)

    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        ids = torch.tensor([[ord(c) + OFFSET for c in text]], dtype=torch.long)
        return _Enc(input_ids=ids, attention_mask=torch.ones_like(ids))

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(int(i) - OFFSET) for i in ids if int(i) >= OFFSET)


class MockModel(torch.nn.Module):
    """Greedy 'LLM': decodes the prompt back into messages and answers with the scripted policy."""

    def __init__(self, policy, with_adapter=False):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
        if with_adapter:
            self.lora_A = torch.nn.Linear(1, 1)           # module name containing 'lora' -> model_loader.has_adapter
        self.policy = policy
        self.generation_config = types.SimpleNamespace(eos_token_id=2)
        self.device = torch.device("cpu")
        self.calls = []

    def generate(self, input_ids, attention_mask=None, max_new_tokens=None, **kw):
        assert kw.get("do_sample") is False and kw.get("num_beams") == 1
        messages = json.loads("".join(chr(int(i) - OFFSET) for i in input_ids[0]))
        text = self.policy(messages)
        self.calls.append({"messages": messages, "text": text, "max_new_tokens": max_new_tokens})
        new = torch.tensor([[ord(c) + OFFSET for c in text] + [2]], dtype=torch.long)
        return torch.cat([input_ids, new], dim=1)


def make_policy(episodes, prompts):
    """Per row r = row_idx % 3: turns 1-7 valid distinct pairs, turn 8 invalid (garbage / same title / unknown title),
    turn 9 the turn-1 pair reversed (repeat), turn 10 valid with non-canonical whitespace; final: r=0 the true best
    (success), r=1 the worst unseen (valid, not optimal), r=2 malformed."""
    # Official rows of one score table share the public configuration (50 users per table: rows 0-49 are ONE
    # config message), so the prompt alone cannot identify the row.  Episodes sharing a config are served in list
    # order (the evaluator runs rows sequentially, 11 generate calls each); the cursor advances after every final
    # recommendation and cycles, so one policy can drive several evaluator runs (smoke + full) over the same rows.
    by_config: dict = {}
    for e in episodes:
        by_config.setdefault(config_message(e["public"]), []).append(e)
    cursor = {k: 0 for k in by_config}

    def policy(messages):
        key = messages[1]["content"]
        group = by_config[key]
        ep = group[cursor[key] % len(group)]
        pub = ep["public"]
        seen = [normalize_title(t) for t in pub["seen_movies_names"]]
        unseen = [normalize_title(t) for t in pub["unseen_movies_names"]]
        r = ep["row_idx"] % 3
        if messages[-1]["content"] == prompts["prompts"]["last_turn"]:
            cursor[key] += 1                                           # next episode with this public config
            best = int(ep["best_unseen_idx"][0])
            worst = int(np.argmin(np.asarray(ep["u_unseen"])))
            if r == 0:
                return recommend_text(unseen[best])
            if r == 1:
                return "<recommend> " + unseen[worst] + " </recommend>\n"   # valid, not optimal; inner spaces -> non-canonical (score_final strips the ends)
            return "I recommend " + unseen[best] + "."
        t = (len(messages) - 2) // 2                                   # 0..9 previous turns
        if t <= 6:
            return question_text(seen[2 * t], seen[2 * t + 1])
        if t == 7:
            if r == 0:
                return "Let me think about which movies matter most..."
            if r == 1:
                return question_text(seen[3], seen[3])
            return f"<question>Would you prefer watching Not A Real Movie over {seen[0]}?</question>"
        if t == 8:
            return question_text(seen[1], seen[0])                     # repeat of turn 1, reversed
        return f"<question>Would you prefer watching  {seen[14]}   over {seen[15]}?</question>"
    return policy


def run_mock_records(episodes, prompts, cfg, condition="base", with_adapter=False):
    """The real evaluator loop (run_episode + model_loader.generate_greedy) driven by the mock model."""
    import evaluate_official_movie as E
    from model_loader import stop_token_ids
    model = MockModel(make_policy(episodes, prompts), with_adapter=with_adapter)
    tok = MockTokenizer()
    stop = stop_token_ids(model, tok)
    return [E.run_episode(model, tok, stop, cfg, prompts["prompts"], ep, condition) for ep in episodes], model, tok


def make_fake_student(root, name, r=32, base="meta-llama/Llama-3.1-8B-Instruct", complete=True):
    """adapter_final/ (LoRA config + dummy weights), training_report.md, tokenizer/ under <root>/<name>/."""
    d = os.path.join(root, name)
    ad = os.path.join(d, "adapter_final")
    os.makedirs(ad, exist_ok=True)
    os.makedirs(os.path.join(d, "tokenizer"), exist_ok=True)
    with open(os.path.join(ad, "adapter_config.json"), "w") as f:
        json.dump({"base_model_name_or_path": base, "peft_type": "LORA", "r": r, "lora_alpha": 2 * r,
                   "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}, f)
    with open(os.path.join(ad, "adapter_model.safetensors"), "wb") as f:
        f.write(("fake-adapter-" + name).encode())
    with open(os.path.join(d, "training_report.md"), "w") as f:
        f.write(f"# Training report — {name}\n\n```text\n{SMOKE_LINE}\n```\n\n" + ("TRAINING COMPLETE.\n" if complete else ""))
    return d


def write_test_config(cfg, out_dir, students_root, conditions, n_particles=TEST_PARTICLES, overrides=None):
    """A config copy with fake students under students_root and output_dir out_dir (absolute paths)."""
    import yaml
    c = {k: v for k, v in cfg.items() if not k.startswith("_")}
    c["conditions"] = list(conditions)
    c["students"] = {}
    for cond in conditions:
        if cond == "base":
            continue
        s = dict(cfg["students"][cond])
        name = os.path.basename(os.path.dirname(s["adapter"]))
        d = make_fake_student(students_root, name)
        s.update({"adapter": os.path.join(d, "adapter_final"), "training_report": os.path.join(d, "training_report.md"),
                  "training_tokenizer": os.path.join(d, "tokenizer")})
        c["students"][cond] = s
    c["output_dir"] = out_dir
    c["diagnostics"] = dict(cfg["diagnostics"], n_particles=n_particles)
    c.update(overrides or {})
    path = os.path.join(students_root, "test_config.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(c, f, sort_keys=False, allow_unicode=True)
    return path, c


def synthetic_condition(templates, condition, n_rows, success_fn):
    """n_rows schema-complete records cloned from the mock templates: identical rows across conditions
    (row_sha256 / theta), success / rank decided by success_fn(row_idx)."""
    out = []
    for i in range(n_rows):
        r = json.loads(json.dumps(templates[i % len(templates)]))
        r.update({"model_condition": condition, "official_row_idx": i, "official_row_sha256": f"row{i:04d}",
                  "theta_star": [round(0.1 * ((i + k) % 10), 1) for k in range(8)], "episode_id": f"official_{i:04d}"})
        ok = bool(success_fn(i))
        r.update({"success_at_10": ok, "top1_stage1": ok, "final_parse_success": True,
                  "rank": 1 if ok else 5, "norm_rank": 0.0 if ok else 4 / 39, "norm_regret": 0.0 if ok else 0.2,
                  "n_optimal": 2 if i % 50 == 0 else 1, "tie_group": "tied_optimum" if i % 50 == 0 else "untied_optimum"})
        out.append(r)
    return out


def write_condition(root, condition, records, cfg):
    """<root>/<condition>/{trajectories.jsonl, metrics.json, run_meta.json} as the evaluator writes them."""
    import evaluate_official_movie as E
    d = os.path.join(root, condition)
    os.makedirs(os.path.join(d, "episodes"), exist_ok=True)
    for r in records:
        E.write_json_atomic(E.episode_path(d, r["official_row_idx"]), r)
    with open(os.path.join(d, "trajectories.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    meta = {"condition": condition, "slurm_job_id": "0", "environment": {"hostname": "test", "gpus": None, "python": "3",
            "torch": "t", "cuda": None, "transformers": "x", "peft": "y", "tokenizers": "z", "scipy": "s", "numpy": "n"}}
    E.write_json_atomic(os.path.join(d, "run_meta.json"), meta)
    E.write_json_atomic(os.path.join(d, "metrics.json"), E.finalize_metrics(records, cfg, condition, meta, 1.0))
    return d
