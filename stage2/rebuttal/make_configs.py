#!/usr/bin/env python
"""Generate the rebuttal training + evaluation configs (second backbone / seed replicates) from the frozen seed-0 configs.

    python stage2/rebuttal/make_configs.py --bundle circuit [--backbone qwen3_8b llama31_8b ...] [--dry-run]

Design (reviews/plan_backbones_seeds.md, sec. 1.6, user decisions 2026-11-10):
  * backbones: llama31_8b (paper; seed 1 only, seed 0 exists), qwen3_8b (seed 0), llama32_3b (seed 0; weights pending HF access)
  * teacher ELBO+EIG only; formats A = action-only (v1 dataset) and B = belief scratchpad (v2 dataset)
  * evaluation on the first N official rows (circuit 100 / movie 200 / word 100), one evaluation config per (bundle, backbone)
Every generated config differs from its seed-0 source ONLY in the keys listed in CHANGED_KEYS (asserted here), so the recipe is
identical across backbones by construction.  Generated files carry a header comment naming their source.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys

import yaml

ROOT = "/path/to/REPO_ROOT/stage2"

BACKBONES = {
    "llama31_8b": {"model": "meta-llama/Llama-3.1-8B-Instruct", "chat_template": "model_default", "pad_token": "<|finetune_right_pad_id|>",
                   "display": "Llama-3.1-8B-Instruct", "seeds": [1], "has_base_run": True},
    "qwen3_8b": {"model": "Qwen/Qwen3-8B", "chat_template": "qwen3_nothink_chatml", "pad_token": "<|endoftext|>",
                 "display": "Qwen3-8B", "seeds": [0], "has_base_run": False},
    "llama32_3b": {"model": "meta-llama/Llama-3.2-3B-Instruct", "chat_template": "llama31_fixed_date", "pad_token": "<|finetune_right_pad_id|>",
                   "display": "Llama-3.2-3B-Instruct", "seeds": [0], "has_base_run": False},
}

# Per-bundle facts.  `qwen_overrides` hold the values that the Qwen3 tokenizer forces (measured length scans, 2026-11-10):
# circuit: v2 dialogues 4109 Qwen tokens > 4096 -> max_seq_length 6144; all generation targets stay inside the Llama budgets.
BUNDLES = {
    "circuit": {
        "bundle": f"{ROOT}/circuit/hpc_bundle",
        "train_cfg_dir": "training/configs",
        "formats": {
            "A": {"src": "elbo_eig_llama31_8b_lora_seed0.yaml", "variant": "v1", "name": "elbo_eig_{bb}_lora_seed{s}",
                  "exp": "circuit_elbo_eig_{bb}_lora_seed{s}", "out": "outputs/stage2_circuit/elbo_eig_{bb}_lora_seed{s}"},
            "B": {"src": "elbo_eig_v2_llama31_8b_lora_seed0.yaml", "variant": "v2", "name": "elbo_eig_v2_{bb}_lora_seed{s}",
                  "exp": "circuit_elbo_eig_v2_{bb}_lora_seed{s}", "out": "outputs/stage2_circuit/elbo_eig_v2_{bb}_lora_seed{s}"},
        },
        "qwen_overrides": {"B": {"max_seq_length": 6144}, "A": {}},
        "eval": {"src": "evaluation/official_v2/configs/official300_v2_3cond.yaml", "cfg_dir": "evaluation/official_v2/configs",
                 "rows": 100, "cond_A": "elbo_eig_student", "cond_B": "elbo_eig_v2_student",
                 "out": "outputs/stage2_circuit/eval_rebuttal_official{rows}_{bb}{seedtag}",
                 "exp": "circuit_rebuttal_official{rows}_{bb}{seedtag}"},
    },
    "movie": {
        "bundle": f"{ROOT}/movie/hpc_bundle_movie",
        "train_cfg_dir": "training/configs",
        "formats": {
            "A": {"src": "elbo_eig_llama31_8b_lora_seed0.yaml", "variant": "v1", "name": "elbo_eig_{bb}_lora_seed{s}",
                  "exp": "movie_elbo_eig_{bb}_lora_seed{s}", "out": "outputs/stage2_movie/elbo_eig_{bb}_lora_seed{s}"},
            "B": {"src": "elbo_eig_v2_llama31_8b_lora_seed0.yaml", "variant": "v2", "name": "elbo_eig_v2_{bb}_lora_seed{s}",
                  "exp": "movie_elbo_eig_v2_{bb}_lora_seed{s}", "out": "outputs/stage2_movie/elbo_eig_v2_{bb}_lora_seed{s}"},
        },
        # movie port agent's full-dataset Qwen length scan (2026-11-10): v1 max 4002-4012 < 4096, v2 max 5227 < 6144, per-turn targets
        # 28/15 (v1) and 80/567 (v2) within the 48/32 and 96/640 budgets -> every Llama value is kept
        "qwen_overrides": {"A": {}, "B": {}},
        "qwen_eval_overrides": {},
        "eval": {"src": "evaluation/official_v2/configs/official1000_v2.yaml", "cfg_dir": "evaluation/official_v2/configs",
                 "rows": 200, "cond_A": "elbo_eig_student", "cond_B": "elbo_eig_student_v2",
                 "out": "outputs/stage2_movie/eval_rebuttal_official{rows}_{bb}{seedtag}",
                 "exp": "movie_rebuttal_official{rows}_{bb}{seedtag}"},
    },
    "word": {
        "bundle": f"{ROOT}/word/hpc_bundle_word",
        "train_cfg_dir": "training/configs", "train_out_subdir": "rebuttal",   # word tests glob training/configs/*.yaml non-recursively
        "formats": {
            "A": {"src": "elbo_eig_action_only_llama31_8b_lora_seed0.yaml", "variant": "v1", "name": "elbo_eig_action_only_{bb}_lora_seed{s}",
                  "exp": "word_elbo_eig_action_only_{bb}_lora_seed{s}", "out": "outputs/stage2_word/elbo_eig_action_only_{bb}_lora_seed{s}"},
            "B": {"src": "elbo_eig_v2_llama31_8b_lora_seed0.yaml", "variant": "v2", "name": "elbo_eig_v2_{bb}_lora_seed{s}",
                  "exp": "word_elbo_eig_v2_{bb}_lora_seed{s}", "out": "outputs/stage2_word/elbo_eig_v2_{bb}_lora_seed{s}"},
        },
        # word port agent's scan: Qwen dialogues 460 / 1377 tokens (v1 / v2) vs limits 2048 / 4096; per-turn targets identical to Llama
        "qwen_overrides": {"A": {}, "B": {}},
        "qwen_eval_overrides": {},
        "eval": {"src": "evaluation/official/configs/official400_7cond.yaml", "cfg_dir": "evaluation/official/configs/rebuttal",
                 "rows": 100, "cond_A": "elbo_eig_action_only_student", "cond_B": "elbo_eig_student_v2",
                 "out": "outputs/stage2_word/eval_rebuttal_official{rows}_{bb}{seedtag}",
                 "exp": "word_rebuttal_official{rows}_{bb}{seedtag}"},
    },
}


def deep_update(d, u):
    for k, v in (u or {}).items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            deep_update(d[k], v)
        else:
            d[k] = v
    return d

CHANGED_KEYS = {"experiment_name", "output_dir", "model_name_or_path", "chat_template", "pad_token", "training_seed", "data_seed", "max_seq_length", "post_training"}


def load(p):
    with open(p) as f:
        return yaml.safe_load(f)


def dump(p, cfg, header, dry):
    txt = header + yaml.safe_dump(cfg, sort_keys=False, width=140, allow_unicode=True)
    if dry:
        print(f"--- would write {p}\n{txt[:600]}...\n")
        return
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p) and open(p).read() == txt:
        print(f"unchanged {p}")
        return
    with open(p, "w") as f:
        f.write(txt)
    print(f"wrote {p}")


def training_configs(bkey, bb, dry):
    B = BUNDLES[bkey]
    spec = BACKBONES[bb]
    out = []
    for fmt, F in B["formats"].items():
        src_path = os.path.join(B["bundle"], B["train_cfg_dir"], F["src"])
        src = load(src_path)
        for s in spec["seeds"]:
            cfg = copy.deepcopy(src)
            cfg["experiment_name"] = F["exp"].format(bb=bb, s=s)
            cfg["output_dir"] = F["out"].format(bb=bb, s=s)
            cfg["model_name_or_path"] = spec["model"]
            cfg["chat_template"] = spec["chat_template"]
            cfg["pad_token"] = spec["pad_token"]
            cfg["training_seed"] = s
            cfg["data_seed"] = s
            if bb.startswith("qwen"):
                ov = B["qwen_overrides"].get(fmt)
                if ov is None:
                    raise SystemExit(f"{bkey}: Qwen overrides for format {fmt} not measured yet (fill BUNDLES[...]['qwen_overrides'])")
                deep_update(cfg, ov)
            diff = {k for k in set(cfg) | set(src) if cfg.get(k) != src.get(k)}
            assert diff <= CHANGED_KEYS, f"unexpected changed keys {diff - CHANGED_KEYS}"
            name = F["name"].format(bb=bb, s=s) + ".yaml"
            p = os.path.join(B["bundle"], B["train_cfg_dir"], B.get("train_out_subdir", ""), name)
            header = (f"# REBUTTAL (2026-11-10): generated by stage2/rebuttal/make_configs.py from {F['src']}; identical recipe, only\n"
                      f"# {sorted(diff)} differ.  Backbone {spec['display']} ({spec['model']}), format {fmt} ({F['variant']}), seed {s}.\n")
            dump(p, cfg, header, dry)
            out.append({"format": fmt, "variant": F["variant"], "seed": s, "config": p, "output_dir": os.path.join(B["bundle"], cfg["output_dir"]),
                        "experiment_name": cfg["experiment_name"]})
    return out


def circuit_eval_config(bb, trainings, dry):
    B = BUNDLES["circuit"]
    E = B["eval"]
    spec = BACKBONES[bb]
    src = load(os.path.join(B["bundle"], E["src"]))
    cfg = copy.deepcopy(src)
    seeds = spec["seeds"]
    seedtag = "" if seeds == [0] else "_seed" + "".join(str(s) for s in seeds)
    rows = E["rows"]
    cfg["experiment_name"] = E["exp"].format(rows=rows, bb=bb, seedtag=seedtag)
    cfg["rows"] = {"source": "official", "stride": 3}      # row_idx % 3 == 0: 34/33/33 rows per inventory (the manifest is sorted by inventory)
    cfg["expected_rows"] = rows
    cfg["base_model"] = spec["model"]
    cfg["base_display"] = f"Base {spec['display']}"
    cfg["decoding"]["chat_template"] = spec["chat_template"]
    cfg["decoding"]["pad_token"] = spec["pad_token"]
    conds, protos, students, contrasts = [], {}, {}, []
    if not spec["has_base_run"]:
        conds.append("base")
    for t in trainings:
        c = (E["cond_A"] if t["format"] == "A" else E["cond_B"]) + ("" if t["seed"] == 0 else f"_seed{t['seed']}")
        conds.append(c)
        protos[c] = t["variant"]
        rel = os.path.relpath(t["output_dir"], B["bundle"])
        students[c] = {"display": f"{spec['display']} <- ELBO+EIG ({'action-only' if t['format'] == 'A' else 'belief scratchpad'}, seed {t['seed']})",
                       "teacher_source": f"ELBO+EIG Bayesian teacher, {'action-only targets (circuit_sft_v1)' if t['format'] == 'A' else 'belief-scratchpad targets (circuit_sft_v2)'}",
                       "adapter": f"{rel}/adapter_final", "training_report": f"{rel}/training_report.md", "training_tokenizer": f"{rel}/tokenizer"}
    a = [c for c in conds if c.startswith(E["cond_A"])]
    b = [c for c in conds if c.startswith(E["cond_B"])]
    for ca, cb in zip(a, b):
        contrasts.append([cb, ca, "belief scratchpad vs action-only (same teacher, backbone, seed)"])
    if "base" in conds:
        for c in a + b:
            contrasts.append([c, "base", "distillation vs base"])
    cfg["conditions"] = conds
    cfg["condition_protocols"] = protos
    cfg["students"] = students
    cfg["key_contrasts"] = contrasts
    cfg["require_base_first"] = "base" in conds
    cfg["smoke"] = {"rows_per_condition": 2}
    cfg["output_dir"] = E["out"].format(rows=rows, bb=bb, seedtag=seedtag)
    cfg.pop("cross_run", None)
    p = os.path.join(B["bundle"], E["cfg_dir"], f"rebuttal_official{rows}_{bb}{seedtag}.yaml")
    header = (f"# REBUTTAL (2026-11-10): generated by stage2/rebuttal/make_configs.py from {os.path.basename(E['src'])}: {rows} official rows\n"
              f"# (stratified: row_idx % 3 == 0, 34/33/33 per inventory), backbone {spec['display']}, conditions {conds}; prompts, budgets, decoding, bootstrap unchanged.\n")
    dump(p, cfg, header, dry)
    return {"config": p, "output_dir": os.path.join(B["bundle"], cfg["output_dir"]), "conditions": conds, "protocols": protos}


def _students_and_conditions(E, spec, trainings, bundle_dir, student_extra, display_fmt):
    conds, students = [], {}
    if not spec["has_base_run"]:
        conds.append("base")
    for t in trainings:
        c = (E["cond_A"] if t["format"] == "A" else E["cond_B"]) + ("" if t["seed"] == 0 else f"_seed{t['seed']}")
        conds.append(c)
        rel = os.path.relpath(t["output_dir"], bundle_dir)
        students[c] = dict(student_extra(t), display=display_fmt(t), adapter=f"{rel}/adapter_final",
                           training_report=f"{rel}/training_report.md", training_tokenizer=f"{rel}/tokenizer")
    a = [c for c in conds if c.startswith(E["cond_A"])]
    b = [c for c in conds if c.startswith(E["cond_B"])]
    contrasts = [[cb, ca, "belief scratchpad vs action-only (same teacher, backbone, seed)"] for ca, cb in zip(a, b)]
    if "base" in conds:
        contrasts += [[c, "base", "distillation vs base"] for c in a + b]
    return conds, students, contrasts, a, b


def movie_eval_config(bb, trainings, dry):
    B = BUNDLES["movie"]; E = B["eval"]; spec = BACKBONES[bb]
    src = load(os.path.join(B["bundle"], E["src"])); cfg = copy.deepcopy(src)
    seeds = spec["seeds"]; seedtag = "" if seeds == [0] else "_seed" + "".join(str(s) for s in seeds); rows = E["rows"]
    cfg["experiment_name"] = E["exp"].format(rows=rows, bb=bb, seedtag=seedtag)
    cfg["rows"] = {"source": "official", "limit": rows}; cfg["expected_rows"] = rows
    cfg["base_model"] = spec["model"]; cfg["base_display"] = f"Base {spec['display']}"
    cfg["base_displays"] = {"base": f"Base {spec['display']} (v1 action-only prompt)"}
    cfg["decoding"]["chat_template"] = spec["chat_template"]; cfg["decoding"]["pad_token"] = spec["pad_token"]
    if bb.startswith("qwen"):
        if B["qwen_eval_overrides"] is None:
            raise SystemExit("movie: Qwen evaluation overrides not measured yet")
        deep_update(cfg, B["qwen_eval_overrides"])
    conds, students, contrasts, a, b = _students_and_conditions(
        E, spec, trainings, B["bundle"],
        lambda t: {"teacher": "elbo_eig", "teacher_source": "ELBO+EIG Bayesian teacher, " + ("action-only targets (movie_sft_v1)" if t["format"] == "A" else "belief + scores distilled (movie_sft_v2)")},
        lambda t: f"{spec['display']} <- ELBO+EIG ({'action-only' if t['format'] == 'A' else 'v2 belief scratchpad'}, seed {t['seed']})")
    protos = {"base": "v1"} if "base" in conds else {}
    for t in trainings:
        c = (E["cond_A"] if t["format"] == "A" else E["cond_B"]) + ("" if t["seed"] == 0 else f"_seed{t['seed']}")
        protos[c] = t["variant"]
    cfg["conditions"] = conds; cfg["condition_protocols"] = protos; cfg["students"] = students; cfg["key_contrasts"] = contrasts
    cfg["require_base_first"] = "base" in conds
    cfg["smoke"] = {"rows_per_condition": 4}
    gpc = 8 // len(conds)      # preflight shape rule: conditions x gpus_per_condition == the script's --gres (3 conds -> 2 x 3 = 6 GPUs, 2 conds -> 4 x 2 = 8)
    cfg["runtime"] = {"assumed_seconds_per_episode": {"v1": 35.0, "v2": 140.0}, "gpus_per_condition": gpc, "wall_limit_hours": 24.0, "projection_safety_factor": 0.9}
    cfg.pop("slurm_jobs", None)
    cfg["output_dir"] = E["out"].format(rows=rows, bb=bb, seedtag=seedtag)
    p = os.path.join(B["bundle"], E["cfg_dir"], f"rebuttal_official{rows}_{bb}{seedtag}.yaml")
    header = (f"# REBUTTAL (2026-11-10): generated by stage2/rebuttal/make_configs.py from {os.path.basename(E['src'])}: first {rows} official rows,\n"
              f"# backbone {spec['display']}, conditions {conds} (base under the v1 action-only prompt as in the paper).\n")
    dump(p, cfg, header, dry)
    return {"config": p, "output_dir": os.path.join(B["bundle"], cfg["output_dir"]), "conditions": conds, "protocols": protos}


def word_eval_config(bb, trainings, dry):
    B = BUNDLES["word"]; E = B["eval"]; spec = BACKBONES[bb]
    src = load(os.path.join(B["bundle"], E["src"])); cfg = copy.deepcopy(src)
    seeds = spec["seeds"]; seedtag = "" if seeds == [0] else "_seed" + "".join(str(s) for s in seeds); rows = E["rows"]
    cfg["experiment_name"] = E["exp"].format(rows=rows, bb=bb, seedtag=seedtag)
    cfg["rows"] = {"source": "official", "limit": rows}; cfg["expected_rows"] = rows
    cfg["base_model"] = spec["model"]; cfg["base_display"] = f"Base {spec['display']}"
    cfg["decoding"]["chat_template"] = spec["chat_template"]; cfg["decoding"]["pad_token"] = spec["pad_token"]
    if bb.startswith("qwen"):
        if B["qwen_eval_overrides"] is None:
            raise SystemExit("word: Qwen evaluation overrides not measured yet")
        deep_update(cfg, B["qwen_eval_overrides"])
    conds, students, contrasts, a, b = _students_and_conditions(
        E, spec, trainings, B["bundle"],
        lambda t: {"teacher": "elbo_eig", "protocol": t["variant"],
                   "teacher_source": "ELBO+EIG Bayesian teacher, " + ("attempt only (word_sft_v1 action_only)" if t["format"] == "A" else "feedback + check + spelled candidates + attempt distilled (word_sft_v2)")},
        lambda t: f"{spec['display']} <- ELBO+EIG ({'action-only' if t['format'] == 'A' else 'v2 letter scratchpad'}, seed {t['seed']})")
    cfg["conditions"] = conds; cfg["students"] = students; cfg["key_contrasts"] = contrasts
    cfg["require_base_first"] = "base" in conds
    cfg["smoke"] = {"rows_per_condition": 2}
    cfg["runtime"] = {"assumed_seconds_per_episode": 60.0}
    for k in ("reuse", "reference_lines"):
        cfg.pop(k, None)
    cfg["output_dir"] = E["out"].format(rows=rows, bb=bb, seedtag=seedtag)
    protos = {c: ("v1" if c == "base" else students[c]["protocol"]) for c in conds}
    p = os.path.join(B["bundle"], E["cfg_dir"], f"rebuttal_official{rows}_{bb}{seedtag}.yaml")
    header = (f"# REBUTTAL (2026-11-10): generated by stage2/rebuttal/make_configs.py from {os.path.basename(E['src'])}: first {rows} official rows,\n"
              f"# backbone {spec['display']}, conditions {conds}.\n")
    dump(p, cfg, header, dry)
    return {"config": p, "output_dir": os.path.join(B["bundle"], cfg["output_dir"]), "conditions": conds, "protocols": protos}


EVAL_BUILDERS = {"circuit": circuit_eval_config, "movie": movie_eval_config, "word": word_eval_config}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True, choices=sorted(BUNDLES))
    ap.add_argument("--backbone", nargs="+", default=["qwen3_8b", "llama31_8b"], choices=sorted(BACKBONES))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    plan = {}
    for bb in args.backbone:
        tr = training_configs(args.bundle, bb, args.dry_run)
        ev = EVAL_BUILDERS[args.bundle](bb, tr, args.dry_run)
        plan[bb] = {"trainings": tr, "eval": ev}
    if not args.dry_run:
        p = os.path.join(ROOT, "rebuttal", f"plan_{args.bundle}.yaml")
        with open(p, "w") as f:
            yaml.safe_dump(plan, f, sort_keys=False, width=160)
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
