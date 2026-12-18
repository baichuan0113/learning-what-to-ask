"""Stage 3b evaluator: every condition (base / trained rankers / zero-training Track C and Stage-2 adapters) on the SAME frozen
ranking examples (held-out official bank + the source validation banks), one forward pass per example, metrics, paired
episode-clustered bootstrap contrasts and the shortcut variants (plan sections 16-18, 20-21).

    python evaluation/evaluate_ranker.py --config configs/eval/circuit_pilot.yaml [--conditions base,soft_eig] [--banks heldout]

Outputs <output_dir>/<bank>/<condition>[.<variant>].jsonl (per-example logits + metrics), results.json, results.md."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE3B = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, os.path.join(STAGE3B, "build"), os.path.join(STAGE3B, "training")):
    if p not in sys.path:
        sys.path.insert(0, p)
from loss import candidate_logits  # noqa: E402
from metrics import aggregate, per_example_metrics  # noqa: E402
from paired_stats import clustered_paired_bootstrap  # noqa: E402
from ranking_data import PAD_TOKEN, candidate_token_ids, render_chat, sha256_file  # noqa: E402
from s3b_common import K, LETTERS, NO_HISTORY, TASK_NAMES, TIE_TOL, render_candidates, render_prompt, rng_for  # noqa: E402

VARIANTS = ("none", "permuted", "no_task_name", "no_history", "anon_payload")
METRIC_KEYS = ("norm_regret", "top1", "ndcg", "pairwise", "raw_regret", "kl")


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(STAGE3B, p)


def variant_example(ex: dict, variant: str, seed: int) -> dict:
    """The same example under a shortcut variant: returns a copy with 'prompt', 'eig_raw', 'teacher_soft' consistent with the
    (possibly permuted) candidate order; 'perm' maps new position -> original position."""
    out = dict(ex)
    perm = list(range(K))
    payloads = [c["payload"] for c in ex["candidates"]]
    task_text, hist = ex["public_state"], ex["history"]
    if variant == "permuted":
        perm = [int(i) for i in rng_for(seed, "eval-perm", ex["example_id"]).permutation(K)]
        payloads = [payloads[i] for i in perm]
        out["eig_raw"] = [ex["eig_raw"][i] for i in perm]
        out["teacher_soft"] = [ex["teacher_soft"][i] for i in perm]
    elif variant == "no_task_name":
        for name in TASK_NAMES.values():
            task_text = re.sub(re.escape(name), "this task", task_text, flags=re.IGNORECASE)
    elif variant == "no_history":
        hist = NO_HISTORY
    elif variant == "anon_payload":
        payloads = [f"Option {k + 1}" for k in range(K)]
    out["prompt"] = render_prompt(task_text, hist, payloads) if variant != "none" else ex["prompt"]
    out["perm"] = perm
    return out


def load_bank(path: str, rows: int = None) -> List[dict]:
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if rows is not None and "row_idx" in r and int(r["row_idx"]) >= rows:
                    continue
                out.append(r)
    return out


@torch.no_grad()
def run_condition(model, tok, cand_ids, examples: List[dict], variant: str, seed: int, batch_size: int, task: str, device: str) -> List[dict]:
    res = []
    exs = [variant_example(e, variant, seed) for e in examples]
    order = sorted(range(len(exs)), key=lambda i: len(exs[i]["prompt"]))     # length-sorted batches
    for s in range(0, len(order), batch_size):
        idx = order[s: s + batch_size]
        texts = [render_chat(tok, exs[i]["prompt"]) for i in idx]
        enc = tok(texts, add_special_tokens=False, padding=True, return_tensors="pt").to(device)
        last = enc["attention_mask"].sum(1) - 1
        out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        z = candidate_logits(out.logits.float(), last, cand_ids).cpu().numpy()
        for row, i in enumerate(idx):
            e = exs[i]
            m = per_example_metrics(z[row], e["eig_raw"], TIE_TOL[task], e["teacher_soft"])
            chosen_orig = e["perm"][m["chosen"]]
            res.append({"example_id": e["example_id"], "episode": e["source_episode_id"], "policy": e.get("policy"), "low_contrast": bool(e["low_contrast"]),
                        "turn_index": e["turn_index"], "z": [float(x) for x in z[row]], "chosen_letter": LETTERS[m["chosen"]], "chosen_orig_position": int(chosen_orig), **m})
    res.sort(key=lambda r: r["example_id"])
    return res


def load_model(cfg, adapter, device):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(cfg["model_name_or_path"], dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, resolve(adapter), is_trainable=False)
    return model.to(device).eval()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--conditions", default=None)
    ap.add_argument("--banks", default=None)
    ap.add_argument("--variants", default=None, help="comma list; restricts the shortcut variants run on the primary bank (default: all in the config)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None, help="debug: first N examples per bank")
    ap.add_argument("--summarize-only", action="store_true", dest="summarize_only", help="rebuild results.json/.md from the existing per-condition files")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    task = cfg["task"]
    out_root = resolve(cfg["output_dir"])
    os.makedirs(out_root, exist_ok=True)
    seed = int(cfg.get("seed", 0))
    conds = args.conditions.split(",") if args.conditions else list(cfg["conditions"])
    banks = args.banks.split(",") if args.banks else list(cfg["banks"])
    if args.summarize_only:
        summarize(cfg, out_root, banks, seed)
        return 0
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model_name_or_path"], local_files_only=True)
    tok.pad_token = PAD_TOKEN
    tok.padding_side = "right"
    cand_ids = candidate_token_ids(tok)
    data = {}
    for b in banks:
        spec = cfg["banks"][b]
        rows = load_bank(resolve(spec["path"]), spec.get("rows"))
        if args.limit:
            rows = rows[: args.limit]
        data[b] = rows
        print(f"bank {b}: {len(rows)} examples from {spec['path']} (rows<{spec.get('rows')}) sha256 {sha256_file(resolve(spec['path']))[:12]}", flush=True)
    t0 = time.time()
    for c in conds:
        spec = cfg["conditions"][c]
        adapter = spec.get("adapter")
        if adapter and not os.path.exists(os.path.join(resolve(adapter), "adapter_model.safetensors")):
            print(f"SKIP {c}: adapter missing ({adapter})", flush=True)
            continue
        model = load_model(cfg, adapter, args.device)
        for b in banks:
            bank_task = cfg["banks"][b].get("task", task)
            variants = list(cfg.get("variants", ["none"])) if (cfg["banks"][b].get("primary") and c in cfg.get("variant_conditions", [])) else ["none"]
            if args.variants:
                variants = [v for v in variants if v in args.variants.split(",")]
            for v in variants:
                path = os.path.join(out_root, b, f"{c}{'' if v == 'none' else '.' + v}.jsonl")
                if os.path.exists(path):
                    print(f"  {c} / {b} / {v}: exists -> skip", flush=True)
                    continue
                res = run_condition(model, tok, cand_ids, data[b], v, seed, int(cfg.get("batch_size", 8)), bank_task, args.device)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path + ".tmp", "w") as f:
                    for r in res:
                        f.write(json.dumps(r) + "\n")
                os.replace(path + ".tmp", path)
                prim = [r for r in res if not r["low_contrast"]]
                a = aggregate(prim)
                print(f"  [{time.strftime('%H:%M:%S')}] {c} / {b} / {v}: n={a['n']} top1={a['top1']:.3f} norm_regret={a['norm_regret']:.3f} ndcg={a['ndcg']:.3f} pairwise={a['pairwise']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        del model
        torch.cuda.empty_cache()
    summarize(cfg, out_root, banks, seed)
    return 0


def read_results(path, bank_rows=None, task=None, variant="none", seed=0):
    """Stored per-example rows; when bank_rows is given the metrics are RECOMPUTED from the stored logits z and the bank EIG."""
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if bank_rows is None:
        return rows
    by_id = {(e["example_id"], e.get("policy")): e for e in bank_rows}
    out = []
    for r in rows:
        e = by_id.get((r["example_id"], r.get("policy")))
        if e is None:
            out.append(r)
            continue
        ev = variant_example(e, variant, seed) if variant != "none" else dict(e, perm=list(range(K)))
        m = per_example_metrics(r["z"], ev["eig_raw"], TIE_TOL[task], ev["teacher_soft"])
        out.append({**r, **m, "chosen_letter": LETTERS[m["chosen"]], "chosen_orig_position": int(ev["perm"][m["chosen"]])})
    return out


def summarize(cfg, out_root, banks, seed):
    """results.json + results.md over whatever condition files exist (re-runnable)."""
    R = {"task": cfg["task"], "banks": {}, "contrasts": {}, "variants": {}, "config": cfg["experiment_name"]}
    L = [f"# Stage 3b evaluation: {cfg['experiment_name']}", "", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')}.  Primary metrics exclude low-contrast sets "
         "(EIG spread < tol); 'chance_top1' = mean fraction of tied-optimal candidates.  Paired contrasts: episode-clustered bootstrap, 10,000 resamples, seed 0.", ""]
    for b in banks:
        spec = cfg["banks"][b]
        R["banks"][b] = {}
        bank_rows = load_bank(resolve(spec["path"]), spec.get("rows"))
        btask = spec.get("task", cfg["task"])
        L += [f"## Bank `{b}` ({spec['path']}{', rows < ' + str(spec['rows']) if spec.get('rows') else ''})", "",
              "| Condition | n (primary) | Top-1 ↑ | norm regret ↓ | NDCG@8 ↑ | pairwise ↑ | raw regret ↓ | KL ↓ | chance Top-1 | n low-contrast (Top-1 there) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        per_cond = {}
        for c in cfg["conditions"]:
            res = read_results(os.path.join(out_root, b, f"{c}.jsonl"), bank_rows, btask, "none", seed)
            if res is None:
                continue
            prim = [r for r in res if not r["low_contrast"]]
            low = [r for r in res if r["low_contrast"]]
            a = aggregate(prim)
            by_policy = {p: aggregate([r for r in prim if r.get("policy") == p]) for p in sorted(set(r.get("policy") for r in prim))}
            per_cond[c] = {(r["example_id"], r.get("policy")): r for r in prim}       # eig / random rollouts share turn/set indices
            R["banks"][b][c] = {"primary": a, "by_policy": by_policy, "n_low_contrast": len(low), "low_contrast_top1": aggregate(low)["top1"] if low else None,
                                "chosen_letter_shares": {Lt: sum(r["chosen_letter"] == Lt for r in res) / max(1, len(res)) for Lt in LETTERS}}
            L.append(f"| {cfg['conditions'][c].get('display', c)} | {a['n']} | {a['top1']:.3f} | {a['norm_regret']:.3f} | {a['ndcg']:.3f} | {a['pairwise']:.3f} | {a['raw_regret']:.4f} | {a['kl']:.3f} | {a['chance_top1']:.3f} | {len(low)} ({aggregate(low)['top1']:.3f}) |" if low else
                     f"| {cfg['conditions'][c].get('display', c)} | {a['n']} | {a['top1']:.3f} | {a['norm_regret']:.3f} | {a['ndcg']:.3f} | {a['pairwise']:.3f} | {a['raw_regret']:.4f} | {a['kl']:.3f} | {a['chance_top1']:.3f} | 0 |")
        pols = sorted({p for c in per_cond for r in per_cond[c].values() for p in [r.get("policy")]})
        if len(pols) > 1:
            L += ["", "By history policy (norm regret / Top-1):", ""]
            L += ["| Condition | " + " | ".join(pols) + " |", "|---|" + "---:|" * len(pols)]
            for c in per_cond:
                bp = R["banks"][b][c]["by_policy"]
                L.append(f"| {c} | " + " | ".join(f"{bp[p]['norm_regret']:.3f} / {bp[p]['top1']:.3f}" for p in pols) + " |")
        # contrasts
        rows_c = []
        for pair in cfg.get("contrasts", []):
            bb, aa = pair[0], pair[1]
            if bb not in per_cond or aa not in per_cond:
                continue
            common = sorted(set(per_cond[bb]) & set(per_cond[aa]))
            entry = {}
            for k in ("norm_regret", "top1", "ndcg", "pairwise"):
                diffs = [per_cond[bb][i][k] - per_cond[aa][i][k] for i in common]
                cl = [per_cond[bb][i]["episode"] for i in common]
                entry[k] = clustered_paired_bootstrap(diffs, cl, 10000, seed)
            R["contrasts"].setdefault(b, {})[f"{bb} - {aa}"] = entry
            rows_c.append((bb, aa, entry))
        if rows_c:
            L += ["", "Paired contrasts (B − A; mean [95 % CI], bootstrap p; episodes as clusters):", "",
                  "| B − A | n ex / episodes | Δ norm regret | Δ Top-1 | Δ NDCG | Δ pairwise |", "|---|---:|---|---|---|---|"]
            for bb, aa, e in rows_c:
                f = lambda k: f"{e[k]['mean']:+.3f} [{e[k]['ci'][0]:+.3f}, {e[k]['ci'][1]:+.3f}] p={e[k]['p']:.3g}"  # noqa: E731
                L.append(f"| {bb} − {aa} | {e['norm_regret']['n_examples']} / {e['norm_regret']['n_clusters']} | {f('norm_regret')} | {f('top1')} | {f('ndcg')} | {f('pairwise')} |")
        # variants (shortcut tests) on the primary bank
        if spec.get("primary"):
            vrows = []
            for c in cfg.get("variant_conditions", []):
                base_res = per_cond.get(c)
                if not base_res:
                    continue
                for v in cfg.get("variants", []):
                    if v == "none":
                        continue
                    res = read_results(os.path.join(out_root, b, f"{c}.{v}.jsonl"), bank_rows, btask, v, seed)
                    if res is None:
                        continue
                    prim = [r for r in res if not r["low_contrast"]]
                    a = aggregate(prim)
                    extra = ""
                    if v == "permuted":
                        agree = np.mean([r["chosen_orig_position"] == base_res[(r["example_id"], r.get("policy"))]["chosen"] for r in prim if (r["example_id"], r.get("policy")) in base_res])
                        extra = f"same payload chosen as unpermuted: {agree:.3f}"
                    R["variants"].setdefault(c, {})[v] = {"primary": a, "note": extra}
                    vrows.append(f"| {c} | {v} | {a['top1']:.3f} | {a['norm_regret']:.3f} | {a['ndcg']:.3f} | {a['pairwise']:.3f} | {extra} |")
            if vrows:
                L += ["", "Shortcut / leakage variants (primary bank):", "", "| Condition | variant | Top-1 | norm regret | NDCG | pairwise | note |", "|---|---|---:|---:|---:|---:|---|"] + vrows
        L.append("")
    with open(os.path.join(out_root, "results.json"), "w") as f:
        json.dump(R, f, indent=1)
    with open(os.path.join(out_root, "results.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
