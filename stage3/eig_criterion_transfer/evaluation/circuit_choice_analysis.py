"""Diagnostic for the held-out CIRCUIT ranking results: where in the episode does a condition lose (norm regret / EIG rank of the chosen
candidate by history length) and what does it prefer (number of 1s in the queried input, input pattern already tested on any circuit,
circuit already queried) compared with the EIG-best candidate and a uniform-random pick.  Reads the stored per-example logits.

    python evaluation/circuit_choice_analysis.py --config configs/eval/circuit_pilot_joint.yaml --out docs/circuit_choice_analysis_rows100.md"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics as st
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE3B = os.path.abspath(os.path.join(HERE, ".."))
PAT = re.compile(r"([ABC])\((\d),\s*(\d),\s*(\d)\)")
HPAT = re.compile(r"<action>([ABC])\((\d),(\d),(\d)\)</action>\s*->\s*(\d)")


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(STAGE3B, p)


def feats(e, i):
    m = PAT.search(e["candidates"][i]["payload"])
    circ, trip = m.group(1), (m.group(2), m.group(3), m.group(4))
    H = [(h[0], (h[1], h[2], h[3])) for h in HPAT.findall(e["history"].replace(" ", ""))]
    return {"ones": sum(int(x) for x in trip), "input_seen": float(any(t == trip for _, t in H)), "circ_seen": float(any(c == circ for c, _ in H))}


def bucket(n):
    return "turn 0" if n == 0 else ("history 1-5" if n <= 5 else "history > 5")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(resolve(args.config)))
    bname = [b for b, s in cfg["banks"].items() if s.get("primary")][0]
    spec = cfg["banks"][bname]
    assert spec.get("task", cfg["task"]) == "circuit"
    bank = {}
    for line in open(resolve(spec["path"])):
        e = json.loads(line)
        if spec.get("rows") is not None and e["row_idx"] >= spec["rows"]:
            continue
        bank[(e["example_id"], e["policy"])] = e
    conds = args.conditions.split(",") if args.conditions else list(cfg["conditions"])
    out_root = resolve(cfg["output_dir"])
    buckets = ["turn 0", "history 1-5", "history > 5"]
    L = [f"# Circuit choice analysis: {cfg['experiment_name']}", "", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} from `{os.path.relpath(out_root, STAGE3B)}/{bname}/<condition>.jsonl` "
         f"and `{spec['path']}` (rows < {spec.get('rows', 'all')}); contrast examples only.  'ones' = number of 1s in the queried input; 'input seen' = the input pattern was already "
         "queried on any circuit; 'circuit seen' = that circuit was already queried.  EIG-best = the reference-optimal candidate of the same set; random = mean over the 8 candidates.", ""]
    # reference rows
    ref = {b: {"eig_best": [], "random": [], "n": 0} for b in buckets}
    for e in bank.values():
        if e["low_contrast"]:
            continue
        b = bucket(e["n_history"])
        g = e["eig_raw"]
        best = max(range(8), key=lambda i: g[i])
        ref[b]["eig_best"].append(feats(e, best))
        ref[b]["random"].append({k: st.mean(feats(e, i)[k] for i in range(8)) for k in ("ones", "input_seen", "circ_seen")})
        ref[b]["n"] += 1
    L += ["## Chosen-candidate features and loss by history length", "", "| Condition | bucket | n | norm regret ↓ | EIG rank of choice (0 = best) ↓ | ones (chosen / EIG-best / random) | input seen (chosen / EIG-best / random) | circuit seen (chosen / EIG-best / random) |",
          "|---|---|---:|---:|---:|---|---|---|"]
    for c in conds:
        p = os.path.join(out_root, bname, f"{c}.jsonl")
        if not os.path.exists(p):
            L.append(f"| {cfg['conditions'][c].get('display', c)} | – | – | missing | | | | |")
            continue
        acc = {b: {"nr": [], "rank": [], "ones": [], "input_seen": [], "circ_seen": []} for b in buckets}
        for line in open(p):
            r = json.loads(line)
            e = bank.get((r["example_id"], r.get("policy")))
            if e is None or e["low_contrast"]:
                continue
            z = r["z"]
            ch = max(range(8), key=lambda i: z[i])
            g = e["eig_raw"]
            gmax, gmin = max(g), min(g)
            order = sorted(range(8), key=lambda i: -g[i])
            a = acc[bucket(e["n_history"])]
            a["nr"].append((gmax - g[ch]) / (gmax - gmin))
            a["rank"].append(order.index(ch))
            f = feats(e, ch)
            for k in ("ones", "input_seen", "circ_seen"):
                a[k].append(f[k])
        for b in buckets:
            a = acc[b]
            if not a["nr"]:
                continue
            rb, rr = ref[b]["eig_best"], ref[b]["random"]
            fm = lambda k: f"{st.mean(a[k]):.2f} / {st.mean(x[k] for x in rb):.2f} / {st.mean(x[k] for x in rr):.2f}"  # noqa: E731
            L.append(f"| {cfg['conditions'][c].get('display', c)} | {b} | {len(a['nr'])} | {st.mean(a['nr']):.3f} | {st.mean(a['rank']):.2f} | {fm('ones')} | {fm('input_seen')} | {fm('circ_seen')} |")
    # turn-0 EIG by ones
    agg = {}
    for e in bank.values():
        if e["n_history"] != 0:
            continue
        for i in range(8):
            agg.setdefault(feats(e, i)["ones"], []).append(e["eig_raw"][i])
    L += ["", "Turn-0 mean reference EIG (bits) by number of 1s in the queried input: " + ", ".join(f"{o} ones {st.mean(v):.3f}" for o, v in sorted(agg.items())) + ".", ""]
    os.makedirs(os.path.dirname(os.path.abspath(resolve(args.out))), exist_ok=True)
    open(resolve(args.out), "w").write("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
