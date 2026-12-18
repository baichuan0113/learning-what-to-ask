"""Stage 3b report (plan sections 26-27): Table 1 (source validation manipulation check), Table 2 (held-out criterion transfer),
Table 3 (paired contrasts), shortcut diagnostics and the interpretation case, from an evaluation's results.json.

    python evaluation/report.py --config configs/eval/circuit_pilot.yaml --out docs/pilot_report.md"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE3B = os.path.abspath(os.path.join(HERE, ".."))


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(STAGE3B, p)


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    R = json.load(open(os.path.join(resolve(cfg["output_dir"]), "results.json")))
    disp = {c: v.get("display", c) for c, v in cfg["conditions"].items()}
    primary = [b for b, s in cfg["banks"].items() if s.get("primary")]
    source = [b for b in cfg["banks"] if b not in primary]
    L = [f"# {args.title or 'Stage 3b report: ' + cfg['experiment_name']}", "",
         f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} from `{os.path.relpath(resolve(cfg['output_dir']), STAGE3B)}/results.json`.  Metrics on the contrast "
         "examples (EIG spread >= 1e-3); Top-1 is tie-aware; normalized EIG regret = (g_max - g_chosen) / (g_max - g_min) is the primary cross-task metric; "
         "NDCG@8 on min-max EIG relevance; pairwise = fraction of candidate pairs (|dEIG| > tol) ordered like the EIG.  Paired contrasts: episode-clustered "
         "bootstrap (10,000 resamples), 95 % percentile CI, two-sided bootstrap p.", ""]
    # Table 1
    if source:
        L += ["## Table 1 — source validation manipulation check (plan section 20)", "",
              "| Model | " + " | ".join(f"{b}: norm regret ↓ / Top-1 ↑ / NDCG ↑ / max letter share" for b in source) + " |", "|---|" + "---|" * len(source)]
        for c in cfg["conditions"]:
            cells = []
            for b in source:
                e = R["banks"].get(b, {}).get(c)
                cells.append("–" if not e else f"{f3(e['primary']['norm_regret'])} / {f3(e['primary']['top1'])} / {f3(e['primary']['ndcg'])} / {f3(max(e['chosen_letter_shares'].values()))}")
            L.append(f"| {disp[c]} | " + " | ".join(cells) + " |")
        L.append("")
    # Table 2
    for b in primary:
        L += [f"## Table 2 — held-out EIG criterion transfer on `{b}` (rows < {cfg['banks'][b].get('rows', 'all')})", "",
              "| Model | n | Top-1 ↑ | norm regret ↓ | NDCG@8 ↑ | pairwise ↑ | raw regret ↓ | EIG-history states: norm regret | random-history states: norm regret | max letter share |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for c in cfg["conditions"]:
            e = R["banks"].get(b, {}).get(c)
            if not e:
                continue
            p = e["primary"]
            bp = e["by_policy"]
            L.append(f"| {disp[c]} | {p['n']} | {f3(p['top1'])} | {f3(p['norm_regret'])} | {f3(p['ndcg'])} | {f3(p['pairwise'])} | {p['raw_regret']:.4f} | "
                     f"{f3(bp.get('eig', {}).get('norm_regret'))} | {f3(bp.get('random', {}).get('norm_regret'))} | {f3(max(e['chosen_letter_shares'].values()))} |")
        base = R["banks"].get(b, {}).get("base")
        if base:
            L += ["", f"Chance Top-1 on this bank (mean fraction of tied-optimal candidates): {f3(base['primary']['chance_top1'])}; low-contrast sets excluded: {base['n_low_contrast']}.", ""]
        # Table 3
        C = R["contrasts"].get(b, {})
        if C:
            L += [f"## Table 3 — paired contrasts on `{b}` (B − A)", "", "| B − A | examples / episodes | Δ norm regret ↓ | Δ Top-1 ↑ | Δ NDCG ↑ | Δ pairwise ↑ |", "|---|---:|---|---|---|---|"]
            for name, e in C.items():
                f = lambda k: f"{e[k]['mean']:+.3f} [{e[k]['ci'][0]:+.3f}, {e[k]['ci'][1]:+.3f}] (p {e[k]['p']:.3g})"  # noqa: E731
                L.append(f"| {name} | {e['norm_regret']['n_examples']} / {e['norm_regret']['n_clusters']} | {f('norm_regret')} | {f('top1')} | {f('ndcg')} | {f('pairwise')} |")
            L.append("")
        # shortcut diagnostics
        if R.get("variants"):
            L += ["## Shortcut / leakage diagnostics (plan section 21)", "", "| Model | variant | Top-1 | norm regret | NDCG | pairwise | note |", "|---|---|---:|---:|---:|---:|---|"]
            for c, vs in R["variants"].items():
                for v, e in vs.items():
                    p = e["primary"]
                    L.append(f"| {disp.get(c, c)} | {v} | {f3(p['top1'])} | {f3(p['norm_regret'])} | {f3(p['ndcg'])} | {f3(p['pairwise'])} | {e.get('note', '')} |")
            L.append("")
        # interpretation (plan section 27)
        def ok(name, key="norm_regret", sign=-1):
            e = C.get(name)
            return None if not e else (e[key]["mean"] * sign > 0 and (e[key]["ci"][1] < 0 if sign < 0 else e[key]["ci"][0] > 0))
        # condition roles: letter-only runs use soft_eig / shuffled_eig / hard_eig, option-1 runs use joint_soft / joint_shuffled / joint_hard
        role = {}
        for cname in cfg["conditions"]:
            for r_, names in (("soft", ("soft_eig", "joint_soft")), ("shuffled", ("shuffled_eig", "joint_shuffled")), ("hard", ("hard_eig", "joint_hard"))):
                if cname in names:
                    role[r_] = cname
        S, SH, H = role.get("soft", "soft_eig"), role.get("shuffled", "shuffled_eig"), role.get("hard", "hard_eig")
        sb, ss, sh, hb = ok(f"{S} - base"), ok(f"{S} - {SH}"), ok(f"{S} - {H}"), ok(f"{H} - base")
        src_ok = all((R["banks"].get(b2, {}).get(S, {}).get("primary", {}).get("norm_regret", 1) < R["banks"].get(b2, {}).get("base", {}).get("primary", {}).get("norm_regret", 0)) for b2 in source if S in R["banks"].get(b2, {}))
        def worse(name, key="norm_regret"):  # Soft significantly WORSE than the comparator (95 % CI of the regret difference above 0)
            e = C.get(name)
            return bool(e) and e[key]["ci"][0] > 0
        if sb is None:
            case = "no Soft-EIG result yet"
        elif not src_ok:
            case = "E: source-task ranking not learned in-domain -> the held-out result is uninterpretable"
        elif sb and ss:
            case = "A: Soft-EIG beats Base AND Shuffled on the held-out task (95 % CI of both regret differences below 0) -> evidence of EIG-criterion transfer" + (" ; B: also beats Hard-EIG" if sh else "")
        elif sb and not ss:
            case = "C: Soft-EIG beats Base but not Shuffled" + (" (Hard-EIG beats Base too)" if hb else "") + " -> generic ranking / format training rather than EIG-specific transfer"
        else:
            case = "D: source ranking learned, held-out transfer null (Soft-EIG does not beat Base) -> the information-value criterion stays task-specific under two-source training"
            neg = [n for n, w in ((f"Base", worse(f"{S} - base")), (f"Shuffled", worse(f"{S} - {SH}"))) if w]
            if neg:
                case += "; NEGATIVE transfer: Soft-EIG is significantly worse than " + " and ".join(neg) + " on held-out regret"
        L += ["## Interpretation (plan section 27 rules, applied mechanically)", "", f"Case {case}.", "",
              "Limits (amendment 6): this tests valuation among 8 given legal actions only; the free-form Stage 3a negative (repetition beyond the source horizon, "
              "no read-out) stands regardless; one seed per condition; the preliminary bank is rows 0-99 of one held-out task.", ""]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, "w").write("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
