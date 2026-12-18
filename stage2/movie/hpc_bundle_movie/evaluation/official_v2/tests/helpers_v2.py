"""v2 mock policies (belief scratchpad) and a test-config writer; the mock model / tokenizer come from helpers.py."""
from __future__ import annotations

import json
import os

import numpy as np

from conftest import BUNDLE, TEST_PARTICLES, TEST_ROWS  # noqa: F401  (sets sys.path)
from helpers import make_fake_student  # noqa: F401

from movie_task import normalize_title
from sft_format import config_message, question_text, recommend_text
from sft_format_v2 import belief_text, final_turn_v2, scores_from_belief, scores_text

SMOKE_LINE = "format smoke-test    = PASS {'first_question': 8, 'mid_question': 8, 'final_recommendation': 8}"


def make_policy_v2(episodes, prompts_v2, consistent=True, belief=None, with_belief=True):
    """Scripted v2 policy.  Question turns: <belief> + a valid distinct pair (turn t -> pair (2t, 2t+1); turn 8 = a
    repeat of turn 1).  Final: <belief> + <scores> (from the written belief) + <recommend> of the argmax of the scores
    (consistent=True) or of the argmin (consistent=False).  Episodes sharing a public configuration are served in list
    order per configuration (cursor advanced at each final), as in helpers.make_policy."""
    by_cfg: dict = {}
    for e in episodes:
        by_cfg.setdefault(config_message(e["public"]), []).append(e)
    cursor = {k: 0 for k in by_cfg}
    b = list(belief or [0.45] * 8)

    def policy(messages):
        key = messages[1]["content"]
        group = by_cfg[key]
        ep = group[cursor[key] % len(group)]
        pub = ep["public"]
        seen = [normalize_title(t) for t in pub["seen_movies_names"]]
        unseen = [normalize_title(t) for t in pub["unseen_movies_names"]]
        if messages[-1]["content"] == prompts_v2["last_turn"]:
            cursor[key] += 1
            sc = scores_from_belief(b, pub["unseen_movies_attribute_scores"])
            k = int(np.argmax(sc)) if consistent else int(np.argmin(sc))
            if with_belief:
                return belief_text(b) + "\n" + scores_text(unseen, sc) + "\n" + recommend_text(unseen[k])
            return recommend_text(unseen[k])
        t = (len(messages) - 2) // 2
        i, j = (1, 0) if t == 8 else (2 * t, 2 * t + 1)
        q = question_text(seen[i], seen[j])
        return (belief_text(b) + "\n" + q) if with_belief else q
    return policy


def write_gate_test_config(cfg, out_dir, students_root, n_rows=TEST_ROWS, n_particles=TEST_PARTICLES):
    """Config copy: 3 synthetic rows, fake students for every declared student (adapter_config r=32, dummy weights,
    COMPLETE report, tokenizer dir), output_dir, small posterior."""
    import yaml
    c = {k: v for k, v in cfg.items() if not k.startswith("_")}
    c["rows"] = dict(cfg["rows"], limit=n_rows)
    c["expected_rows"] = n_rows
    c["students"] = {}
    for cond, s in cfg["students"].items():
        s = dict(s)
        name = os.path.basename(os.path.dirname(s["adapter"]))
        d = make_fake_student(students_root, name)
        s.update({"adapter": os.path.join(d, "adapter_final"), "training_report": os.path.join(d, "training_report.md"),
                  "training_tokenizer": os.path.join(d, "tokenizer")})
        c["students"][cond] = s
    c["output_dir"] = out_dir
    c["diagnostics"] = dict(cfg["diagnostics"], n_particles=n_particles)
    path = os.path.join(students_root, "gate_test_config.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(c, f, sort_keys=False, allow_unicode=True)
    return path, c
