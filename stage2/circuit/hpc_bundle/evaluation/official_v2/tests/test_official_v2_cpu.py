"""CPU tests of the v2 evaluator pieces (protocol split, metrics aggregation, pairwise comparison, gate verdict)."""
import json
import os
import sys

import numpy as np
import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.abspath(os.path.join(HERE, ".."))
BUNDLE = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for p in (V2, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

from v2_protocol import classify_query_v2, score_final_v2  # noqa: E402
from metrics_v2 import aggregate, per_inventory  # noqa: E402
from compare_multi_conditions import compare_pair  # noqa: E402
from gate_verdict import evaluate_gate  # noqa: E402
from loader_v2 import budgets_of, conditions_of, protocol_of  # noqa: E402

BELIEF = "<belief>" + ", ".join(["0.50"] * 24) + "</belief>"


def test_classify_query_v2_strips_belief():
    cls = classify_query_v2(BELIEF + "\n<query>A(0,1,0)</query>", {}, np.full(24, 0.5))
    assert cls["valid"] and cls["action_id"] == 2 and cls["belief_ok"] and cls["belief_mae_exact"] == 0.0
    cls = classify_query_v2("<query>A(0,1,0)</query>", {}, np.full(24, 0.5))          # no belief: still a valid query
    assert cls["valid"] and not cls["belief_ok"] and not cls["belief_present"]
    cls = classify_query_v2("<belief>x</belief>\n<query>A(0,1,0)</query>", {}, None)   # malformed belief, valid action
    assert cls["valid"] and cls["belief_present"] and not cls["belief_ok"]
    cls = classify_query_v2(BELIEF + " and some prose <query>A(0,1,0)</query>", {}, None)
    assert not cls["valid"]


def test_score_final_v2():
    theta = np.array([int(c) for c in "0" * 12 + "1" * 12], dtype=np.uint8)
    b = "<belief>" + ", ".join(["0.00"] * 12 + ["1.00"] * 12) + "</belief>"
    fin = score_final_v2(b + "\n<guess>" + "0" * 12 + "1" * 12 + "</guess>", theta, np.array([0.0] * 12 + [1.0] * 12))
    assert fin["success_at_18"] and fin["final_belief_ok"] and fin["guess_consistent_with_belief"] and fin["final_belief_mae_exact"] == 0.0
    fin = score_final_v2("<guess>" + "1" * 24 + "</guess>", theta, None)
    assert fin["final_parse_success"] and not fin["success_at_18"] and fin["guess_consistent_with_belief"] is None


def _rec(i, success, v2=True, inv=(3, 3, 0)):
    turns = [{"turn": t + 1, "raw_model_output": "", "parsed_query": "A(0,0,0)", "action_id": t, "valid": True, "repeated": False,
              "lenient_query_found": True, "environment_answer": 0, "feedback": "0", "exact_selected_eig": 1.0, "exact_max_eig": 1.0,
              "eig_regret": 0.0, "eig_optimal": True, "n_tied_optimal_actions": 1, "version_space_before": 5, "version_space_after": 3,
              "prompt_tokens": 10, "new_tokens": 5, "truncated": False,
              **({"belief_ok": True, "belief_present": True, "belief_values": [0.5] * 24, "belief_mae_exact": 0.1} if v2 else {})}
             for t in range(18)]
    return {"schema_version": "circuit_llm_eval_v1", "model_condition": "x", "protocol": "v2" if v2 else "v1", "official_row_idx": i,
            "official_key": i, "inventory": list(inv), "query_budget": 18, "turns": turns, "raw_final_output": "", "final_prompt_tokens": 1,
            "final_new_tokens": 1, "final_truncated": False, "parsed_final_guess": "0" * 24, "final_parse_success": True,
            "lenient_guess_found": True, "theta_star": "0" * 24, "success_at_18": bool(success), "bit_accuracy_at_18": 1.0 if success else 0.5,
            "version_space_size_final": 1, "wall_time_s": 1.0,
            **({"final_belief_ok": True, "final_belief_present": True, "final_belief_values": [0.0] * 24, "final_belief_mae_exact": 0.05,
                "guess_consistent_with_belief": True, "guess_belief_n_disagree": 0, "guess_belief_n_undetermined": 0} if v2 else {})}


def test_aggregate_and_compare():
    a = [_rec(i, i % 2 == 0, v2=False) for i in range(20)]
    b = [_rec(i, i % 4 != 3, v2=True) for i in range(20)]
    agg = aggregate(b)
    assert abs(agg["success_at_18"] - 0.75) < 1e-9 and agg["belief_ok_rate_queries"] == 1.0 and abs(agg["mean_final_belief_mae"] - 0.05) < 1e-9
    assert "belief_ok_rate_queries" not in aggregate(a)
    pi = per_inventory(b)
    assert "3/3/0" in pi and pi["overall"]["n_episodes"] == 20
    cmp = compare_pair(a, b, 200, 0)
    assert cmp["counts"]["n"] == 20 and abs(cmp["bootstrap"]["success_diff_student_minus_base"]["mean"] - 0.25) < 1e-9


def test_gate_verdict_rule(tmp_path):
    cfg = {"experiment_name": "t", "gate": {"primary": "v2a", "pairs": [["v2a", "v1a"], ["v2b", "v1b"]], "min_belief_ok": 0.95, "min_final_parse": 0.95,
                                            "max_success_drop": 0.10}, "students": {c: {"adapter": "x", "training_report": "x", "training_tokenizer": "x", "display": c}
                                                                                    for c in ("v2a", "v1a", "v2b", "v1b")}}
    def cond(s, b=1.0, f=1.0):
        return {"overall": {"success_at_18": s, "belief_ok_rate_queries": b, "final_parse_success_rate": f}}
    overall = {"n_rows": 200, "rows": {"source": "synthetic_test"}, "conditions": {"v2a": cond(0.90), "v1a": cond(0.92), "v2b": cond(0.30, b=0.5), "v1b": cond(0.5)}}
    comps = {"v2a_vs_v1a": {"bootstrap": {"success_diff_student_minus_base": {"mean": -0.02, "ci_low": -0.05, "ci_high": 0.01}}, "mcnemar_exact": {"p_value": 0.5}},
             "v2b_vs_v1b": {"bootstrap": {"success_diff_student_minus_base": {"mean": -0.2, "ci_low": -0.3, "ci_high": -0.1}}, "mcnemar_exact": {"p_value": 0.01}}}
    res = evaluate_gate(cfg, overall, comps)
    assert res["verdict"] == "PASS" and res["pairs"][0]["pass"] and not res["pairs"][1]["pass"]
    overall["conditions"]["v2a"] = cond(0.75)
    assert evaluate_gate(cfg, overall, comps)["verdict"] == "FAIL"


def test_configs_load_and_budgets():
    for name in ("gate_synthetic200_7cond.yaml", "official300_v2_3cond.yaml"):
        cfg = yaml.safe_load(open(os.path.join(V2, "configs", name)))
        conds = conditions_of(cfg)
        for c in conds:
            b = budgets_of(cfg, c)
            if protocol_of(cfg, c) == "v2":
                assert b["query_max_new_tokens"] >= 200 and b["final_max_new_tokens"] >= 200
            else:
                assert b == {"query_max_new_tokens": 32, "final_max_new_tokens": 64}
        assert cfg["expected_prompt_template_sha256"]["v2"] != cfg["expected_prompt_template_sha256"]["v1"]
