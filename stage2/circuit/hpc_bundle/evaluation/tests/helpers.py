import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.abspath(os.path.join(HERE, ".."))
BUNDLE = os.path.abspath(os.path.join(EVAL_DIR, ".."))
for p in (EVAL_DIR, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["MTP_OFFLINE"] = "1"

CONFIG_PATH = os.path.join(EVAL_DIR, "configs", "official300_base_vs_elbo_eig.yaml")


def fake_record(condition, ep, success, valid_turns=18, final_ok=True, seed=0):
    """A schema-complete trajectory record with a deterministic fake policy (tests only)."""
    import numpy as np
    from interactive_environment import (CircuitEnvironment, classify_query, environment_step,
                                         hypothesis_space, score_final)
    from exact_eig_diagnostics import EIGTracker
    from sft_format import action_to_query_text
    rng = np.random.RandomState(seed + ep["row_idx"])
    inv = [int(x) for x in ep["inventory"]]
    env = CircuitEnvironment(ep["theta_star"])
    tracker = EIGTracker(hypothesis_space(inv)[1])
    asked, turns = {}, []
    order = rng.permutation(24).tolist()
    for t in range(1, 19):
        raw = action_to_query_text(order[t - 1]) if t <= valid_turns else "I think the answer is A."
        cls = classify_query(raw, asked)
        eig = tracker.score_turn(cls["action_id"], cls["valid"], cls["repeated"])
        y, fb = environment_step(env, cls, asked)
        if cls["valid"] and not cls["repeated"]:
            tracker.observe(cls["action_id"], y)
        turns.append({"turn": t, "raw_model_output": raw, "parsed_query": cls["parsed_query"],
                      "action_id": cls["action_id"], "valid": cls["valid"], "repeated": cls["repeated"],
                      "environment_answer": y, "feedback": fb, **{k: eig[k] for k in
                      ("exact_selected_eig", "exact_max_eig", "eig_regret", "eig_optimal")}})
    theta = "".join(str(int(b)) for b in ep["theta_star"])
    guess = theta if success else ("1" if theta[0] == "0" else "0") + theta[1:]
    raw_final = f"<guess>{guess}</guess>" if final_ok else "The table is probably all ones."
    fin = score_final(raw_final, ep["theta_star"])
    return {"schema_version": "circuit_llm_eval_v1", "model_condition": condition,
            "official_row_idx": int(ep["row_idx"]), "inventory": inv, "turns": turns,
            "raw_final_output": raw_final, "parsed_final_guess": fin["parsed_final_guess"],
            "final_parse_success": fin["final_parse_success"], "theta_star": theta,
            "success_at_18": fin["success_at_18"], "bit_accuracy_at_18": fin["bit_accuracy_at_18"],
            "version_space_size_final": tracker.version_space_size, "wall_time_s": 0.0}
