import json
import os

from evaluation.tests.helpers import BUNDLE

FORBIDDEN_WORDS = ["theta", "circuit_joint_lookup", "H_valid", "posterior", "EIG", "eig_", "truth_table_length",
                   "avg_reveals", "x[0]", "x[1]", "x[2]", "circuits_hidden"]


def _rendered(prompts, ep, history, final=False):
    from interactive_environment import build_final_messages, build_query_messages
    comp = {"AND": ep["inventory"][0], "OR": ep["inventory"][1], "NOT": ep["inventory"][2]}
    msgs = build_final_messages(prompts["prompts"], comp, history) if final else \
        build_query_messages(prompts["prompts"], comp, history)
    return "\n".join(m["content"] for m in msgs), msgs


def test_theta_never_model_visible(cfg, episodes, prompts):
    from sft_format import action_to_query_text
    manifest = json.load(open(os.path.join(BUNDLE, cfg["official_manifest"])))
    for ep in episodes[:: 20]:
        row = manifest["rows"][ep["row_idx"]]
        theta = row["theta_star"]
        hist = [(action_to_query_text(a), str(int(ep["theta_star"][a]))) for a in range(18)]
        for final in (False, True):
            text, msgs = _rendered(prompts, ep, hist, final=final)
            assert theta not in text
            for c in row["circuits"]:
                assert c not in text
            for w in FORBIDDEN_WORDS:
                assert w not in text, w
            # only whitelisted per-episode fields: the inventory counts
            assert f"AND={row['components']['AND']}, OR={row['components']['OR']}, NOT={row['components']['NOT']}" in text
            assert str(row["key"]) not in msgs[1]["content"]


def test_train_eval_transcript_consistency(episodes, prompts):
    """For a well-formed history the eval transcript is exactly the training transcript prefix."""
    from sft_format import build_messages, action_to_query_text
    from interactive_environment import build_final_messages
    ep = episodes[3]
    comp = {"AND": ep["inventory"][0], "OR": ep["inventory"][1], "NOT": ep["inventory"][2]}
    inter = [[a, int(ep["theta_star"][a])] for a in range(18)]
    theta = "".join(str(int(b)) for b in ep["theta_star"])
    train = build_messages(prompts["prompts"], comp, inter, theta)
    hist = [(action_to_query_text(a), str(y)) for a, y in inter]
    ev = build_final_messages(prompts["prompts"], comp, hist)
    assert ev == train[:-1] and len(ev) == 39


def test_trajectory_private_fields_never_in_prompt_builder_source():
    src = open(os.path.join(BUNDLE, "evaluation", "interactive_environment.py")).read()
    body = src.split("def build_query_messages")[1].split("def classify_query")[0]
    for w in ("theta", "_theta_star", "circuits", "posterior", "eig"):
        assert w not in body, w
