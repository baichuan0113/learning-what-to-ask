"""v2 (belief-scratchpad) format, compiler, validator and training-side protocol switch (v2 plan section 6)."""
import json
import os

import pytest

from compile_sft_dataset_v2 import compile_record_v2, main as compile_v2_main
from master_trace_schema import TEACHERS, read_jsonl, trace_path, write_jsonl_atomic
from movie_task import PUBLIC_FIELDS, normalize_title
from sft_format import load_prompts, parse_question, parse_recommendation, question_text, recommend_text
from sft_format_v2 import (BELIEF_SOURCE, SFT_SCHEMA_VERSION_V2, belief_text, build_messages_v2, final_is_consistent,
                           final_turn_v2, load_prompts_v2, parse_belief, parse_scores, question_turn_v2, round_belief,
                           scores_from_belief, scores_text, split_scratchpad)
from validate_sft_dataset_v2 import validate_all_v2

from conftest import BUNDLE, SMALL_N

REAL_TRACE = os.path.join(BUNDLE, "data", "movie_recommendation", "master_traces", "train", "elbo_eig.jsonl")


def _first_real_trace():
    with open(REAL_TRACE) as f:
        return json.loads(f.readline())


def test_prompts_v2_differ_from_v1_and_mention_the_scratchpad():
    p1, p2 = load_prompts(), load_prompts_v2()
    assert p2["template_sha256"] != p1["template_sha256"] and p2["protocol"] == "v2"
    assert "<belief>" in p2["instruction"] and "<scores>" in p2["last_turn"] and "<recommend>" in p2["last_turn"]
    for w in ("utility", "posterior", "theta", "hidden weights"):        # v1 validator's forbidden words stay absent
        assert w not in (p2["instruction"] + p2["last_turn"]).lower()


def test_belief_and_scores_round_trip():
    th = [0.45, 0.4513, 0.0, 0.9, 0.125, 0.675, 0.51, 0.49]
    txt = belief_text(th)
    assert txt == "<belief>0.45, 0.45, 0.00, 0.90, 0.12, 0.68, 0.51, 0.49</belief>" or txt == "<belief>0.45, 0.45, 0.00, 0.90, 0.13, 0.68, 0.51, 0.49</belief>"
    assert parse_belief(txt) == round_belief(th)
    with pytest.raises(ValueError):
        belief_text([0.95] * 8)
    with pytest.raises(ValueError):
        parse_belief("<belief>0.1, 0.2</belief>")
    with pytest.raises(ValueError):
        parse_belief("<belief>0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.95</belief>")
    titles = [f"Movie {k}" for k in range(40)]
    rows = [[0.5 + 0.01 * k] * 8 for k in range(40)]
    sc = scores_from_belief(th, rows)
    st = scores_text(titles, sc)
    parsed = parse_scores(st, titles)
    assert [t for t, _ in parsed] == [normalize_title(t) for t in titles] and [v for _, v in parsed] == sc
    with pytest.raises(ValueError):
        parse_scores(st, titles[::-1])
    with pytest.raises(ValueError):
        parse_scores("<scores>A: 1.00</scores>")


def test_split_scratchpad_and_turn_layouts():
    q = question_turn_v2([0.45] * 8, "A Film", "B Film")
    sp = split_scratchpad(q)
    assert sp["belief"] == belief_text([0.45] * 8) and sp["scores"] is None and sp["action"] == question_text("A Film", "B Film")
    assert split_scratchpad(question_text("A", "B")) == {"belief": None, "scores": None, "action": question_text("A", "B")}
    titles = [f"T{k}" for k in range(40)]
    rows = [[0.1 * (k % 9)] * 8 for k in range(40)]
    fin = final_turn_v2([0.5] * 8, titles, rows, "T8")
    sp = split_scratchpad(fin)
    assert sp["belief"] and sp["scores"] and sp["action"] == recommend_text("T8")
    assert final_is_consistent(fin, titles)                    # T8 has the largest row (0.8 * 8 * 0.5)
    assert not final_is_consistent(final_turn_v2([0.5] * 8, titles, rows, "T0"), titles)
    # text after the tag or a tag in the wrong place stays in the action -> v1 parser rejects it
    assert split_scratchpad(question_text("A", "B") + " extra")["action"].endswith("extra")
    with pytest.raises(ValueError):
        parse_question(split_scratchpad(q + "\nmore")["action"])


def test_worked_example_from_the_real_elbo_eig_trace():
    tr = _first_real_trace()
    prompts = load_prompts_v2()
    public = {k: tr[k] for k in PUBLIC_FIELDS}
    msgs = build_messages_v2(prompts, public, tr["interactions"], tr["theta_hat_by_turn"], tr["teacher_recommendation_idx"], "v2")
    assert len(msgs) == 24 and msgs[0]["content"] == prompts["instruction"] and msgs[-2]["content"] == prompts["last_turn"]
    assert msgs[2]["content"].split("\n")[0] == "<belief>0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45</belief>"
    seen = [normalize_title(t) for t in public["seen_movies_names"]]
    i, j, a = tr["interactions"][0]
    assert msgs[2]["content"].split("\n")[1] == question_text(seen[i], seen[j]) and msgs[3]["content"] == a
    fin = msgs[-1]["content"].split("\n")
    assert fin[0] == belief_text(tr["theta_hat_by_turn"][10]) and fin[2] == recommend_text(tr["teacher_recommendation_title"])
    unseen = [normalize_title(t) for t in public["unseen_movies_names"]]
    sc = parse_scores(fin[1], unseen)
    assert sc == list(zip(unseen, scores_from_belief(tr["theta_hat_by_turn"][10], public["unseen_movies_attribute_scores"])))
    # v2a: v1 question turns, v2 final
    msgs_a = build_messages_v2(prompts, public, tr["interactions"], tr["theta_hat_by_turn"], tr["teacher_recommendation_idx"], "v2a")
    assert msgs_a[2]["content"] == question_text(seen[i], seen[j]) and msgs_a[-1] == msgs[-1]
    rec = compile_record_v2(dict(tr, split="train"), prompts, "v2")
    assert rec["schema_version"] == SFT_SCHEMA_VERSION_V2 and rec["belief_source"] == BELIEF_SOURCE and rec["variant"] == "v2"
    assert rec["scores_consistent"] == final_is_consistent(rec["messages"][-1]["content"], unseen)
    with pytest.raises(ValueError):                                             # 70B teacher: no belief
        compile_record_v2(dict(tr, theta_hat_by_turn=[None] * 11), prompts, "v2")


@pytest.fixture(scope="module")
def small_sft_v2(tmp_path_factory, small_traces):
    out = {}
    for variant in ("v2", "v2a"):
        d = str(tmp_path_factory.mktemp("sft_small") / f"movie_sft_{variant}")
        assert compile_v2_main(["--traces-dir", small_traces, "--out-dir", d, "--variant", variant]) == 0
        out[variant] = d
    return out


def test_compile_and_validate_v2_small(small_sft_v2, small_traces, small_bank):
    for variant, d in small_sft_v2.items():
        res = validate_all_v2(d, small_traces, small_bank, TEACHERS, ["train", "val"], variant)
        assert res["status"] == "PASS", (variant, res["failures"])
        rows = read_jsonl(os.path.join(d, "elbo_eig", "train.jsonl"))
        assert len(rows) == SMALL_N["train"] and all(r["variant"] == variant for r in rows)
        tr = read_jsonl(trace_path(small_traces, "train", "elbo_eig"))
        assert parse_recommendation(split_scratchpad(rows[0]["messages"][-1]["content"])["action"]) == tr[0]["teacher_recommendation_title"]
        summary = json.load(open(os.path.join(d, "compile_summary.json")))
        assert summary["variant"] == variant and set(summary["teachers"]) == set(TEACHERS)


def test_validator_v2_catches_scratchpad_corruption(small_sft_v2, small_traces, small_bank, tmp_path):
    src = small_sft_v2["v2"]
    for kind in ("belief", "scores", "recommendation", "theta_leak"):
        d = str(tmp_path / f"bad_{kind}")
        for t in TEACHERS:
            for split in ("train", "val"):
                rows = read_jsonl(os.path.join(src, t, f"{split}.jsonl"))
                if t == "elbo_eig" and split == "train":
                    m = rows[0]["messages"]
                    if kind == "belief":
                        m[2]["content"] = m[2]["content"].replace("<belief>0.4", "<belief>0.3", 1)
                    elif kind == "scores":
                        parts = m[-1]["content"].split("\n")
                        parts[1] = parts[1].replace(": 0.", ": 1.", 1) if ": 0." in parts[1] else parts[1].replace(": ", ": 9", 1)
                        m[-1]["content"] = "\n".join(parts)
                    elif kind == "recommendation":
                        parts = m[-1]["content"].split("\n")
                        titles = [x.rsplit(": ", 1)[0] for x in parts[1][len("<scores>"):-len("</scores>")].split("; ")]
                        cur = parse_recommendation(parts[2])
                        parts[2] = recommend_text(next(x for x in titles if x != cur))
                        m[-1]["content"] = "\n".join(parts)
                    else:
                        tr = read_jsonl(trace_path(small_traces, "train", "elbo_eig"))[0]
                        m[1]["content"] += "\nhint: " + ", ".join(f"{v:.1f}" for v in tr["theta_star"])
                os.makedirs(os.path.join(d, t), exist_ok=True)
                write_jsonl_atomic(os.path.join(d, t, f"{split}.jsonl"), rows)
        res = validate_all_v2(d, small_traces, small_bank, TEACHERS, ["train", "val"], "v2")
        assert res["status"] == "FAIL", kind
        joined = " ".join(res["failures"])
        expect = {"belief": "belief", "scores": "scores", "recommendation": "recommendation", "theta_leak": "theta_star visible"}[kind]
        assert expect in joined, (kind, joined[:300])


def test_training_side_protocol_switch(small_sft_v2, tmp_path):
    import sys
    sys.path.insert(0, os.path.join(BUNDLE, "training"))
    from dataset import load_sft_rows
    import validate_training_setup as V
    import post_train_checks as C
    rows = load_sft_rows(os.path.join(small_sft_v2["v2"], "elbo_eig", "train.jsonl"))
    assert len(rows) == SMALL_N["train"]
    cfg = {"protocol": "v2", "teacher": "elbo_eig"}
    assert V.protocol_of(cfg) == "v2" and "max_seq_length" in V.allowed_diff_for(cfg) and "protocol" in V.allowed_diff_for(cfg)
    assert V.sbatch_name_for(cfg) == "stage2_movie_train_elbo_eig_v2_llama31_8b.sbatch"
    assert V.protocol_of({"teacher": "elbo_eig"}) == "v1" and V.allowed_diff_for({"teacher": "elbo_eig"}) == V.ALLOWED_CONFIG_DIFF
    assert V.REQUIRED_MAX_SEQ_LENGTH_BY_PROTOCOL == {"v1": 4096, "v2": 6144}
    m = rows[0]["messages"]
    from dataset import titles_from_config_message
    titles = titles_from_config_message(m[1]["content"])
    j = C.judge_question_v2(m[2]["content"], titles["seen"])
    assert j["valid"] and j["belief_ok"]
    j1 = C.judge_question_v2(split_scratchpad(m[2]["content"])["action"], titles["seen"])
    assert j1["valid"] and not j1["belief_ok"]                          # v1-style output: action fine, no belief
    jf = C.judge_recommendation_v2(m[-1]["content"], titles["unseen"])
    assert jf["valid"] and jf["belief_ok"] and jf["scores_ok"] and jf["recommend_is_argmax_of_scores"] == rows[0]["scores_consistent"]
    jb = C.judge_recommendation_v2("<recommend>" + titles["unseen"][0] + "</recommend>", titles["unseen"])
    assert jb["valid"] and not jb["belief_ok"] and not jb["scores_ok"]
    # the v2 config differs from the v1 anchor only in the allowed keys
    import yaml
    anchor = yaml.safe_load(open(os.path.join(BUNDLE, "training", "configs", "elbo_eig_llama31_8b_lora_seed0.yaml")))
    v2 = yaml.safe_load(open(os.path.join(BUNDLE, "training", "configs", "elbo_eig_v2_llama31_8b_lora_seed0.yaml")))
    diff = V.config_diff(anchor, v2)
    assert diff <= V.allowed_diff_for(v2), diff
    assert v2["max_seq_length"] == 6144 and v2["post_training"]["max_new_tokens_recommend"] == 640
