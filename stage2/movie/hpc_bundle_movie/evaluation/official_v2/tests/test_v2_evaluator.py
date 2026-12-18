"""v2 evaluator: v1-protocol equivalence with the frozen v1 module, v2 parsing, synthetic rows, belief tracking,
mock end-to-end gate (smoke + full + compare + report + verdict), preflight."""
import glob
import importlib.util
import json
import os

import numpy as np
import pytest

from conftest import BUNDLE, CONFIG_PATH, OFFICIAL, TEST_PARTICLES, TEST_ROWS
from helpers import MockModel, MockTokenizer, make_policy
from helpers_v2 import make_policy_v2, write_gate_test_config

from movie_task import normalize_title
from sft_format import question_text, recommend_text
from sft_format_v2 import belief_text, scores_from_belief, scores_text


def _v1_module():
    """The FROZEN v1 environment module loaded under a private name; sys.path is restored afterwards (the v1 module
    inserts its own directory at the front, which would shadow the v2 modules of the same names)."""
    import sys
    path = os.path.join(BUNDLE, "evaluation", "official", "interactive_environment.py")
    saved = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location("ie_v1_frozen", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
    return mod


def test_v1_protocol_equals_the_frozen_v1_module(episodes):
    from interactive_environment import classify_question, make_environment, score_final
    v1 = _v1_module()
    ep = episodes[0]
    seen = ep["public"]["seen_movies_names"]
    unseen = [normalize_title(t) for t in ep["public"]["unseen_movies_names"]]
    q = question_text(seen[0], seen[1])
    raws = [q, q + "\n", "  " + q, question_text(seen[1], seen[0]), question_text(seen[0], seen[0]), "garbage", q + " extra",
            f"<question>Would you prefer watching  {seen[3]}   over {seen[4]}?</question>", belief_text([0.45] * 8) + "\n" + q]
    for raw in raws:
        a = classify_question(raw, seen, "v1")
        b = v1.classify_question(raw, seen)
        assert {k: v for k, v in a.items() if k not in ("belief", "belief_ok", "belief_text", "protocol")} == b, raw
    fins = [recommend_text(unseen[5]), "<recommend> " + unseen[5] + " </recommend>", "I recommend " + unseen[5], recommend_text("Not A Movie"),
            belief_text([0.45] * 8) + "\n" + recommend_text(unseen[5])]
    for raw in fins:
        a = score_final(raw, make_environment(ep), "v1")
        b = v1.score_final(raw, v1.make_environment(ep))
        extra = ("protocol", "final_belief", "final_belief_ok", "scores", "scores_ok", "arithmetic_error", "recommend_is_argmax_of_scores",
                 "belief_argmax_idx", "belief_argmax_is_optimal")
        assert {k: v for k, v in a.items() if k not in extra} == b, raw


def test_v2_question_parsing(episodes):
    from interactive_environment import classify_question
    ep = episodes[0]
    seen = ep["public"]["seen_movies_names"]
    sn = [normalize_title(t) for t in seen]
    q = question_text(seen[0], seen[1])
    good = belief_text([0.45] * 8) + "\n" + q
    c = classify_question(good, seen, "v2")
    assert c["valid"] and c["belief_ok"] and c["belief"] == [0.45] * 8 and c["transcript_text"] == good and c["raw_equals_canonical"]
    c = classify_question(belief_text([0.45] * 8) + "   " + q + "\n", seen, "v2")             # whitespace-tolerant, canonicalised
    assert c["valid"] and c["transcript_text"] == good and not c["raw_equals_canonical"]
    c = classify_question("<belief>0.1, 0.2</belief>\n" + q, seen, "v2")                     # malformed belief, valid question
    assert c["valid"] and not c["belief_ok"] and c["belief"] is None and c["transcript_text"] == "<belief>0.1, 0.2</belief>\n" + q
    c = classify_question(q, seen, "v2")                                                        # no belief at all
    assert c["valid"] and not c["belief_ok"] and c["transcript_text"] == q and c["pair_idx"] == [0, 1]
    c = classify_question(good + "\nmore text", seen, "v2")                                     # text after the tag
    assert not c["valid"]
    c = classify_question(belief_text([0.45] * 8) + "\n" + scores_text(sn[:20] + sn[:20], [1.0] * 40) + "\n" + q, seen, "v2")
    assert not c["valid"]                                                                       # scores on a question turn
    c = classify_question(belief_text([0.45] * 8) + "\n" + question_text(seen[2], seen[2]), seen, "v2")
    assert not c["valid"] and c["belief_ok"]


def test_v2_final_parsing_and_diagnostics(episodes):
    from interactive_environment import make_environment, score_final
    ep = episodes[0]
    pub = ep["public"]
    unseen = [normalize_title(t) for t in pub["unseen_movies_names"]]
    b = [0.5, 0.1, 0.6, 0.2, 0.3, 0.7, 0.4, 0.45]
    sc = scores_from_belief(b, pub["unseen_movies_attribute_scores"])
    k = int(np.argmax(sc))
    good = belief_text(b) + "\n" + scores_text(unseen, sc) + "\n" + recommend_text(unseen[k])
    f = score_final(good, make_environment(ep), "v2")
    assert f["final_parse_success"] and f["recommended_idx"] == k and f["final_belief_ok"] and f["scores_ok"]
    assert f["arithmetic_error"] == 0.0 and f["recommend_is_argmax_of_scores"] is True and f["belief_argmax_idx"] == k
    assert f["belief_argmax_is_optimal"] == (k in ep["best_unseen_idx"]) and f["final_raw_equals_canonical"]
    wrong = [round(s + 0.5, 2) if i == 3 else s for i, s in enumerate(sc)]
    f = score_final(belief_text(b) + "\n" + scores_text(unseen, wrong) + "\n" + recommend_text(unseen[k]), make_environment(ep), "v2")
    assert f["scores_ok"] and abs(f["arithmetic_error"] - 0.5 / 40) < 1e-9 and f["recommend_is_argmax_of_scores"] == (wrong[k] == max(wrong))
    f = score_final(recommend_text(unseen[k]), make_environment(ep), "v2")                       # no scratchpad: still scored
    assert f["final_parse_success"] and not f["final_belief_ok"] and not f["scores_ok"] and f["recommend_is_argmax_of_scores"] is False
    f = score_final(belief_text(b) + "\n<scores>bad</scores>\n" + recommend_text(unseen[k]), make_environment(ep), "v2")
    assert f["final_parse_success"] and f["final_belief_ok"] and not f["scores_ok"] and f["arithmetic_error"] is None
    f = score_final(belief_text(b) + "\n" + scores_text(unseen, sc) + "\nI recommend " + unseen[k], make_environment(ep), "v2")
    assert not f["final_parse_success"] and f["scores_ok"]


def test_load_episodes_synthetic_and_official(test_cfg, cfg):
    from interactive_environment import load_bank_split_episodes, load_episodes
    from model_loader import resolve
    eps = load_episodes(test_cfg)
    assert len(eps) == TEST_ROWS and [e["row_idx"] for e in eps] == [0, 1, 2]
    assert all(len(e["row_sha256"]) == 64 and e["n_optimal"] >= 1 and e["row_source"].endswith("/synthetic_test") for e in eps)
    assert eps[0]["episode_id"].startswith("main_s") and eps[0]["theta_star"] and len(eps[0]["u_unseen"]) == 40
    allsyn = load_bank_split_episodes(resolve(cfg["rows"]["bank_dir"]), "synthetic_test")
    assert len(allsyn) == 400 and [e["episode_id"] for e in allsyn[:3]] == [e["episode_id"] for e in eps]
    off = dict(cfg, rows={"source": "official", "limit": 1000}, expected_rows=1000)
    oe = load_episodes(off)
    assert len(oe) == 1000 and oe[0]["row_source"] == "official"
    with pytest.raises(RuntimeError):
        load_episodes(dict(cfg, rows={"source": "official", "limit": 200}, expected_rows=200) | {"expected_rows": 1000})


def test_belief_tracking(episodes):
    from interactive_environment import belief_errors, make_environment, reference_belief_by_turn
    from particle_eig_diagnostics import ReferencePosterior
    ep = episodes[0]
    pub = ep["public"]
    env = make_environment(ep)
    inter = []
    for t in range(10):
        h = env.ask_idx(2 * t, 2 * t + 1)
        inter.append([2 * t, 2 * t + 1, h["answer"]])
    ref = ReferencePosterior(pub["seen_movies_attribute_scores"], pub["unseen_movies_attribute_scores"], TEST_PARTICLES, 0, 0.1)
    means = reference_belief_by_turn(pub, inter, TEST_PARTICLES, 0, 0.1, ref=ref)
    assert len(means) == 11 and all(len(m) == 8 and all(0 <= x <= 0.9 for x in m) for m in means)
    assert all(abs(x - 0.45) < 0.05 for x in means[0])                          # prior mean ~0.45
    assert means[-1] != means[0]
    means2 = reference_belief_by_turn(pub, inter, TEST_PARTICLES, 0, 0.1)         # fresh reference: identical
    assert np.allclose(means, means2)
    beliefs = [[0.45] * 8] + [None] * 9 + [means[-1]]
    err = belief_errors(beliefs, means, ep["theta_star"])
    assert err["belief_l2_to_ref_by_turn"][1] is None and err["belief_l2_to_ref_by_turn"][-1] < 1e-9
    assert err["belief_cos_to_ref_by_turn"][-1] > 0.999 and len(err["ref_mean_l2_to_truth_by_turn"]) == 11
    assert err["ref_mean_l2_to_truth_by_turn"][-1] <= err["ref_mean_l2_to_truth_by_turn"][0] + 0.3


@pytest.fixture(scope="module")
def gate_run(tmp_path_factory, cfg, episodes, prompts, monkeypatch_module):
    import compare_multi_conditions as C
    import evaluate_official_movie as E
    from model_loader import tokenizer_fingerprint
    root = tmp_path_factory.mktemp("gate")
    cfg_path, tcfg = write_gate_test_config(cfg, str(root / "out"), str(root / "students"))
    pol_v2_student = make_policy_v2(episodes, prompts["v2"]["prompts"], consistent=True, belief=[0.6, 0.1, 0.7, 0.2, 0.3, 0.8, 0.4, 0.5])
    pol_v2_base = make_policy_v2(episodes, prompts["v2"]["prompts"], consistent=False, with_belief=False)   # base: no scratchpad, argmin
    pol_v1 = make_policy(episodes, prompts["v1"])
    policies = {"base_v2": pol_v2_base, "elbo_eig_student_v2": pol_v2_student, "elbo_eig_student": pol_v1}
    monkeypatch_module.setattr(E, "load_tokenizer", lambda cfg: MockTokenizer())
    monkeypatch_module.setattr(E, "training_tokenizer_fingerprint", lambda cfg, cond: (tokenizer_fingerprint(MockTokenizer()), "mock-tokenizer"))
    monkeypatch_module.setattr(E, "load_model", lambda cfg, cond, device: MockModel(policies[cond], with_adapter=(cond != "base_v2")))
    rc = {}
    for cond in tcfg["conditions"]:
        rc[("smoke", cond)] = E.main(["--config", cfg_path, "--condition", cond, "--mode", "smoke", "--device", "cpu", "--limit", str(TEST_ROWS)])
        rc[("full", cond)] = E.main(["--config", cfg_path, "--condition", cond, "--mode", "full", "--device", "cpu"])
    return {"root": str(root / "out"), "cfg_path": cfg_path, "cfg": tcfg, "rc": rc}


@pytest.fixture(scope="module")
def monkeypatch_module():
    from _pytest.monkeypatch import MonkeyPatch
    mp = MonkeyPatch()
    yield mp
    mp.undo()


def test_gate_end_to_end(gate_run, episodes):
    import compare_multi_conditions as C
    import gate_verdict as G
    import report_multi_evaluation as R
    assert all(v == 0 for v in gate_run["rc"].values()), gate_run["rc"]
    root, cfg_path, tcfg = gate_run["root"], gate_run["cfg_path"], gate_run["cfg"]
    for cond in tcfg["conditions"]:
        assert json.load(open(os.path.join(root, "smoke", cond, "smoke_report.json")))["status"] == "PASS"
        recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(root, cond, "episodes", "row_*.json")))]
        assert [r["official_row_idx"] for r in recs] == [0, 1, 2] and all(r["schema_version"] == "movie_llm_eval_v2" for r in recs)
        assert all(r["protocol"] == tcfg["condition_protocols"][cond] and r["rows_source"].endswith("synthetic_test") for r in recs)
        meta = json.load(open(os.path.join(root, cond, "run_meta.json")))
        assert meta["protocol"] == tcfg["condition_protocols"][cond] and meta["adapter_attached"] == (cond != "base_v2")
        if cond == "elbo_eig_student_v2":
            for r in recs:
                assert all(t["belief_ok"] for t in r["turns"]) and r["final_belief_ok"] and r["scores_ok"]
                assert r["arithmetic_error"] == 0.0 and r["recommend_is_argmax_of_scores"] is True
                d = r["diagnostics"]
                assert len(d["belief_by_turn"]) == 11 and len(d["ref_mean_by_turn"]) == 11 and all(x is not None for x in d["belief_l2_to_ref_by_turn"])
                assert r["turns"][8]["repeated"] and all(t["valid"] for t in r["turns"])
        if cond == "base_v2":
            for r in recs:
                assert r["final_parse_success"] and not r["final_belief_ok"] and not r["scores_ok"] and r["recommend_is_argmax_of_scores"] is False
                assert all(not t["belief_ok"] for t in r["turns"]) and all(t["valid"] for t in r["turns"])
        if cond == "elbo_eig_student":
            for r in recs:
                assert r["protocol"] == "v1" and r["final_belief_ok"] is False and "belief_by_turn" not in r["diagnostics"]
    h = json.load(open(os.path.join(root, "frozen_input_hashes.json")))
    assert set(h["prompt_template_sha256"]) == {"v1", "v2"} and h["condition_protocols"]["base_v2"] == "v2"
    res = C.build(cfg_path, root, write=True)
    assert set(res["comparisons"]) == {"elbo_eig_student_v2_vs_base_v2", "elbo_eig_student_vs_base_v2", "elbo_eig_student_vs_elbo_eig_student_v2"}
    assert len(res["key_contrasts"]) == 3 and any("cross-protocol" in v["label"] for v in res["key_contrasts"].values())
    assert "## v2 scratchpad diagnostics" in res["table"]
    ov = res["overall"]["conditions"]
    assert ov["elbo_eig_student_v2"]["overall"]["recommend_is_argmax_of_scores_rate"] == 1.0
    assert ov["elbo_eig_student_v2"]["overall"]["mean_arithmetic_error"] == 0.0
    assert ov["base_v2"]["overall"]["scores_ok_rate"] == 0.0
    assert ov["elbo_eig_student"]["overall"]["protocol"] == "v1"
    assert R.main(["--config", cfg_path]) == 0
    txt = open(os.path.join(root, "evaluation_report.md")).read()
    assert "EVALUATION COMPLETE" in txt and "### v2 scratchpad diagnostics" in txt and "synthetic_test" in txt
    assert G.main(["--config", cfg_path]) == 0
    v = json.load(open(os.path.join(root, "gate_verdict.json")))
    p = v["pairs"][0]
    assert p["v2"] == "elbo_eig_student_v2" and p["v1"] == "elbo_eig_student" and p["scores_consistency"] == 1.0 and p["consistency_ok"]
    assert p["gain_ok"] == (p["gain_mean"] >= 0.10) and v["verdict"] == ("PASS" if p["pass"] else "FAIL")
    assert os.path.exists(os.path.join(root, "gate_report.md"))


def test_gate_rule_logic(cfg):
    import gate_verdict as G
    ov = {"n_rows": 200, "rows": cfg["rows"], "conditions": {
        "elbo_eig_student_v2": {"overall": {"success_at_10": 0.30, "recommend_is_argmax_of_scores_rate": 0.9}},
        "elbo_eig_student": {"overall": {"success_at_10": 0.10}}}}
    comp = {"comparisons": {"elbo_eig_student_v2_vs_elbo_eig_student": {"bootstrap": {"success_diff_b_minus_a": {"mean": 0.20, "ci_low": 0.1, "ci_high": 0.3}},
                                                                        "mcnemar_exact": {"p_value": 0.001}}}, "key_contrasts": {}}
    assert G.evaluate_gate(cfg, ov, comp)["verdict"] == "PASS"
    ov["conditions"]["elbo_eig_student_v2"]["overall"]["recommend_is_argmax_of_scores_rate"] = 0.5
    assert G.evaluate_gate(cfg, ov, comp)["verdict"] == "FAIL"
    ov["conditions"]["elbo_eig_student_v2"]["overall"]["recommend_is_argmax_of_scores_rate"] = 0.9
    comp["comparisons"]["elbo_eig_student_v2_vs_elbo_eig_student"]["bootstrap"]["success_diff_b_minus_a"]["mean"] = 0.05
    assert G.evaluate_gate(cfg, ov, comp)["verdict"] == "FAIL"


def test_preflight_v2_pending_adapter(tmp_path):
    import preflight_v2 as P
    sb = os.path.join(BUNDLE, "scripts", "stage2_movie_v2_gate1_synthetic200.sbatch")
    rep = tmp_path / "pf.md"
    rc = P.main(["--config", CONFIG_PATH, "--slurm-script", sb, "--report", str(rep), "--skip-pytest", "--allow-pending-adapters"])
    R = json.load(open(tmp_path / "pf.json"))
    assert R["Rows resolve (synthetic_test, expected 200)"]["status"] == "PASS"
    assert R["Prompt template hash pinned (v2: prompts_v2)"]["status"] == "PASS" and R["v1 and v2 prompt templates differ"]["status"] == "PASS"
    assert R["Gate rule declared (reference pairs v2 -> v1, min gain, min consistency)"]["status"] == "PASS"
    assert R["elbo_eig_student: adapter present, LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct"]["status"] == "PASS"
    txt = rep.read_text()
    assert ("READY FOR SBATCH" in txt) == (rc == 0)


def test_preflight_v2_official_config_without_gate(tmp_path):
    """The official-1000 v2 config declares no gate: (its v1 reference is the earlier v1 official run) and its finalizer runs no
    gate_verdict -> the gate checks must SKIP, not FAIL: the worker sbatch runs this preflight under set -e before the smoke run."""
    import preflight_v2 as P
    cfg_path = os.path.join(OFFICIAL, "configs", "official1000_v2.yaml")
    rep = tmp_path / "pf_official.md"
    rc = P.main(["--config", cfg_path, "--report", str(rep), "--skip-pytest", "--allow-pending-adapters", "--allow-partial-output"])
    R = json.load(open(tmp_path / "pf_official.json"))
    assert R["Gate rule declared (reference pairs v2 -> v1, min gain, min consistency)"]["status"] == "SKIP"
    assert R["Slurm script stage2_movie_v2_official1000_finalize.sbatch (finalizer: 5 conditions x 1 shard(s) = gpu:1, batch, no sbatch inside)"]["status"] == "PASS"
    assert [k for k, v in R.items() if k.startswith("Slurm script") and v["status"] == "FAIL"] == []
    assert ("READY FOR SBATCH" in rep.read_text()) == (rc == 0)


def test_sharded_full_run_and_finalize(tmp_path, cfg, episodes, prompts, monkeypatch):
    """Two shards of one condition on the same rows == the unsharded run (row-wise identical picks), then finalize."""
    import evaluate_official_movie as E
    from model_loader import tokenizer_fingerprint
    cfg_path, tcfg = write_gate_test_config(cfg, str(tmp_path / "out"), str(tmp_path / "students"))
    pol = make_policy_v2(episodes, prompts["v2"]["prompts"], consistent=True)
    monkeypatch.setattr(E, "load_tokenizer", lambda cfg: MockTokenizer())
    monkeypatch.setattr(E, "training_tokenizer_fingerprint", lambda cfg, cond: (tokenizer_fingerprint(MockTokenizer()), "mock-tokenizer"))
    monkeypatch.setattr(E, "load_model", lambda cfg, cond, device: MockModel(pol, with_adapter=True))
    cond = "elbo_eig_student_v2"
    with pytest.raises(RuntimeError):                                             # finalize before any shard ran
        E.main(["--config", cfg_path, "--condition", cond, "--mode", "finalize"])
    assert E.main(["--config", cfg_path, "--condition", cond, "--mode", "full", "--device", "cpu", "--shard", "0/2"]) == 0
    d = os.path.join(str(tmp_path / "out"), cond)
    assert sorted(os.listdir(os.path.join(d, "episodes"))) == ["row_0000.json", "row_0002.json"]
    assert not os.path.exists(os.path.join(d, "metrics.json")) and not os.path.exists(os.path.join(d, "trajectories.jsonl"))
    with pytest.raises(RuntimeError):                                             # one shard missing
        E.main(["--config", cfg_path, "--condition", cond, "--mode", "finalize"])
    pol2 = make_policy_v2(episodes, prompts["v2"]["prompts"], consistent=True)     # fresh cursor for the second process
    monkeypatch.setattr(E, "load_model", lambda cfg, cond, device: MockModel(pol2, with_adapter=True))
    assert E.main(["--config", cfg_path, "--condition", cond, "--mode", "full", "--device", "cpu", "--shard", "1/2"]) == 0
    assert E.main(["--config", cfg_path, "--condition", cond, "--mode", "finalize"]) == 0
    recs = [json.loads(l) for l in open(os.path.join(d, "trajectories.jsonl"))]
    assert [r["official_row_idx"] for r in recs] == [0, 1, 2]
    m = json.load(open(os.path.join(d, "metrics.json")))
    assert m["overall"]["n_episodes"] == 3 and m["run_meta"]["finalized_utc"]
    with pytest.raises(RuntimeError):                                             # immutable
        E.main(["--config", cfg_path, "--condition", cond, "--mode", "finalize"])
    with pytest.raises(RuntimeError):
        E.main(["--config", cfg_path, "--condition", cond, "--mode", "smoke", "--device", "cpu", "--shard", "0/2"])
