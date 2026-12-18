"""Stage 3b unit tests (CPU): candidate tokens, soft targets, hard tie rule, prompt/label separation, losses + gradients (tiny stub
model), metrics, clustered bootstrap, evaluation determinism / variants.   python -m pytest tests -q -p no:cacheprovider"""
import json
import os
import sys

import numpy as np
import pytest
import torch

STAGE3B = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (os.path.join(STAGE3B, "build"), os.path.join(STAGE3B, "training"), os.path.join(STAGE3B, "evaluation")):
    sys.path.insert(0, p)
from s3b_common import K, LETTERS, PROMPT_TEMPLATE, assert_no_label_in_prompt, make_example, optimal_ids, quantile_turns, render_history, soft_targets  # noqa: E402
from loss import candidate_logits, hard_ce, ranking_loss, soft_kl  # noqa: E402
from metrics import per_example_metrics  # noqa: E402
from paired_stats import clustered_paired_bootstrap  # noqa: E402
from ranking_data import RankingCollator, PairedRankingDataset, targets_for  # noqa: E402
from evaluate_ranker import variant_example  # noqa: E402


def test_soft_targets_and_ties():
    p = soft_targets([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    assert np.allclose(p, [1 / K] * K)
    p = soft_targets([0, 0, 0, 0, 0, 0, 0, 1.0])
    assert p[7] == max(p) and abs(sum(p) - 1) < 1e-9 and p[0] == p[6]
    assert optimal_ids([0.5, 0.5 - 1e-12, 0.1, 0, 0, 0, 0, 0], 1e-9) == ["A", "B"]


def test_quantile_turns():
    assert quantile_turns(18, 4) == [0, 6, 11, 17] and quantile_turns(2, 4) == [0, 1] and quantile_turns(1, 4) == [0] and quantile_turns(10, 2) == [0, 9]


def test_make_example_and_no_leakage():
    ex = make_example("circuit", "train", "ep1", 3, 0, "teacher_dialogue", "Task text", [("C(0,0,1)", "0")], [f"P{i}" for i in range(K)], list(range(K)),
                      [0.1, 0.9, 0.9, 0.2, 0.0, 0.3, 0.4, 0.5], 20, 0, teacher_action_key=2)
    assert ex["optimal_ids"] == ["B", "C"] and ex["hard_target"] in ("B", "C") and ex["teacher_action_id"] == "C" and not ex["low_contrast"]
    assert ex["prompt"].startswith(PROMPT_TEMPLATE.split("{task}")[0]) and "<action>C(0,0,1)</action> -> 0" in ex["prompt"] and ex["prompt"].endswith("Answer:")
    assert_no_label_in_prompt(ex)
    for k in ("eig_raw", "teacher_soft"):
        assert str(ex[k]) not in ex["prompt"] and all(f"{v:.3f}" not in ex["prompt"] for v in ex[k] if v > 0)
    # same inputs -> same hard target (seeded)
    ex2 = make_example("circuit", "train", "ep1", 3, 0, "teacher_dialogue", "Task text", [("C(0,0,1)", "0")], [f"P{i}" for i in range(K)], list(range(K)),
                       [0.1, 0.9, 0.9, 0.2, 0.0, 0.3, 0.4, 0.5], 20, 0)
    assert ex2["hard_target"] == ex["hard_target"]
    low = make_example("word", "train", "ep2", 0, 0, "x", "T", [], [f"P{i}" for i in range(K)], list(range(K)), [0.0] * K, 30, 0)
    assert low["low_contrast"] and low["optimal_ids"] == list(LETTERS)


def test_targets_for_conditions():
    ex = {"example_id": "e", "teacher_soft": [0.5, 0.2, 0.1, 0.05, 0.05, 0.05, 0.03, 0.02], "hard_target": "A", "optimal_ids": ["A"], "teacher_action_id": "C"}
    assert targets_for(ex, "soft", 0)["teacher"] == ex["teacher_soft"] and targets_for(ex, "hard", 0)["hard"] == 0
    sh = targets_for(ex, "shuffled", 0)
    assert sorted(sh["teacher"]) == sorted(ex["teacher_soft"]) and sh["teacher"] != ex["teacher_soft"] and sh == targets_for(ex, "shuffled", 0)
    t = targets_for(ex, "teacher", 0)
    assert t["hard"] == 2 and t["teacher"][2] == 1.0
    with pytest.raises(ValueError):
        targets_for(dict(ex, teacher_action_id=None), "teacher", 0)


class Stub(torch.nn.Module):
    def __init__(self, vocab=64):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, 16)
        self.head = torch.nn.Linear(16, vocab)

    def forward(self, input_ids, attention_mask=None):
        h = self.emb(input_ids)
        return type("O", (), {"logits": self.head(h)})()


def test_losses_and_gradients():
    torch.manual_seed(0)
    m = Stub()
    ids = torch.randint(0, 64, (3, 7))
    last = torch.tensor([6, 4, 2])
    cand = list(range(10, 18))
    z = candidate_logits(m(ids).logits, last, cand)
    assert z.shape == (3, 8)
    teacher = torch.softmax(torch.randn(3, 8), -1)
    hard = teacher.argmax(-1)
    # zero KL when the student reproduces the teacher; lower loss when moving toward it
    assert float(soft_kl(torch.log(teacher), teacher)) < 1e-6
    l0 = float(soft_kl(z, teacher))
    l1 = float(soft_kl(z + 0.5 * (torch.log(teacher) - z), teacher))
    assert l1 < l0
    assert float(hard_ce(torch.log(teacher) * 50, hard)) < 1e-3
    loss = ranking_loss(z, {"teacher": teacher, "hard": hard}, "soft")
    loss.backward()
    assert m.head.weight.grad is not None and float(m.head.weight.grad.abs().sum()) > 0
    # the candidate logits depend only on the last-index position
    z2 = candidate_logits(m(ids).logits, last, cand)
    assert torch.allclose(z, z2)


def test_collator_and_pairing():
    col = RankingCollator(pad_id=0)
    b = col([{"a": {"input_ids": [1, 2, 3], "teacher": [0.125] * 8, "hard": 1}, "b": {"input_ids": [4, 5], "teacher": [0.125] * 8, "hard": 2}}])
    assert b["a"]["last_index"].tolist() == [2] and b["b"]["last_index"].tolist() == [1] and b["b"]["input_ids"][0, 1].item() == 5
    fa = [{"input_ids": [i], "teacher": [0.125] * 8, "hard": 0} for i in range(5)]
    fb = [{"input_ids": [10 + i], "teacher": [0.125] * 8, "hard": 0} for i in range(3)]
    ds = PairedRankingDataset(fa, fb, 0)
    assert len(ds) == 5
    a_seen = sorted(ds[i]["a"]["input_ids"][0] for i in range(5))
    assert a_seen == [0, 1, 2, 3, 4]
    e0 = [ds[i]["b"]["input_ids"][0] for i in range(5)]
    ds.set_epoch(1)
    assert [ds[i]["b"]["input_ids"][0] for i in range(5)] != e0 or [ds[i]["a"]["input_ids"][0] for i in range(5)] != a_seen


def test_metrics():
    g = [0.1, 0.9, 0.9, 0.2, 0.0, 0.3, 0.4, 0.5]
    m = per_example_metrics([0, 5, 1, 0, 0, 0, 0, 0], g, 1e-9, soft_targets(g))
    assert m["top1"] == 1.0 and m["norm_regret"] == 0.0 and m["chosen"] == 1 and m["n_optimal"] == 2 and 0 < m["ndcg"] <= 1
    m2 = per_example_metrics([0, 0, 0, 0, 5, 0, 0, 0], g, 1e-9, soft_targets(g))
    assert m2["top1"] == 0.0 and abs(m2["norm_regret"] - 1.0) < 1e-9 and m2["pairwise"] < 0.5
    m3 = per_example_metrics(np.log(np.array(soft_targets(g))), g, 1e-9, soft_targets(g))
    assert m3["kl"] < 1e-9 and m3["pairwise"] == 1.0 and m3["ndcg"] > 0.999


def test_clustered_bootstrap():
    d = [1.0] * 20 + [-1.0] * 5
    cl = [f"e{i // 5}" for i in range(25)]
    r = clustered_paired_bootstrap(d, cl, 2000, 0)
    assert r["n_clusters"] == 5 and r["mean"] == 0.6 and r["ci"][0] <= 0.6 <= r["ci"][1]
    r0 = clustered_paired_bootstrap([0.0] * 10, ["a"] * 5 + ["b"] * 5, 500, 0)
    assert r0["mean"] == 0.0 and r0["p"] == 1.0


def test_variants():
    ex = make_example("movie", "official", "official_0001", 2, 0, "eig", "You are playing Movie Recommendation, a multi-turn puzzle.", [("Q1?", "Yes")],
                      [f"Would you prefer watching M{i} over N{i}?" for i in range(K)], [(i, i + 1) for i in range(K)], [0.1 * i for i in range(K)], 100, 0)
    v = variant_example(ex, "permuted", 0)
    assert sorted(v["eig_raw"]) == sorted(ex["eig_raw"]) and v["prompt"] != ex["prompt"] and [ex["eig_raw"][i] for i in v["perm"]] == v["eig_raw"]
    assert "Movie Recommendation" not in variant_example(ex, "no_task_name", 0)["prompt"]
    assert "(none yet)" in variant_example(ex, "no_history", 0)["prompt"] and "Q1?" not in variant_example(ex, "no_history", 0)["prompt"]
    assert "Option 1" in variant_example(ex, "anon_payload", 0)["prompt"] and "M0" not in variant_example(ex, "anon_payload", 0)["prompt"]
    assert variant_example(ex, "none", 0)["prompt"] == ex["prompt"]


def test_smoke_data_legality():
    for f in ("data/source/smoke/circuit_train.jsonl", "data/source/smoke/word_train.jsonl", "data/source/smoke/movie_train.jsonl", "data/eval/smoke/circuit_bank.jsonl"):
        p = os.path.join(STAGE3B, f)
        if not os.path.exists(p):
            pytest.skip(f"{f} missing")
        for line in open(p):
            r = json.loads(line)
            assert len({c["payload"] for c in r["candidates"]}) == K and all(c["legal"] for c in r["candidates"])
            assert abs(sum(r["teacher_soft"]) - 1) < 1e-9 and r["hard_target"] in r["optimal_ids"]
            assert_no_label_in_prompt(r)
            for c in r["candidates"]:
                assert c["payload"] not in r["history"] or r["task"] == "word"     # a candidate is never an already-asked action (word payloads are words; a re-guess is excluded by legality)
