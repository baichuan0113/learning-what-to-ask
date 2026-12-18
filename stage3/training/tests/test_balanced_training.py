"""CPU tests of the Stage-3 training package (stage3 plan rev 2, section 14 "Training QC"): the balanced loss is exactly
0.5/0.5 whatever the token counts and its gradient is the mean of the single-task gradients; the pairing uses every dialogue
of both sources once per epoch and differs across epochs; the collator pads correctly; a 2-step BalancedTrainer run on a tiny
random model logs per-task losses and returns eval_loss = 0.5 (eval_a + eval_b).  Run:
    python -m pytest stage3/training/tests -q -p no:cacheprovider"""
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.abspath(os.path.join(HERE, ".."))
if TRAIN not in sys.path:
    sys.path.insert(0, TRAIN)

from balanced_trainer import BalancedTrainer, PairingCallback  # noqa: E402
from dataset import IGNORE_INDEX, PadCollator, PairedDataset, PlainDataset, length_stats  # noqa: E402


def tiny_model(vocab=64, seed=0):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, pad_token_id=0)
    cfg._attn_implementation = "eager"
    return LlamaForCausalLM(cfg)


def fake_feats(n, sup_len, seed, vocab=64, ctx=6):
    """n dialogues of ctx unsupervised tokens + sup_len supervised tokens (labels -100 on the context)."""
    rng = np.random.RandomState(seed)
    out = []
    for i in range(n):
        ids = rng.randint(1, vocab, size=ctx + sup_len).tolist()
        out.append({"input_ids": ids, "labels": [IGNORE_INDEX] * ctx + ids[ctx:], "attention_mask": [1] * len(ids), "episode_id": f"e{i}", "task": "t"})
    return out


def token_mean_loss(model, batch):
    return model(**batch)["loss"]


def test_balanced_loss_is_half_half_and_gradient_is_the_mean():
    model = tiny_model()
    col = PadCollator(0)
    fa = fake_feats(2, 4, 1)                   # A: 8 supervised tokens
    fb = fake_feats(2, 20, 2)                  # B: 40 supervised tokens (5x)
    ba, bb = col([{"input_ids": f["input_ids"], "labels": f["labels"], "attention_mask": f["attention_mask"]} for f in fa]), \
        col([{"input_ids": f["input_ids"], "labels": f["labels"], "attention_mask": f["attention_mask"]} for f in fb])
    from transformers import TrainingArguments
    import tempfile
    targs = TrainingArguments(output_dir=tempfile.mkdtemp(), report_to=["none"], per_device_train_batch_size=1, remove_unused_columns=False,
                              use_cpu=True, label_names=["labels"], logging_steps=1)
    tr = BalancedTrainer(model=model, args=targs, train_dataset=PairedDataset(fa, fb, 0), data_collator=col)
    assert tr.model_accepts_loss_kwargs is False
    model.train()
    loss = tr.compute_loss(model, {"a": ba, "b": bb})
    la, lb = token_mean_loss(model, ba), token_mean_loss(model, bb)
    assert torch.allclose(loss, 0.5 * la + 0.5 * lb, atol=1e-6)
    # gradient of the balanced loss = mean of the two single-task gradients, independent of the 5x token imbalance
    params = [p for p in model.parameters() if p.requires_grad]
    g = torch.autograd.grad(loss, params, allow_unused=True)
    ga = torch.autograd.grad(la, params, allow_unused=True)
    gb = torch.autograd.grad(lb, params, allow_unused=True)
    for x, y, z in zip(g, ga, gb):
        if x is None:
            continue
        assert torch.allclose(x, 0.5 * y + 0.5 * z, atol=1e-6)
    # sanity: a global token mean would weight B 5x more than A
    glob = (la * 8 + lb * 40) / 48
    assert not torch.allclose(glob, loss, atol=1e-4) or abs(float(la - lb)) < 1e-4
    # the per-task accumulator was filled by the training-mode call
    assert tr._acc["n"] == 1 and abs(tr._acc["a"] - float(la)) < 1e-5 and abs(tr._acc["b"] - float(lb)) < 1e-5


def test_paired_dataset_uses_every_dialogue_once_per_epoch_and_repairs_each_epoch():
    fa, fb = fake_feats(7, 3, 1), fake_feats(7, 5, 2)
    ds = PairedDataset(fa, fb, seed=0)
    assert len(ds) == 7
    def pairs(epoch):
        ds.set_epoch(epoch)
        return [(tuple(ds[i]["a"]["input_ids"]), tuple(ds[i]["b"]["input_ids"])) for i in range(len(ds))]
    p0, p1 = pairs(0), pairs(1)
    ids_a = {tuple(f["input_ids"]) for f in fa}
    ids_b = {tuple(f["input_ids"]) for f in fb}
    for p in (p0, p1):
        assert {a for a, _ in p} == ids_a and {b for _, b in p} == ids_b            # every dialogue exactly once
    assert set(p0) != set(p1)                                                        # re-paired between epochs
    ds2 = PairedDataset(fa, fb, seed=0)
    ds2.set_epoch(1)
    assert [(tuple(ds2[i]["a"]["input_ids"]), tuple(ds2[i]["b"]["input_ids"])) for i in range(7)] == p1   # deterministic
    with pytest.raises(AssertionError):
        PairedDataset(fa, fb[:6], seed=0)


def test_collator_paired_and_plain():
    col = PadCollator(0)
    fa, fb = fake_feats(2, 3, 1), fake_feats(2, 9, 2)
    ds = PairedDataset(fa, fb, seed=0)
    out = col([ds[0], ds[1]])
    assert set(out) == {"a", "b"} and out["a"]["input_ids"].shape == (2, 9) and out["b"]["input_ids"].shape == (2, 15)
    assert (out["a"]["labels"][:, :6] == IGNORE_INDEX).all() and (out["a"]["attention_mask"].sum(1) == 9).all()
    plain = col([PlainDataset(fa)[0], PlainDataset(fb)[0]])
    assert plain["input_ids"].shape == (2, 15) and plain["labels"][0, 9:].eq(IGNORE_INDEX).all() and plain["attention_mask"][0, 9:].sum() == 0
    st = length_stats(fa)
    assert st["n"] == 2 and st["supervised_tokens_total"] == 6 and st["max"] == 9


def test_trainer_smoke_logs_per_task_losses_and_balanced_eval(tmp_path):
    from transformers import TrainingArguments
    model = tiny_model()
    fa, fb = fake_feats(8, 4, 1), fake_feats(8, 12, 2)
    va, vb = fake_feats(4, 4, 3), fake_feats(4, 12, 4)
    targs = TrainingArguments(output_dir=str(tmp_path / "ckpt"), report_to=["none"], per_device_train_batch_size=1, gradient_accumulation_steps=2,
                              per_device_eval_batch_size=2, num_train_epochs=1, max_steps=3, learning_rate=1e-3, logging_steps=1,
                              eval_strategy="no", save_strategy="no", remove_unused_columns=False, use_cpu=True, label_names=["labels"],
                              dataloader_num_workers=0, seed=0)
    train_ds = PairedDataset(fa, fb, 0)
    eval_sets = {"a": PlainDataset(va), "b": PlainDataset(vb)}
    tr = BalancedTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_sets["a"], data_collator=PadCollator(0),
                         eval_sets=eval_sets, callbacks=[PairingCallback(train_ds)])
    tr.train()
    logs = [h for h in tr.state.log_history if "loss" in h and "loss_a" in h]
    assert logs and all("loss_b" in h and h["microbatches"] == 2 for h in logs), tr.state.log_history
    m = tr.evaluate()
    assert abs(m["eval_loss"] - 0.5 * (m["eval_a_loss"] + m["eval_b_loss"])) < 1e-9
    assert any("eval_loss" in h for h in tr.state.log_history)


def test_check_mask_on_real_tokenizer_if_available():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tokenizer unavailable: {e!r}")
    from assistant_masking import build_input_and_labels, check_mask
    msgs = [{"role": "system", "content": "You are playing a puzzle."}, {"role": "user", "content": "Ask your first query."},
            {"role": "assistant", "content": "<belief>0.1, 0.2</belief>\n<query>A(0,0,1)</query>"}, {"role": "user", "content": "1"},
            {"role": "assistant", "content": "<guess>000000000000000000000000</guess>"}]
    f = build_input_and_labels(tok, msgs, True)
    chk = check_mask(tok, msgs, f)
    assert all(chk.values()), chk
    assert sum(1 for l in f["labels"] if l != IGNORE_INDEX) < len(f["labels"]) / 2
