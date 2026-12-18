"""The exact trie / bits constraint can never emit an excluded or malformed string (CPU, real Llama-3.1 tokenizer)."""
import os
import random
import re

import pytest
import torch

from teacher_70b.tests.conftest import BUNDLE  # noqa: F401

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def tok():
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", local_files_only=True)


def _enc(tok, s):
    return tok(s, add_special_tokens=False)["input_ids"]


def test_trie_constraint_never_emits_excluded_query(tok):
    from legal_logits_processor import greedy_decode_with_constraint, trie_spec
    from sft_format import parse_query
    from structured_decoding import ALL_QUERY_STRINGS, legal_query_choices
    V = len(tok)
    eos = [tok.convert_tokens_to_ids("<|eot_id|>")]
    rng = random.Random(0)
    for trial in range(40):
        asked = {a: 0 for a in rng.sample(range(24), rng.randint(0, 23))}
        choices = legal_query_choices(asked)
        spec = trie_spec([_enc(tok, c) for c in choices], eos)
        # adversarial scorer: strongly prefers the tokens of an EXCLUDED query (if any), random otherwise
        excluded = [q for q in ALL_QUERY_STRINGS if q not in choices]
        target = _enc(tok, rng.choice(excluded)) if excluded else None
        g = torch.Generator().manual_seed(trial)

        def score(out):
            l = torch.randn(V, generator=g)
            if target is not None and len(out) < len(target):
                l[target[len(out)]] += 50.0
            return l
        ids = greedy_decode_with_constraint(spec, score)
        assert ids[-1] in eos
        text = tok.decode(ids[:-1], skip_special_tokens=True)
        assert text in choices, (text, choices)
        assert parse_query(text) not in asked


def test_trie_reproduces_the_xgrammar_failure_case_correctly(tok):
    from legal_logits_processor import greedy_decode_with_constraint, trie_spec
    from sft_format import parse_query
    from structured_decoding import legal_query_choices
    seq = ['A(0,0,0)', 'A(1,1,1)', 'A(0,1,1)', 'B(0,0,0)', 'B(1,1,1)', 'C(0,0,0)', 'C(1,1,1)', 'A(1,0,0)', 'B(0,1,1)', 'C(0,1,1)', 'A(1,1,0)']
    asked = {parse_query(f"<query>{q}</query>"): 0 for q in seq}
    choices = legal_query_choices(asked)
    assert "<query>B(1,1,1)</query>" not in choices and len(choices) == 13
    eos = [128009]
    bad = _enc(tok, "<query>B(1,1,1)</query>")
    V = len(tok)

    def score(out):                                     # the model "wants" B(1,1,1) at every step
        l = torch.zeros(V)
        if len(out) < len(bad):
            l[bad[len(out)]] = 10.0
        return l
    ids = greedy_decode_with_constraint(trie_spec([_enc(tok, c) for c in choices], eos), score)
    text = tok.decode(ids[:-1], skip_special_tokens=True)
    assert text == "<query>B(1,1,0)</query>", text          # closest legal completion of the preferred prefix


def test_bits_constraint_always_yields_24_bit_guess(tok):
    from legal_logits_processor import binary_vocab_tokens, bits_spec, greedy_decode_with_constraint
    from sft_format import parse_guess
    V = len(tok)
    eos = [128009]
    bt = binary_vocab_tokens(tok)
    assert len(bt) == 14 and set(bt.values()) == {1, 2, 3}
    spec = bits_spec(_enc(tok, "<guess>"), _enc(tok, "</guess>"), bt, 24, eos)
    for trial in range(30):
        g = torch.Generator().manual_seed(100 + trial)
        ids = greedy_decode_with_constraint(spec, lambda out: torch.randn(V, generator=g))
        assert ids[-1] in eos
        text = tok.decode(ids[:-1], skip_special_tokens=True)
        assert re.fullmatch(r"<guess>[01]{24}</guess>", text), text
        parse_guess(text)


def test_processor_batch_update_and_apply(tok):
    """apply() masks only constrained rows; moved/removed bookkeeping via vLLM's helper (or the CPU stand-in)."""
    import types
    from legal_logits_processor import EXTRA_KEY, LegalOutputLogitsProcessor, trie_spec
    from structured_decoding import legal_query_choices
    eos = [128009]
    V = len(tok)
    lp = LegalOutputLogitsProcessor(None, torch.device("cpu"), False)
    out0, out1 = [], []
    p0 = types.SimpleNamespace(extra_args={EXTRA_KEY: trie_spec([_enc(tok, c) for c in legal_query_choices({0: 1})], eos)})
    p1 = types.SimpleNamespace(extra_args=None)
    upd = types.SimpleNamespace(batch_size=2, removed=[], added=[(0, p0, None, out0), (1, p1, None, out1)], moved=[])
    lp.update_state(upd)
    assert set(lp.states) == {0}
    logits = torch.randn(2, V)
    before = logits[1].clone()
    lp.apply(logits)
    assert torch.equal(logits[1], before)                    # unconstrained row untouched
    allowed = (logits[0] > -1e30).nonzero().flatten().tolist()
    assert allowed == [_enc(tok, "<query>A(0,0,0)</query>")[0]]   # only '<' at step 0
    out0.append(allowed[0])
    logits = torch.randn(2, V)                               # vLLM hands the processor fresh logits every step
    lp.apply(logits)
    assert (logits[0] > -1e30).sum() == 1                    # then only 'query'
    lp.update_state(types.SimpleNamespace(batch_size=1, removed=[0], added=[], moved=[]))
    assert lp.states == {}
