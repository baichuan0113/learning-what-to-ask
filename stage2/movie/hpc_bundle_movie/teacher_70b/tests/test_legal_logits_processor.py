"""The exact token-trie constraint can never emit an excluded / malformed question or recommendation, and the trie's
canonical tokenisation equals the in-context tokenisation at the assistant boundary (CPU, real Llama-3.1 tokenizer)."""
import os
import random
import types

import pytest

from teacher_70b.tests.conftest import mock_teacher  # noqa: F401

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def tok():
    os.environ["HF_HUB_OFFLINE"] = "1"
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", local_files_only=True)
    except Exception as e:                                             # pragma: no cover - cache-dependent
        pytest.skip(f"Llama-3.1 tokenizer not cached: {e!r}")


def _enc(tok, s):
    return tok(s, add_special_tokens=False)["input_ids"]


def _titles(raw):
    from movie_task import normalize_title
    return ([normalize_title(t) for t in raw["seen_movies_names"]], [normalize_title(t) for t in raw["unseen_movies_names"]])


def test_trie_never_emits_an_excluded_question(tok, raw_train):
    from legal_logits_processor import greedy_decode_with_constraint, trie_spec
    from movie_task import ALL_PAIRS
    from sft_format import parse_question, question_text
    from structured_decoding import legal_question_map
    seen, _ = _titles(raw_train[0])
    V = len(tok)
    eos = [tok.convert_tokens_to_ids("<|eot_id|>")]
    rng = random.Random(0)
    for trial in range(30):
        asked = set(rng.sample(ALL_PAIRS, rng.randint(1, 189)))
        choices = list(legal_question_map(seen, asked))
        spec = trie_spec([_enc(tok, c) for c in choices], eos)
        a, b = rng.choice(sorted(asked))
        target = _enc(tok, question_text(seen[a], seen[b]) if trial % 2 else question_text(seen[b], seen[a]))   # an EXCLUDED string
        g = torch.Generator().manual_seed(trial)

        def score(out):                                  # adversarial: strongly prefers the excluded string's next token
            l = torch.randn(V, generator=g)
            if len(out) < len(target):
                l[target[len(out)]] += 50.0
            return l
        ids = greedy_decode_with_constraint(spec, score, max_steps=64)
        assert ids[-1] in eos
        text = tok.decode(ids[:-1], skip_special_tokens=True)
        assert text in choices, (text, len(choices))
        i, j = seen.index(parse_question(text, seen)[0]), seen.index(parse_question(text, seen)[1])
        assert (min(i, j), max(i, j)) not in asked


def test_final_trie_always_yields_a_legal_recommendation(tok, raw_train):
    from legal_logits_processor import greedy_decode_with_constraint, trie_spec
    from sft_format import parse_recommendation
    from structured_decoding import legal_recommend_map
    _, unseen = _titles(raw_train[1])
    choices = list(legal_recommend_map(unseen))
    V = len(tok)
    eos = [tok.convert_tokens_to_ids("<|eot_id|>")]
    spec = trie_spec([_enc(tok, c) for c in choices], eos)
    for trial in range(20):
        g = torch.Generator().manual_seed(100 + trial)
        ids = greedy_decode_with_constraint(spec, lambda out: torch.randn(V, generator=g), max_steps=48)
        assert ids[-1] in eos
        text = tok.decode(ids[:-1], skip_special_tokens=True)
        assert text in choices and parse_recommendation(text) in unseen


def test_canonical_tokenisation_matches_in_context_and_fits_max_tokens(tok, raw_train, cfg):
    """The trie is built from tok(s) of every legal string; inside the chat template the assistant content starts right
    after '<|end_header_id|>\\n\\n', so the tokenisation there must be identical (else the mask would reject the model's
    own tokens).  Also: every legal string + stop token fits the configured max_tokens."""
    from structured_decoding import legal_question_map, legal_recommend_map
    header = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True)
    assert header.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")
    tail = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    qmax, fmax = 0, 0
    for raw in raw_train[:2]:
        seen, unseen = _titles(raw)
        for s in legal_question_map(seen, set()):
            ids = _enc(tok, s)
            assert _enc(tok, tail + s)[-len(ids):] == ids, s
            qmax = max(qmax, len(ids))
        for s in legal_recommend_map(unseen):
            ids = _enc(tok, s)
            assert _enc(tok, tail + s)[-len(ids):] == ids, s
            fmax = max(fmax, len(ids))
    assert qmax + 1 <= int(cfg["decoding"]["question_max_tokens"]) and fmax + 1 <= int(cfg["decoding"]["final_max_tokens"])


def test_processor_batch_update_and_apply(tok, raw_train):
    """apply() masks only constrained rows; added / removed bookkeeping through the (stand-in) BatchUpdate contract."""
    from legal_logits_processor import EXTRA_KEY, LegalOutputLogitsProcessor, trie_spec
    from structured_decoding import legal_question_map
    seen, _ = _titles(raw_train[0])
    choices = list(legal_question_map(seen, {(0, 1)}))
    eos = [tok.convert_tokens_to_ids("<|eot_id|>")]
    V = len(tok)
    lp = LegalOutputLogitsProcessor(None, torch.device("cpu"), False)
    out0, out1 = [], []
    p0 = types.SimpleNamespace(extra_args={EXTRA_KEY: trie_spec([_enc(tok, c) for c in choices], eos)})
    p1 = types.SimpleNamespace(extra_args=None)
    lp.update_state(types.SimpleNamespace(batch_size=2, removed=[], added=[(0, p0, None, out0), (1, p1, None, out1)], moved=[]))
    assert set(lp.states) == {0}
    logits = torch.randn(2, V)
    before = logits[1].clone()
    lp.apply(logits)
    assert torch.equal(logits[1], before)                          # unconstrained row untouched
    allowed = (logits[0] > -1e30).nonzero().flatten().tolist()
    assert allowed == [_enc(tok, choices[0])[0]]                    # every legal string shares its first token
    out0.append(allowed[0])
    logits = torch.randn(2, V)
    lp.apply(logits)
    allowed2 = (logits[0] > -1e30).nonzero().flatten().tolist()
    assert allowed2 and set(allowed2) <= {_enc(tok, c)[1] for c in choices}
    lp.update_state(types.SimpleNamespace(batch_size=1, removed=[0], added=[], moved=[]))
    assert lp.states == {}
