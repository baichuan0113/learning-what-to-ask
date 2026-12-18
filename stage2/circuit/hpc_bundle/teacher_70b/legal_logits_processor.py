"""Exact constrained greedy decoding for the 70B teacher as a vLLM v1 logits processor.

Why this exists: vLLM's xgrammar backend produced an OVER-PERMISSIVE token mask for
some literal-alternation grammars (reproduced on CPU: for the 13 remaining legal
queries after a specific 11-query history the mask allowed ``<query>B(1,1,1)</query>``
although that string was not in the choice list), so an already-asked query could
slip through the "choice" constraint.  This module enforces the constraint exactly:

* ``kind = "trie"``  -- the allowed next tokens are the children of the current node
  of a token trie built from the canonical tokenisation of every legal candidate
  string; after a complete candidate only the stop tokens are allowed.
* ``kind = "bits"``  -- ``<guess>`` prefix tokens, then only pure-binary vocabulary
  tokens (``0``, ``1``, ``00``, ..., ``111``) until exactly ``n_bits`` bits are
  emitted, then the ``</guess>`` suffix tokens, then the stop tokens.

Both constraints only encode the PUBLIC output grammar (legal, not-yet-asked query
strings / a 24-bit table); no EIG or posterior information is involved.  Greedy
decoding under the mask = the highest-scoring legal completion token by token.

Per-request configuration travels in ``SamplingParams.extra_args[EXTRA_KEY]``; the
processor is registered with ``LLM(logits_processors=[FQCN])``.  It keeps a live
reference to each request's output-token list (vLLM's BatchUpdate contract) and
handles added / removed / moved requests through vLLM's own helper.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

try:                                                     # vLLM >= 0.10 v1 logits-processor API
    from vllm.v1.sample.logits_processor.builtin import process_dict_updates
    from vllm.v1.sample.logits_processor.interface import BatchUpdate, LogitsProcessor
except Exception:                                        # CPU unit tests without vLLM: minimal stand-ins
    LogitsProcessor = object                             # type: ignore
    BatchUpdate = object                                 # type: ignore

    def process_dict_updates(req_entries, batch_update, new_state):  # type: ignore
        if not batch_update:
            return False
        updated = False
        for index, params, prompt_tok_ids, output_tok_ids in batch_update.added:
            state = new_state(params, prompt_tok_ids, output_tok_ids)
            if state is not None:
                req_entries[index] = state
                updated = True
            elif req_entries.pop(index, None) is not None:
                updated = True
        for index in getattr(batch_update, "removed", []):
            if req_entries.pop(index, None) is not None:
                updated = True
        for a, b, direction in getattr(batch_update, "moved", []):
            sa, sb = req_entries.pop(a, None), req_entries.pop(b, None)
            if sa is not None:
                req_entries[b] = sa
            if sb is not None and getattr(direction, "name", "SWAP") == "SWAP":
                req_entries[a] = sb
            updated = updated or sa is not None or sb is not None
        return updated

EXTRA_KEY = "legal_output"
FQCN = "legal_logits_processor:LegalOutputLogitsProcessor"      # vLLM expects "module:qualname"
END = -1                                                 # trie marker: a complete candidate ends here
NEG_INF = float("-inf")


def build_trie(sequences: List[List[int]]) -> dict:
    root: dict = {}
    for seq in sequences:
        node = root
        for t in seq:
            node = node.setdefault(int(t), {})
        node[END] = True
    return root


class _State:
    __slots__ = ("kind", "out", "root", "eos", "prefix", "suffix", "n_bits", "bit_len")

    def __init__(self, spec: dict, out: List[int]):
        self.kind = spec["kind"]
        self.out = out                                   # live reference to the request's output token ids
        self.eos = [int(t) for t in spec["eos"]]
        if self.kind == "trie":
            self.root = build_trie(spec["sequences"])
        elif self.kind == "bits":
            self.prefix = [int(t) for t in spec["prefix"]]
            self.suffix = [int(t) for t in spec["suffix"]]
            self.n_bits = int(spec["n_bits"])
            self.bit_len = {int(t): int(n) for t, n in spec["bit_tokens"].items()}
        else:
            raise ValueError(self.kind)

    def allowed(self) -> List[int]:
        out = self.out
        if self.kind == "trie":
            node = self.root
            for t in out:
                node = node.get(int(t))
                if node is None:
                    return []                            # off-trie (cannot happen under the mask): stop
            allowed = [t for t in node if t != END]
            if END in node:
                allowed = allowed + self.eos
            return allowed
        i, n = 0, len(out)
        for t in self.prefix:
            if i >= n:
                return [t]
            if int(out[i]) != t:
                return []
            i += 1
        bits = 0
        while i < n and bits < self.n_bits:
            L = self.bit_len.get(int(out[i]))
            if L is None or bits + L > self.n_bits:
                return []
            bits += L
            i += 1
        if bits < self.n_bits:
            return [t for t, L in self.bit_len.items() if L <= self.n_bits - bits] if i == n else []
        for t in self.suffix:
            if i >= n:
                return [t]
            if int(out[i]) != t:
                return []
            i += 1
        return self.eos if i == n else []


class LegalOutputLogitsProcessor(LogitsProcessor):
    """Sparse per-request exact output constraint (see module docstring)."""

    def __init__(self, vllm_config=None, device: Optional[torch.device] = None, is_pin_memory: bool = False):
        self.states: Dict[int, _State] = {}
        self.device = device

    def is_argmax_invariant(self) -> bool:
        return False

    @staticmethod
    def _new_state(params, prompt_tok_ids, output_tok_ids) -> Optional[_State]:
        extra = getattr(params, "extra_args", None) or {}
        spec = extra.get(EXTRA_KEY)
        return _State(spec, output_tok_ids) if spec else None

    def update_state(self, batch_update: Optional[BatchUpdate]) -> None:
        process_dict_updates(self.states, batch_update, self._new_state)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.states:
            return logits
        for idx, st in self.states.items():
            if idx >= logits.shape[0]:
                continue
            allowed = st.allowed() or st.eos           # never leave a row fully masked: force a stop token
            row = logits[idx]
            keep = row[allowed].clone()
            row.fill_(NEG_INF)
            row[allowed] = keep
        return logits


def trie_spec(candidate_token_ids: List[List[int]], eos: List[int]) -> dict:
    return {"kind": "trie", "sequences": [list(map(int, s)) for s in candidate_token_ids], "eos": list(map(int, eos))}


def bits_spec(prefix: List[int], suffix: List[int], bit_tokens: Dict[int, int], n_bits: int, eos: List[int]) -> dict:
    return {"kind": "bits", "prefix": list(map(int, prefix)), "suffix": list(map(int, suffix)),
            "bit_tokens": {int(t): int(n) for t, n in bit_tokens.items()}, "n_bits": int(n_bits), "eos": list(map(int, eos))}


def binary_vocab_tokens(tok, max_len: int = 3) -> Dict[int, int]:
    """Vocabulary tokens whose text is a pure 0/1 string of length 1..max_len -> {token_id: length}."""
    import re
    return {int(tid): len(s) for s, tid in tok.get_vocab().items() if re.fullmatch(r"[01]{1,%d}" % max_len, s)}


def greedy_decode_with_constraint(spec: dict, score_fn, max_steps: int = 48) -> List[int]:
    """Reference/greedy decoder used by the unit tests: score_fn(out_ids) -> 1-D logits tensor."""
    st = _State(spec, [])
    out: List[int] = []
    st.out = out
    for _ in range(max_steps):
        allowed = st.allowed() or st.eos
        logits = score_fn(out).clone()
        keep = logits[allowed].clone()
        logits.fill_(NEG_INF)
        logits[allowed] = keep
        t = int(torch.argmax(logits))
        out.append(t)
        if t in st.eos:
            break
    return out
