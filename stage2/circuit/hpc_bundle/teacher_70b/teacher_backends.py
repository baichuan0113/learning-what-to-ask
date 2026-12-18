"""Teacher backends for the 70B rollout.

* ``VLLMTeacher``  -- meta-llama/Llama-3.1-70B-Instruct in full BF16 with tensor
  parallelism, continuous batching, prefix caching and xgrammar structured
  outputs (plan sections 5, 7, 8, 10, 12).  Prompts are rendered with the HF
  chat template exactly like the 8B evaluator (``add_generation_prompt=True``,
  ``add_special_tokens=False``) and passed as token ids.
* ``MockTeacher``  -- CPU stand-in for unit tests / dry runs.  It sees ONLY the
  model-visible transcript (it re-parses components / queries / answers from
  the messages) and honours the same constraint objects.

A backend receives a list of requests ``{"messages", "constraint", "max_tokens"}``
and returns, in the same order, ``{"text", "prompt_tokens", "new_tokens",
"finish_reason"}``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

from circuit_hypotheses import N_ACTIONS, build_hypothesis_space  # noqa: E402
from legal_logits_processor import EXTRA_KEY, FQCN, binary_vocab_tokens, bits_spec, trie_spec  # noqa: E402
from structured_decoding import GUESS_REGEX  # noqa: E402
from circuit_validation import ExactBayes  # noqa: E402
from sft_format import parse_answer, parse_query  # noqa: E402

_COMP_RE = re.compile(r"AND=(\d+), OR=(\d+), NOT=(\d+)")


def tokenizer_fingerprint(tok) -> dict:
    vocab = json.dumps(tok.get_vocab(), sort_keys=True).encode()
    return {"vocab_sha256": hashlib.sha256(vocab).hexdigest(),
            "chat_template_sha256": hashlib.sha256((tok.chat_template or "").encode()).hexdigest(),
            "eos_token": tok.eos_token, "eos_token_id": tok.eos_token_id, "vocab_size": len(tok)}


class TeacherBackend:
    name = "abstract"

    def generate(self, requests: List[dict]) -> List[dict]:
        raise NotImplementedError

    def info(self) -> dict:
        return {"backend": self.name}


# ---------------------------------------------------------------------------
class VLLMTeacher(TeacherBackend):
    name = "vllm"

    def __init__(self, cfg: dict):
        from vllm import LLM, SamplingParams
        from vllm.config import StructuredOutputsConfig
        from vllm.inputs import TokensPrompt
        from vllm.sampling_params import StructuredOutputsParams
        self._SamplingParams, self._TokensPrompt, self._SOP = SamplingParams, TokensPrompt, StructuredOutputsParams
        eng, dec = cfg["engine"], cfg["decoding"]
        assert dec["do_sample"] is False and float(dec["temperature"]) == 0.0, "teacher decoding must be greedy"
        assert eng["dtype"] == "bfloat16", "teacher precision must stay BF16 (never quantized)"
        self.constraint_engine = eng.get("constraint_engine", "xgrammar")
        assert self.constraint_engine in ("trie_logits_processor", "xgrammar"), self.constraint_engine
        extra = {"logits_processors": [FQCN]} if self.constraint_engine == "trie_logits_processor" else \
            {"structured_outputs_config": StructuredOutputsConfig(backend=eng["structured_outputs_backend"])}
        t0 = time.time()
        self.llm = LLM(model=cfg["teacher_model"], revision=cfg["teacher_revision"],
                       tokenizer_revision=cfg["teacher_revision"],
                       tensor_parallel_size=int(eng["tensor_parallel_size"]), dtype=eng["dtype"],
                       max_model_len=int(eng["max_model_len"]),
                       gpu_memory_utilization=float(eng["gpu_memory_utilization"]),
                       max_num_seqs=int(eng["max_num_seqs"]), seed=int(dec["seed"]),
                       enable_prefix_caching=bool(eng["enable_prefix_caching"]),
                       enforce_eager=bool(eng["enforce_eager"]), **extra)
        self.load_seconds = time.time() - t0
        self.tok = self.llm.get_tokenizer()
        self._cand_ids: Dict[str, List[int]] = {}
        self._bit_tokens = binary_vocab_tokens(self.tok)
        self._guess_prefix = self.tok("<guess>", add_special_tokens=False)["input_ids"]
        self._guess_suffix = self.tok("</guess>", add_special_tokens=False)["input_ids"]
        gen_cfg = None
        eos = {int(self.tok.eos_token_id)}
        try:
            from transformers import GenerationConfig
            gc = GenerationConfig.from_pretrained(cfg["teacher_model"], revision=cfg["teacher_revision"],
                                                  local_files_only=bool(eng.get("local_files_only", True)))
            g = gc.eos_token_id
            if g is not None:
                eos.update(int(x) for x in (g if isinstance(g, (list, tuple)) else [g]))
        except Exception:
            pass
        self.stop_ids = sorted(eos)
        self.seed = int(dec["seed"])
        self.cfg = cfg
        self.model_config = getattr(getattr(self.llm, "llm_engine", None), "model_config", None)
        del gen_cfg

    def encode(self, messages: List[dict]) -> List[int]:
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _so(self, constraint: Optional[dict]):
        """vLLM structured-outputs params (constraint_engine == xgrammar)."""
        if constraint is None:
            return None
        if "choice" in constraint:
            return self._SOP(choice=list(constraint["choice"]))
        if "regex" in constraint:
            return self._SOP(regex=constraint["regex"])
        raise ValueError(constraint)

    def _cand(self, s: str) -> List[int]:
        if s not in self._cand_ids:                      # canonical tokenisation == in-context tokenisation (verified)
            self._cand_ids[s] = self.tok(s, add_special_tokens=False)["input_ids"]
        return self._cand_ids[s]

    def _extra(self, constraint: Optional[dict]) -> Optional[dict]:
        """Exact mask spec for legal_logits_processor (constraint_engine == trie_logits_processor)."""
        if constraint is None:
            return None
        if "choice" in constraint:
            return {EXTRA_KEY: trie_spec([self._cand(c) for c in constraint["choice"]], self.stop_ids)}
        if "regex" in constraint:
            assert constraint["regex"] == GUESS_REGEX, constraint
            return {EXTRA_KEY: bits_spec(self._guess_prefix, self._guess_suffix, self._bit_tokens, 24, self.stop_ids)}
        raise ValueError(constraint)

    def _params(self, r: dict):
        common = dict(temperature=0.0, max_tokens=int(r["max_tokens"]), seed=self.seed,
                      stop_token_ids=self.stop_ids, skip_special_tokens=True)
        if self.constraint_engine == "trie_logits_processor":
            return self._SamplingParams(**common, extra_args=self._extra(r.get("constraint")))
        return self._SamplingParams(**common, structured_outputs=self._so(r.get("constraint")))

    def generate(self, requests: List[dict]) -> List[dict]:
        prompts = [self._TokensPrompt(prompt_token_ids=self.encode(r["messages"])) for r in requests]
        sps = [self._params(r) for r in requests]
        outs = self.llm.generate(prompts, sps, use_tqdm=False)
        assert len(outs) == len(requests)
        res = []
        for o in outs:
            c = o.outputs[0]
            res.append({"text": c.text, "prompt_tokens": len(o.prompt_token_ids), "new_tokens": len(c.token_ids),
                        "finish_reason": c.finish_reason})
        return res

    def info(self) -> dict:
        eng = self.cfg["engine"]
        mc = self.model_config
        return {"backend": "vllm", "vllm_version": __import__("vllm").__version__,
                "model": self.cfg["teacher_model"], "revision": self.cfg["teacher_revision"],
                "dtype": str(getattr(mc, "dtype", eng["dtype"])), "tensor_parallel_size": eng["tensor_parallel_size"],
                "max_model_len": eng["max_model_len"], "max_num_seqs": eng["max_num_seqs"],
                "gpu_memory_utilization": eng["gpu_memory_utilization"],
                "enable_prefix_caching": eng["enable_prefix_caching"], "enforce_eager": eng["enforce_eager"],
                "constraint_engine": self.constraint_engine,
                "structured_outputs_backend": eng["structured_outputs_backend"] if self.constraint_engine == "xgrammar" else None,
                "stop_token_ids": self.stop_ids, "load_seconds": self.load_seconds,
                "tokenizer": tokenizer_fingerprint(self.tok)}


# ---------------------------------------------------------------------------
class MockTeacher(TeacherBackend):
    """Deterministic CPU policy that only reads the model-visible transcript.

    policy: 'first' (first allowed choice), 'random' (seeded), 'eig' (exact-EIG greedy on the
    public history -- a perfect information-seeker, used to exercise the pipeline end to end).
    final:  'zeros' or 'map' (exact posterior MAP from the public history).
    malformed_every: if set, every k-th UNCONSTRAINED request returns garbage (fallback tests).
    """
    name = "mock"

    def __init__(self, policy: str = "first", final: str = "map", seed: int = 0, malformed_every: Optional[int] = None):
        assert policy in ("first", "random", "eig") and final in ("zeros", "map")
        self.policy, self.final, self.seed, self.malformed_every = policy, final, seed, malformed_every
        self._n = 0
        self._spaces: Dict[tuple, np.ndarray] = {}

    @staticmethod
    def _public_state(messages: List[dict]):
        comp = _COMP_RE.search(messages[1]["content"])
        inv = tuple(int(x) for x in comp.groups())
        hist = []
        for k in range(2, len(messages) - 1, 2):
            if messages[k]["role"] == "assistant" and messages[k + 1]["role"] == "user":
                try:
                    a = parse_query(messages[k]["content"])
                    y = parse_answer(messages[k + 1]["content"])
                    hist.append((a, y))
                except ValueError:
                    pass
        return inv, hist

    def _posterior(self, inv, hist) -> ExactBayes:
        if inv not in self._spaces:
            self._spaces[inv] = build_hypothesis_space(inv)[1]
        b = ExactBayes(self._spaces[inv])
        for a, y in hist:
            b.observe(a, y)
        return b

    def _one(self, r: dict) -> str:
        self._n += 1
        con = r.get("constraint")
        msgs = r["messages"]
        inv, hist = self._public_state(msgs)
        rng = np.random.RandomState(self.seed + self._n)
        if con is None and self.malformed_every and self._n % self.malformed_every == 0:
            return "Let me think about circuit A first..."
        is_final = msgs[-1]["role"] == "user" and msgs[-1]["content"].startswith("Your query budget is exhausted")
        if is_final:
            if self.final == "zeros":
                return "<guess>" + "0" * 24 + "</guess>"
            b = self._posterior(inv, hist)
            idx = int(np.argmax(b.w))
            return "<guess>" + "".join(str(int(x)) for x in self._spaces[inv][idx]) + "</guess>"
        asked = {a for a, _ in hist}
        from sft_format import action_to_query_text
        choices = list(con["choice"]) if con and "choice" in con else \
            [action_to_query_text(a) for a in range(N_ACTIONS) if a not in asked]
        if self.policy == "first":
            return choices[0]
        if self.policy == "random":
            return choices[rng.randint(len(choices))]
        b = self._posterior(inv, hist)
        acts = np.array([parse_query(c) for c in choices])
        eig = b.eig_bits(acts)
        return choices[int(np.argmax(eig))]

    def generate(self, requests: List[dict]) -> List[dict]:
        out = []
        for r in requests:
            text = self._one(r)
            out.append({"text": text, "prompt_tokens": 900 + 10 * ((len(r["messages"]) - 2) // 2),
                        "new_tokens": len(text) // 3, "finish_reason": "stop"})
        return out

    def info(self) -> dict:
        return {"backend": "mock", "policy": self.policy, "final": self.final, "seed": self.seed}


def make_backend(cfg: dict, backend: str = "vllm", **mock_kwargs) -> TeacherBackend:
    if backend == "vllm":
        return VLLMTeacher(cfg)
    if backend == "mock":
        return MockTeacher(**mock_kwargs)
    raise ValueError(backend)
