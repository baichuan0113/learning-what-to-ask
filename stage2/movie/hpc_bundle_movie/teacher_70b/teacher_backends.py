"""Teacher backends for the 70B Movie Recommendation rollout.

* ``VLLMTeacher``  -- meta-llama/Llama-3.1-70B-Instruct in full BF16 with tensor
  parallelism, continuous batching, prefix caching and the EXACT legal-string
  constraint of ``legal_logits_processor.py`` (a vLLM v1 logits processor that
  restricts every generated token to the prefix trie of the request's legal
  strings; loaded by fully-qualified class name, so ``teacher_70b`` must be on
  ``PYTHONPATH`` for the vLLM worker processes).  Prompts are rendered with the HF
  chat template exactly like the 8B student (``add_generation_prompt=True``,
  ``add_special_tokens=False``) and passed as token ids.
* ``MockTeacher``  -- CPU stand-in for unit tests / dry runs.  It sees ONLY the
  model-visible transcript (it re-parses the seen / unseen tables and the
  question / answer history from the messages) and honours the same constraint
  objects.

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
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

from legal_logits_processor import EXTRA_KEY, FQCN, trie_spec  # noqa: E402
from movie_task import ALL_PAIRS, N_SEEN, N_UNSEEN, normalize_title  # noqa: E402
from particle_eig_diagnostics import ReferencePosterior  # noqa: E402
from sft_format import parse_answer, parse_question, question_text, recommend_text  # noqa: E402
from structured_decoding import legal_question_map, legal_recommend_map  # noqa: E402

_MOVIE_LINE_RE = re.compile(r"^(\d+)\. (.*): ([0-9., ]+)$")
LAST_TURN_MARKER = "Your question budget is exhausted"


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
        from vllm.inputs import TokensPrompt
        self._SamplingParams, self._TokensPrompt = SamplingParams, TokensPrompt
        eng, dec = cfg["engine"], cfg["decoding"]
        assert dec["do_sample"] is False and float(dec["temperature"]) == 0.0, "teacher decoding must be greedy"
        assert eng["dtype"] == "bfloat16", "teacher precision must stay BF16 (never quantized)"
        self.constraint_engine = eng.get("constraint_engine", "trie_logits_processor")
        assert self.constraint_engine in ("trie_logits_processor", "none"), self.constraint_engine
        extra = {"logits_processors": [FQCN]} if self.constraint_engine == "trie_logits_processor" else {}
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
        self.max_model_len = int(eng["max_model_len"])
        self.cfg = cfg
        self.model_config = getattr(getattr(self.llm, "llm_engine", None), "model_config", None)

    def encode(self, messages: List[dict]) -> List[int]:
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _cand(self, s: str) -> List[int]:
        if s not in self._cand_ids:                      # canonical tokenisation == in-context tokenisation (verified in tests)
            self._cand_ids[s] = self.tok(s, add_special_tokens=False)["input_ids"]
        return self._cand_ids[s]

    def _extra(self, constraint: Optional[dict], max_tokens: int) -> Optional[dict]:
        """Exact mask spec for legal_logits_processor (constraint_engine == trie_logits_processor)."""
        if constraint is None or self.constraint_engine == "none":
            return None
        if "choice" in constraint:
            seqs = [self._cand(c) for c in constraint["choice"]]
            longest = max(len(s) for s in seqs)
            if longest + 1 > max_tokens:
                raise RuntimeError(f"STOP: max_tokens={max_tokens} < longest legal string ({longest} tokens) + stop token")
            return {EXTRA_KEY: trie_spec(seqs, self.stop_ids)}
        raise ValueError(constraint)

    def _params(self, r: dict):
        mt = int(r["max_tokens"])
        common = dict(temperature=0.0, max_tokens=mt, seed=self.seed, stop_token_ids=self.stop_ids, skip_special_tokens=True)
        extra = self._extra(r.get("constraint"), mt)
        return self._SamplingParams(**common, extra_args=extra) if extra else self._SamplingParams(**common)

    def generate(self, requests: List[dict]) -> List[dict]:
        ids = [self.encode(r["messages"]) for r in requests]
        for r, p in zip(requests, ids):
            if len(p) + int(r["max_tokens"]) > self.max_model_len:
                raise RuntimeError(f"STOP: prompt {len(p)} + max_tokens {r['max_tokens']} > max_model_len {self.max_model_len}")
        prompts = [self._TokensPrompt(prompt_token_ids=p) for p in ids]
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
                "constraint_engine": self.constraint_engine, "stop_token_ids": self.stop_ids,
                "load_seconds": self.load_seconds, "tokenizer": tokenizer_fingerprint(self.tok)}


# ---------------------------------------------------------------------------
def parse_config_message(text: str) -> Tuple[List[str], List[List[float]], List[str], List[List[float]]]:
    """Seen / unseen titles and scores parsed back from the PUBLIC configuration message."""
    seen_t, seen_s, unseen_t, unseen_s = [], [], [], []
    section = None
    for line in text.splitlines():
        if line.startswith("Seen movies"):
            section = "seen"
            continue
        if line.startswith("Unseen movies"):
            section = "unseen"
            continue
        m = _MOVIE_LINE_RE.match(line)
        if m and section:
            title, scores = m.group(2), [float(x) for x in m.group(3).split(",")]
            (seen_t if section == "seen" else unseen_t).append(normalize_title(title))
            (seen_s if section == "seen" else unseen_s).append(scores)
    assert len(seen_t) == N_SEEN and len(unseen_t) == N_UNSEEN, (len(seen_t), len(unseen_t))
    return seen_t, seen_s, unseen_t, unseen_s


class MockTeacher(TeacherBackend):
    """Deterministic CPU policy that only reads the model-visible transcript.

    policy: 'first' (first legal string), 'random' (seeded), 'eig' (BALD-EIG greedy under a small
            grid-particle posterior built from the PUBLIC history -- an information-seeker that exercises
            the pipeline end to end).
    final:  'first' (first legal recommendation) or 'map' (posterior mode of the best unseen movie).
    malformed_every: if set, every k-th UNCONSTRAINED request returns garbage (fallback tests).
    """
    name = "mock"

    def __init__(self, policy: str = "eig", final: str = "map", seed: int = 0, malformed_every: Optional[int] = None,
                 n_particles: int = 3000):
        assert policy in ("first", "random", "eig") and final in ("first", "map")
        self.policy, self.final, self.seed, self.malformed_every = policy, final, seed, malformed_every
        self.n_particles = int(n_particles)
        self._n = 0
        self._posteriors: Dict[str, ReferencePosterior] = {}
        self._tables: Dict[str, tuple] = {}

    @staticmethod
    def public_state(messages: List[dict]):
        """(seen titles, seen scores, unseen titles, unseen scores, [(i, j, answer)], is_final) from the transcript."""
        seen_t, seen_s, unseen_t, unseen_s = parse_config_message(messages[1]["content"])
        hist = []
        is_final = messages[-1]["role"] == "user" and messages[-1]["content"].startswith(LAST_TURN_MARKER)
        for k in range(2, len(messages) - 1, 2):
            if messages[k]["role"] == "assistant" and messages[k + 1]["role"] == "user":
                try:
                    a, b = parse_question(messages[k]["content"], seen_t)
                    y = parse_answer(messages[k + 1]["content"])
                except ValueError:
                    continue
                hist.append((seen_t.index(a), seen_t.index(b), y))
        return seen_t, seen_s, unseen_t, unseen_s, hist, is_final

    def _posterior(self, key: str, seen_s, unseen_s, hist) -> ReferencePosterior:
        if key not in self._posteriors:
            self._posteriors[key] = ReferencePosterior(seen_s, unseen_s, n_particles=self.n_particles, seed=self.seed)
        ref = self._posteriors[key]
        ref.reset()
        for i, j, y in hist:
            ref.update(i, j, y)
        return ref

    def _one(self, r: dict) -> str:
        self._n += 1
        con = r.get("constraint")
        msgs = r["messages"]
        seen_t, seen_s, unseen_t, unseen_s, hist, is_final = self.public_state(msgs)
        key = hashlib.sha256(msgs[1]["content"].encode()).hexdigest()
        rng = np.random.RandomState(self.seed + self._n)
        if con is None and self.malformed_every and self._n % self.malformed_every == 0:
            return "I think the user would enjoy something with a fast pace..."
        if is_final:
            choices = list(con["choice"]) if con else list(legal_recommend_map(unseen_t))
            if self.final == "first":
                return choices[0]
            ref = self._posterior(key, seen_s, unseen_s, hist)
            mass = np.bincount(ref.best_unseen, weights=ref.w, minlength=N_UNSEEN)
            return recommend_text(unseen_t[int(np.argmax(mass))])
        asked = [(i, j) for i, j, _ in hist]
        legal = legal_question_map(seen_t, asked)
        choices = list(con["choice"]) if con else list(legal)
        if self.policy == "first":
            return choices[0]
        if self.policy == "random":
            return choices[rng.randint(len(choices))]
        ref = self._posterior(key, seen_s, unseen_s, hist)
        eig = ref.eig_all_pairs()
        asked_set = {(min(a, b), max(a, b)) for a, b in asked}
        best, best_eig = None, -1.0
        for k, (a, b) in enumerate(ALL_PAIRS):
            if (a, b) not in asked_set and eig[k] > best_eig:
                best, best_eig = (a, b), float(eig[k])
        s = question_text(seen_t[best[0]], seen_t[best[1]])
        assert s in legal
        return s

    def generate(self, requests: List[dict]) -> List[dict]:
        out = []
        for r in requests:
            text = self._one(r)
            n_turns = max(0, (len(r["messages"]) - 2) // 2)
            out.append({"text": text, "prompt_tokens": 3200 + 35 * n_turns, "new_tokens": max(1, len(text) // 4),
                        "finish_reason": "stop"})
        return out

    def info(self) -> dict:
        return {"backend": "mock", "policy": self.policy, "final": self.final, "seed": self.seed,
                "n_particles": self.n_particles, "constraint_engine": "mock_choice"}


def make_backend(cfg: dict, backend: str = "vllm", **mock_kwargs) -> TeacherBackend:
    if backend == "vllm":
        return VLLMTeacher(cfg)
    if backend == "mock":
        return MockTeacher(**mock_kwargs)
    raise ValueError(backend)
