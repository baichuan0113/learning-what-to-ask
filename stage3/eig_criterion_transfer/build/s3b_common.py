"""Stage 3b (EIG criterion transfer): the common ranking-example schema, the frozen task-agnostic ranking prompt, teacher
targets and deterministic RNG helpers (plan stage3b sections 2-3, 6-7, 10-11).  No task-specific code here."""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Dict, List, Optional, Sequence

import numpy as np

STAGE3B = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STAGE3 = os.path.abspath(os.path.join(STAGE3B, ".."))
STAGE2 = os.path.join(os.path.dirname(STAGE3), "stage2")
SCHEMA_VERSION = "stage3b_ranking_v1"
K = 8
LETTERS = tuple("ABCDEFGH")
TAU_D = 1.0                      # soft-target temperature on z-scored EIG (plan 3.4)
TIE_TOL = {"circuit": 1e-9, "word": 1e-9, "movie": 1e-6}       # the frozen evaluators' tie tolerances
CONTRAST_TOL = 1e-3              # amendment 3: sets whose EIG spread (max - min) < tol are 'low_contrast' and excluded from the primary metrics
EIG_UNITS = {"circuit": "bits", "word": "nats", "movie": "nats"}
REFERENCE_METHOD = {"circuit": "exact version-space EIG (circuit_validation.ExactBayes.eig_bits)",
                    "word": "exact feedback-partition EIG over the consistent set (stage1_word_guess.eig.eig_exact)",
                    "movie": "200k-particle reference posterior BALD EIG (particle_eig_diagnostics.ReferencePosterior.eig_all_pairs, seed 0, tau 0.1)"}
TASK_NAMES = {"circuit": "Circuit Decoding", "movie": "Movie Recommendation", "word": "word guess"}
# candidate letters are the first assistant token after the Llama-3.1 chat template's assistant header (ids checked by the preflight)
PROMPT_TEMPLATE = ("You are choosing the next information-gathering action.\n\n"
                   "Task:\n{task}\n\n"
                   "Interaction history:\n{history}\n\n"
                   "Candidate actions:\n{candidates}\n\n"
                   "Choose the action expected to provide the most information about the unknown hidden state.\n"
                   "Answer with exactly one candidate letter.\n"
                   "Answer:")
NO_HISTORY = "(none yet)"


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prompt_template_sha256() -> str:
    return sha256_text(PROMPT_TEMPLATE)


def rng_for(seed: int, *keys) -> np.random.RandomState:
    """A RandomState keyed by (seed, keys...) through sha256: reproducible, independent of iteration order."""
    h = hashlib.sha256(json.dumps([int(seed)] + [str(k) for k in keys]).encode()).digest()
    return np.random.RandomState(int.from_bytes(h[:4], "little"))


def render_history(pairs: Sequence[Sequence[str]]) -> str:
    """Track C canonical rendering (amendment 5): one line per past turn, '<action>PAYLOAD</action> -> feedback'."""
    if not pairs:
        return NO_HISTORY
    return "\n".join(f"{k}. <action>{a}</action> -> {fb}" for k, (a, fb) in enumerate(pairs, 1))


def render_candidates(payloads: Sequence[str]) -> str:
    assert len(payloads) == K, len(payloads)
    return "\n".join(f"{L}. {p}" for L, p in zip(LETTERS, payloads))


def render_prompt(task_text: str, history_text: str, payloads: Sequence[str]) -> str:
    return PROMPT_TEMPLATE.format(task=task_text, history=history_text, candidates=render_candidates(payloads))


def soft_targets(eig: Sequence[float], tau: float = TAU_D) -> List[float]:
    """Within-set z-score, then softmax at temperature tau (plan 3.4); a constant set gives the uniform distribution."""
    g = np.asarray(eig, dtype=np.float64)
    z = (g - g.mean()) / (g.std() + 1e-8)
    p = np.exp(z / tau - (z / tau).max())
    p = p / p.sum()
    return [float(x) for x in p]


def optimal_ids(eig: Sequence[float], tol: float) -> List[str]:
    g = np.asarray(eig, dtype=np.float64)
    m = float(g.max())
    return [LETTERS[j] for j in range(len(g)) if g[j] >= m - tol]


def quantile_turns(n_turns: int, n_states: int) -> List[int]:
    """Deterministic state selection (plan section 8): unique indices nearest to {0, (T-1)/3, 2(T-1)/3, T-1} (n_states = 4)
    or {0, T-1} (n_states = 2) among the eligible decision turns 0..n_turns-1."""
    if n_turns <= 0:
        return []
    if n_states >= 4:
        fr = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]
    elif n_states == 3:
        fr = [0.0, 0.5, 1.0]
    elif n_states == 2:
        fr = [0.0, 1.0]
    else:
        fr = [0.0]
    out = []
    for f in fr:
        i = int(round(f * (n_turns - 1)))
        if i not in out:
            out.append(i)
    return out


def make_example(task: str, split: str, episode_id: str, turn_index: int, set_index: int, policy: str, task_text: str,
                 history_pairs: Sequence[Sequence[str]], payloads: Sequence[str], action_keys: Sequence, eig: Sequence[float],
                 n_legal: int, seed: int, teacher_action_key=None, extra: Optional[dict] = None) -> dict:
    """One ranking example (candidates already in their frozen shuffled order)."""
    assert len(payloads) == K == len(action_keys) == len(eig)
    g = [float(x) for x in eig]
    z = list((np.asarray(g) - np.mean(g)) / (np.std(g) + 1e-8))
    opt = optimal_ids(g, TIE_TOL[task])
    # hard label: a SEEDED RANDOM optimal candidate (deviation from the plan's "first optimal in frozen order", which would teach a
    # letter-A bias because ties are frequent, e.g. every query of one circuit at turn 0); evaluation stays tie-aware
    hard = opt[int(rng_for(seed, task, split, episode_id, turn_index, set_index, "hard").randint(len(opt)))]
    hist = render_history(history_pairs)
    prompt = render_prompt(task_text, hist, payloads)
    spread = float(max(g) - min(g))
    t_letter = None
    if teacher_action_key is not None:
        for L, k in zip(LETTERS, action_keys):
            if k == teacher_action_key:
                t_letter = L
    ex = {"schema_version": SCHEMA_VERSION, "example_id": f"{task}_{split}_{episode_id}_{policy}_t{turn_index:02d}_s{set_index}",
          "task": task, "split": split, "source_episode_id": episode_id, "turn_index": int(turn_index), "set_index": int(set_index),
          "policy": policy, "n_history": len(history_pairs), "n_legal": int(n_legal),
          "public_state": task_text, "history": hist,
          "candidates": [{"id": L, "payload": p, "legal": True, "action_key": (list(k) if isinstance(k, tuple) else k)} for L, p, k in zip(LETTERS, payloads, action_keys)],
          "eig_raw": g, "eig_z": [float(x) for x in z], "teacher_soft": soft_targets(g), "optimal_ids": opt, "hard_target": hard,
          "eig_spread": spread, "low_contrast": bool(spread < CONTRAST_TOL), "teacher_action_id": t_letter,
          "prompt": prompt, "prompt_template_sha256": prompt_template_sha256(), "rng_seed": int(seed), "reference_method": REFERENCE_METHOD[task],
          "eig_units": EIG_UNITS[task]}
    if extra:
        ex.update(extra)
    return ex


LABEL_KEYS = ("eig_raw", "eig_z", "teacher_soft", "optimal_ids", "hard_target", "teacher_action_id")


def model_input_text(ex: dict) -> str:
    """The ONLY text the model sees: the prompt (built from public state, history and candidate payloads)."""
    return ex["prompt"]


def assert_no_label_in_prompt(ex: dict) -> None:
    p = ex["prompt"]
    for v in ex["eig_raw"] + ex["eig_z"] + ex["teacher_soft"]:
        if abs(v) > 1e-6 and f"{v:.4f}" in p:
            raise AssertionError(f"label-like number {v:.4f} appears in the prompt of {ex['example_id']}")
    if re.search(r"\b(EIG|expected information gain|information gain)\b", p):     # ("optimal" occurs in the frozen word instruction itself)
        raise AssertionError(f"label vocabulary in the prompt of {ex['example_id']}")


def write_jsonl(path: str, rows: Sequence[dict]) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp, path)
    return sha256_file(path)


def read_jsonl(path: str) -> List[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
