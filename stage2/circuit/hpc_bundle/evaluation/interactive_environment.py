"""Official-300 interactive Circuit Decoding environment for LLM agents
(evaluation plan sections 3, 5, 7, 8, 9).

* Rows come ONLY from the frozen manifest ``data/circuit_decoding/official_test_manifest.json``
  (MTP_OFFLINE is forced; nothing is downloaded, nothing is regenerated).
* The model-visible transcript is built from the frozen prompt template and the
  canonical serialisation in ``sft_format.py`` (one parser, no second one).
* The environment owns theta_star; the agent only ever sees 0/1 answers or the
  fixed feedback string for malformed queries.
* Invalid / repeated-query policy is frozen here (PROTOCOL) for BOTH conditions
  and written to ``evaluation_protocol.json`` before any result is looked at.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("MTP_OFFLINE", "1")            # never touch the HF dataset (plan section 3)

from circuit_hypotheses import N_ACTIONS, build_hypothesis_space, load_episodes  # noqa: E402
from sft_format import (action_to_query_text, config_message, load_prompts,  # noqa: E402
                        parse_guess, parse_query)

SCHEMA_VERSION = "circuit_llm_eval_v1"
QUERY_BUDGET = 18
GUESS_BITS = 24
INVALID_FEEDBACK = "Invalid query."
DEFAULT_MANIFEST = os.path.join(BUNDLE, "data", "circuit_decoding", "official_test_manifest.json")
EXPECTED_ROWS = 300
INVENTORIES = ["3/3/0", "3/3/1", "1/5/2"]

# Frozen policy (plan section 8) -- identical for base and student, never changed after results.
PROTOCOL: Dict[str, object] = {
    "schema_version": SCHEMA_VERSION,
    "query_budget": QUERY_BUDGET,
    "final_guess_bits": GUESS_BITS,
    "query_parser": "sft_format.parse_query (strict: the whole stripped output must be exactly one "
                    "<query>C(x0,x1,x2)</query> tag)",
    "final_parser": "sft_format.parse_guess (strict: exactly one <guess>24 bits</guess> tag)",
    "invalid_query": {
        "consume_turn": True,
        "record_flag": "invalid_query = true",
        "hidden_bit_revealed": False,
        "feedback": INVALID_FEEDBACK,
        "repair": False,
        "free_retry": False,
    },
    "repeated_valid_query": {
        "consume_turn": True,
        "record_flag": "repeated_query = true",
        "answer": "the same deterministic bit as before (no substitution of another action)",
        "repair": False,
        "free_retry": False,
    },
    "malformed_final_guess": {
        "final_parse_success": False,
        "success_at_18": 0,
        "bit_accuracy_at_18": 0.0,
        "repair": False,
    },
    "eig_wasted_turns": {
        "invalid": {"selected_eig": 0.0, "regret": "current max exact EIG over unqueried actions",
                    "eig_optimal": False},
        "repeated": {"selected_eig": 0.0, "regret": "current max exact EIG over unqueried actions",
                     "eig_optimal": False},
    },
    "eig_tie_handling": "model query is EIG-optimal iff exact_eig(a) >= max_a exact_eig - 1e-9 "
                        "(complete tied max-EIG set, not one oracle tie-break)",
    "rate_definitions": {
        "valid_query_rate": "turns whose output parsed as a legal, NOT previously asked query / all query turns",
        "invalid_query_rate": "turns whose output failed the strict parser / all query turns",
        "repeated_query_rate": "turns whose output parsed as a legal but already asked query / all query turns",
        "note": "valid + invalid + repeated = 1 per condition",
    },
    "history_shown_to_model": "the model's own stripped raw output as the assistant turn, then the "
                              "environment feedback (bit or 'Invalid query.') as the user turn",
}

_LENIENT_QUERY_RE = re.compile(r"<query>\s*([ABC])\s*\(\s*([01])\s*,\s*([01])\s*,\s*([01])\s*\)\s*</query>")
_LENIENT_GUESS_RE = re.compile(r"<guess>\s*([01]{24})\s*</guess>")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inventory_label(inv) -> str:
    return f"{inv[0]}/{inv[1]}/{inv[2]}"


# ---------------------------------------------------------------------------
# official rows
# ---------------------------------------------------------------------------
def load_official_episodes(manifest_path: str = DEFAULT_MANIFEST) -> List[dict]:
    """The 300 frozen official rows as Stage-1 episode dicts (row_idx, key,
    inventory, theta_star ndarray, theta_star_idx).  STOPs unless exactly 300."""
    os.environ["MTP_OFFLINE"] = "1"
    os.environ["MTP_OFFICIAL_MANIFEST"] = os.path.abspath(manifest_path)
    import circuit_hypotheses as ch
    ch._OFFICIAL_ROWS = None                          # force a reload from THIS manifest
    with open(manifest_path) as f:
        m = json.load(f)
    if m.get("num_rows") != EXPECTED_ROWS or len(m["rows"]) != EXPECTED_ROWS:
        raise RuntimeError(f"STOP: frozen manifest resolves to {len(m.get('rows', []))} rows, "
                           f"expected {EXPECTED_ROWS}")
    eps = load_episodes()
    if len(eps) != EXPECTED_ROWS:
        raise RuntimeError(f"STOP: {len(eps)} episodes loaded, expected {EXPECTED_ROWS}")
    assert [e["row_idx"] for e in eps] == list(range(EXPECTED_ROWS))
    return eps


# ---------------------------------------------------------------------------
# hidden-state owner
# ---------------------------------------------------------------------------
class CircuitEnvironment:
    """Owns theta_star.  The only public method returns a single bit."""

    def __init__(self, theta_star: np.ndarray):
        assert theta_star.shape == (N_ACTIONS,)
        self._theta_star = np.asarray(theta_star, dtype=np.uint8)

    def answer(self, action: int) -> int:
        assert 0 <= action < N_ACTIONS
        return int(self._theta_star[action])


# ---------------------------------------------------------------------------
# model-visible transcript (whitelisted fields only)
# ---------------------------------------------------------------------------
def build_query_messages(prompts: Dict[str, str], components: Dict[str, int],
                         history: List[Tuple[str, str]]) -> List[dict]:
    """system instruction + public config + (assistant output, environment feedback)*."""
    msgs = [{"role": "system", "content": prompts["instruction"]},
            {"role": "user", "content": config_message(3, 3, components)}]
    for model_out, feedback in history:
        msgs.append({"role": "assistant", "content": model_out})
        msgs.append({"role": "user", "content": feedback})
    return msgs


def build_final_messages(prompts: Dict[str, str], components: Dict[str, int],
                         history: List[Tuple[str, str]]) -> List[dict]:
    msgs = build_query_messages(prompts, components, history)
    assert len(history) == QUERY_BUDGET, len(history)
    msgs.append({"role": "user", "content": prompts["last_turn"]})
    return msgs


# ---------------------------------------------------------------------------
# frozen query / guess handling
# ---------------------------------------------------------------------------
def classify_query(raw_output: str, asked: Dict[int, int]) -> dict:
    """Apply the frozen policy to one raw model output.

    Returns {parsed_query, action_id, valid, repeated, lenient_query_found}.
    ``asked`` maps action -> previously returned bit."""
    text = raw_output.strip()
    lenient = bool(_LENIENT_QUERY_RE.search(text))
    try:
        a = parse_query(text)
    except ValueError:
        return {"parsed_query": None, "action_id": None, "valid": False, "repeated": False,
                "lenient_query_found": lenient}
    return {"parsed_query": action_to_query_text(a).replace("<query>", "").replace("</query>", ""),
            "action_id": int(a), "valid": True, "repeated": a in asked, "lenient_query_found": lenient}


def environment_step(env: CircuitEnvironment, cls: dict, asked: Dict[int, int]) -> Tuple[Optional[int], str]:
    """(environment_answer or None, feedback string shown to the model)."""
    if not cls["valid"]:
        return None, INVALID_FEEDBACK
    a = cls["action_id"]
    if cls["repeated"]:
        y = asked[a]                                   # same deterministic bit as before
    else:
        y = env.answer(a)
        asked[a] = y
    return int(y), str(int(y))


def score_final(raw_final_output: str, theta_star: np.ndarray) -> dict:
    text = raw_final_output.strip()
    lenient = bool(_LENIENT_GUESS_RE.search(text))
    truth = "".join(str(int(b)) for b in theta_star)
    try:
        guess = parse_guess(text)
    except ValueError:
        return {"parsed_final_guess": None, "final_parse_success": False, "success_at_18": False,
                "bit_accuracy_at_18": 0.0, "lenient_guess_found": lenient}
    bits = np.array([int(c) for c in guess], dtype=np.uint8)
    return {"parsed_final_guess": guess, "final_parse_success": True,
            "success_at_18": bool(guess == truth),
            "bit_accuracy_at_18": float((bits == theta_star).mean()),
            "lenient_guess_found": lenient}


def prompt_info(prompt_dir: str) -> dict:
    ins = os.path.join(prompt_dir, "circuit_decoding_instruction.txt")
    last = os.path.join(prompt_dir, "circuit_decoding_last_turn_prompt.txt")
    p = load_prompts(ins, last)
    return {"prompts": p, "instruction_sha256": p["instruction_sha256"],
            "last_turn_sha256": p["last_turn_sha256"], "template_sha256": p["template_sha256"],
            "instruction_file_sha256": sha256_file(ins), "last_turn_file_sha256": sha256_file(last)}


def hypothesis_space(inventory) -> Tuple[List[str], np.ndarray]:
    return build_hypothesis_space(tuple(int(x) for x in inventory))
