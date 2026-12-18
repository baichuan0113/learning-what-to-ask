"""One canonical Circuit Decoding chat format: prompt loading + query/guess
serialisation and parsing (plan sections 24, 27, 31).  Used by the SFT
compiler, the SFT validator and (later) the student evaluation harness.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from circuit_hypotheses import N_ACTIONS, N_CIRCUITS, N_INPUTS, N_ROWS  # noqa: E402

PROMPT_DIR = os.path.join(HERE, "prompts")
INSTRUCTION_PATH = os.path.join(PROMPT_DIR, "circuit_decoding_instruction.txt")
LAST_TURN_PATH = os.path.join(PROMPT_DIR, "circuit_decoding_last_turn_prompt.txt")

SFT_SCHEMA_VERSION = "circuit_sft_v1"
COMPILER_VERSION = "compile_sft_dataset_v1"
CIRCUIT_NAMES = "ABC"
QUERY_RE = re.compile(r"^<query>([ABC])\(([01]),([01]),([01])\)</query>$")
GUESS_RE = re.compile(r"^<guess>([01]{24})</guess>$")
ANSWER_RE = re.compile(r"^[01]$")

# model-visible whitelist (section 31): everything else is forbidden
VISIBLE_FIELDS = ["instruction", "num_circuits", "num_inputs", "components",
                  "past queries", "past answers", "last_turn_prompt"]


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_prompts(instruction_path: str = INSTRUCTION_PATH,
                 last_turn_path: str = LAST_TURN_PATH) -> Dict[str, str]:
    ins, last = _read(instruction_path), _read(last_turn_path)
    return {"instruction": ins, "last_turn": last,
            "instruction_sha256": sha256_text(ins), "last_turn_sha256": sha256_text(last),
            "template_sha256": sha256_text(ins + "\n<<SEP>>\n" + last + "\n<<SEP>>\n" + CONFIG_FORMAT_VERSION),
            "instruction_path": os.path.abspath(instruction_path),
            "last_turn_path": os.path.abspath(last_turn_path)}


CONFIG_FORMAT_VERSION = "config_message_v1"


def config_message(num_circuits: int, num_inputs: int, components: Dict[str, int]) -> str:
    """Public task configuration (whitelisted fields only)."""
    assert num_circuits == N_CIRCUITS and num_inputs == N_INPUTS
    comp = ", ".join(f"{k}={int(components.get(k, 0))}" for k in ("AND", "OR", "NOT"))
    return ("Circuit Decoding configuration:\n"
            f"- num_circuits: {num_circuits}\n"
            f"- num_inputs: {num_inputs}\n"
            f"- components (total gate inventory): {comp}\n\n"
            "Ask your first query.")


def action_to_query_text(a: int) -> str:
    assert 0 <= a < N_ACTIONS
    c, i = divmod(a, N_ROWS)
    bits = ",".join(str((i >> (N_INPUTS - 1 - b)) & 1) for b in range(N_INPUTS))
    return f"<query>{CIRCUIT_NAMES[c]}({bits})</query>"


def parse_query(text: str) -> int:
    """'<query>B(0,1,1)</query>' -> action id 8*c + (4*x0 + 2*x1 + x2); ValueError if malformed."""
    m = QUERY_RE.match(text.strip())
    if not m:
        raise ValueError(f"malformed query: {text!r}")
    c = CIRCUIT_NAMES.index(m.group(1))
    i = 4 * int(m.group(2)) + 2 * int(m.group(3)) + int(m.group(4))
    return N_ROWS * c + i


def answer_text(y: int) -> str:
    assert y in (0, 1)
    return str(int(y))


def parse_answer(text: str) -> int:
    if not ANSWER_RE.match(text.strip()):
        raise ValueError(f"malformed answer: {text!r}")
    return int(text.strip())


def guess_text(theta: str) -> str:
    assert len(theta) == 24 and set(theta) <= {"0", "1"}, theta
    return f"<guess>{theta}</guess>"


def parse_guess(text: str) -> str:
    m = GUESS_RE.match(text.strip())
    if not m:
        raise ValueError(f"malformed guess: {text!r}")
    return m.group(1)


def build_messages(prompts: Dict[str, str], components: Dict[str, int],
                   interactions: List[List[int]], final_guess: str,
                   num_circuits: int = N_CIRCUITS, num_inputs: int = N_INPUTS) -> List[dict]:
    """Chat transcript from whitelisted fields only: instruction, config,
    the given (action, answer) pairs in order, last-turn prompt, final guess."""
    msgs = [{"role": "system", "content": prompts["instruction"]},
            {"role": "user", "content": config_message(num_circuits, num_inputs, components)}]
    for a, y in interactions:
        msgs.append({"role": "assistant", "content": action_to_query_text(int(a))})
        msgs.append({"role": "user", "content": answer_text(int(y))})
    msgs.append({"role": "user", "content": prompts["last_turn"]})
    msgs.append({"role": "assistant", "content": guess_text(final_guess)})
    return msgs


def visible_text(messages: List[dict]) -> str:
    """Everything the student sees as context: all messages except the final assistant guess."""
    return "\n".join(m["content"] for m in messages[:-1])
