"""One canonical Movie Recommendation chat format: prompt loading, the per-episode configuration
message, question / answer / recommendation serialisation and parsing (plan sections 14, D4, D5).
Used by the SFT compiler, the SFT validator, the 70B teacher and the student evaluation harness.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from movie_task import (ANSWERS, ATTRIBUTES, INVALID_FEEDBACK, N_SEEN, N_UNSEEN, QUESTION_BUDGET,  # noqa: E402
                        SEEN_DECIMALS, UNSEEN_DECIMALS, fmt_score, normalize_title)

PROMPT_DIR = os.path.join(HERE, "prompts")
INSTRUCTION_PATH = os.path.join(PROMPT_DIR, "movie_recommendation_instruction.txt")
LAST_TURN_PATH = os.path.join(PROMPT_DIR, "movie_recommendation_last_turn_prompt.txt")

SFT_SCHEMA_VERSION = "movie_sft_v1"
COMPILER_VERSION = "compile_sft_dataset_v1"
CONFIG_FORMAT_VERSION = "movie_config_message_v1"
QUESTION_PREFIX = "Would you prefer watching "
QUESTION_SUFFIX = "?"
QUESTION_RE = re.compile(r"^<question>(.*)</question>$", re.DOTALL)
RECOMMEND_RE = re.compile(r"^<recommend>(.*)</recommend>$", re.DOTALL)
FEEDBACKS = tuple(ANSWERS) + (INVALID_FEEDBACK,)

# model-visible whitelist (D4): everything else is forbidden in any message
VISIBLE_FIELDS = ["instruction", "movie_attributes", "seen_movies_names", "seen_movies_attribute_scores",
                  "unseen_movies_names", "unseen_movies_attribute_scores", "past questions", "past answers",
                  "last_turn_prompt"]


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_prompts(instruction_path: str = INSTRUCTION_PATH, last_turn_path: str = LAST_TURN_PATH) -> Dict[str, str]:
    ins, last = _read(instruction_path), _read(last_turn_path)
    return {"instruction": ins, "last_turn": last,
            "instruction_sha256": sha256_text(ins), "last_turn_sha256": sha256_text(last),
            "template_sha256": sha256_text(ins + "\n<<SEP>>\n" + last + "\n<<SEP>>\n" + CONFIG_FORMAT_VERSION),
            "instruction_path": os.path.abspath(instruction_path), "last_turn_path": os.path.abspath(last_turn_path)}


# ---------------------------------------------------------------------------
# per-episode configuration message (whitelisted public fields only)
# ---------------------------------------------------------------------------
def _movie_line(k: int, title: str, scores: Sequence[float], decimals: int) -> str:
    return f"{k}. {normalize_title(title)}: " + ", ".join(fmt_score(v, decimals) for v in scores)


def config_message(public: dict) -> str:
    assert list(public["movie_attributes"]) == ATTRIBUTES
    assert len(public["seen_movies_names"]) == N_SEEN and len(public["unseen_movies_names"]) == N_UNSEEN
    lines = ["Attributes (in order): " + ", ".join(public["movie_attributes"]), "",
             "Seen movies (you may ask about these):"]
    lines += [_movie_line(k + 1, t, s, SEEN_DECIMALS)
              for k, (t, s) in enumerate(zip(public["seen_movies_names"], public["seen_movies_attribute_scores"]))]
    lines += ["", "Unseen movies (recommend one of these at the end):"]
    lines += [_movie_line(k + 1, t, s, UNSEEN_DECIMALS)
              for k, (t, s) in enumerate(zip(public["unseen_movies_names"], public["unseen_movies_attribute_scores"]))]
    lines += ["", "Ask your first question."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# actions
# ---------------------------------------------------------------------------
def question_text(title_a: str, title_b: str) -> str:
    return f"<question>{QUESTION_PREFIX}{normalize_title(title_a)} over {normalize_title(title_b)}{QUESTION_SUFFIX}</question>"


def parse_question(text: str, seen_titles: Optional[Sequence[str]] = None) -> Tuple[str, str]:
    """'<question>Would you prefer watching A over B?</question>' -> (A, B).  With ``seen_titles`` the split at
    ' over ' is disambiguated against the known titles; without it the first ' over ' is used.  ValueError if
    malformed (the caller treats that as an invalid question)."""
    m = QUESTION_RE.match(text.strip())
    if not m:
        raise ValueError(f"malformed question: {text!r}")
    body = m.group(1).strip()
    if not body.startswith(QUESTION_PREFIX) or not body.endswith(QUESTION_SUFFIX):
        raise ValueError(f"malformed question body: {text!r}")
    core = body[len(QUESTION_PREFIX):-len(QUESTION_SUFFIX)]
    parts = core.split(" over ")
    if len(parts) < 2:
        raise ValueError(f"no ' over ' in question: {text!r}")
    if seen_titles is not None:
        known = {normalize_title(t) for t in seen_titles}
        for k in range(1, len(parts)):
            a, b = normalize_title(" over ".join(parts[:k])), normalize_title(" over ".join(parts[k:]))
            if a in known and b in known:
                return a, b
        raise ValueError(f"titles not in the seen list: {text!r}")
    return normalize_title(parts[0]), normalize_title(" over ".join(parts[1:]))


def answer_text(answer: str) -> str:
    assert answer in FEEDBACKS, answer
    return answer


def parse_answer(text: str) -> str:
    t = text.strip()
    if t not in FEEDBACKS:
        raise ValueError(f"malformed answer: {text!r}")
    return t


def recommend_text(title: str) -> str:
    return f"<recommend>{normalize_title(title)}</recommend>"


def parse_recommendation(text: str) -> str:
    m = RECOMMEND_RE.match(text.strip())
    if not m or not m.group(1).strip():
        raise ValueError(f"malformed recommendation: {text!r}")
    return normalize_title(m.group(1))


# ---------------------------------------------------------------------------
# transcript
# ---------------------------------------------------------------------------
def build_messages(prompts: Dict[str, str], public: dict, interactions: Sequence[Sequence],
                   final_idx: Optional[int], final_title: Optional[str] = None) -> List[dict]:
    """Chat transcript from whitelisted fields only: instruction, configuration, the given
    (i, j, answer) questions in order (titles looked up in the public seen list), last-turn prompt,
    final recommendation (unseen index or title)."""
    seen = [normalize_title(t) for t in public["seen_movies_names"]]
    unseen = [normalize_title(t) for t in public["unseen_movies_names"]]
    msgs = [{"role": "system", "content": prompts["instruction"]},
            {"role": "user", "content": config_message(public)}]
    for i, j, answer in interactions:
        msgs.append({"role": "assistant", "content": question_text(seen[int(i)], seen[int(j)])})
        msgs.append({"role": "user", "content": answer_text(answer)})
    msgs.append({"role": "user", "content": prompts["last_turn"]})
    title = unseen[int(final_idx)] if final_idx is not None else normalize_title(final_title)
    msgs.append({"role": "assistant", "content": recommend_text(title)})
    return msgs


def visible_text(messages: List[dict]) -> str:
    """Everything the student sees as context: all messages except the final assistant recommendation."""
    return "\n".join(m["content"] for m in messages[:-1])


def expected_message_count(budget: int = QUESTION_BUDGET) -> int:
    return 2 + 2 * budget + 2
