"""Official-1000 interactive Movie Recommendation environment for LLM agents
(movie plan sections 11, 14, 18; port of circuit evaluation/interactive_environment.py).

* Rows come ONLY from the frozen manifest ``data/movie_recommendation/official_test_manifest.json``
  (MTP_OFFLINE is forced; nothing is downloaded, nothing is regenerated).
* The model-visible transcript is built from the frozen prompt template and the canonical
  serialisation in ``sft_format.py`` (one parser, no second one).  For a well-formed history the
  transcript is byte-identical to ``sft_format.build_messages`` for the same interactions
  (training / evaluation prefix equality; see ``build_question_messages``).
* The hidden preference vector is owned by ``movie_environment.MovieEnvironment`` (D1 deterministic
  user); the agent only ever sees the feedback strings Yes / No / No Preference / 'Invalid question.'.
* Invalid / repeated-question policy is frozen here (PROTOCOL) for EVERY condition and written to
  ``evaluation_protocol.json`` before any result is looked at.
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("MTP_OFFLINE", "1")            # never touch the HF dataset (plan section 0)

from movie_environment import MovieEnvironment  # noqa: E402
from movie_task import (ANSWERS, INVALID_FEEDBACK, N_SEEN, N_UNSEEN, QUESTION_BUDGET, episode_from_row,  # noqa: E402
                        load_official_manifest, normalize_title, optimal_unseen, sha256_file)
from sft_format import (config_message, load_prompts, parse_question, parse_recommendation,  # noqa: E402
                        question_text, recommend_text)

SCHEMA_VERSION = "movie_llm_eval_v1"
EXPECTED_ROWS = 1000
USER_MODEL = "deterministic"                           # D1
NO_PREFERENCE_EPS = 0.0                                # D1: exact ties only
DEFAULT_MANIFEST = os.path.join(BUNDLE, "data", "movie_recommendation", "official_test_manifest.json")
TIE_GROUPS = ["untied_optimum", "tied_optimum"]        # n_optimal == 1 / n_optimal > 1 (3 official rows are tied)
IDENTIFIED_THRESHOLD = 0.9                             # plan 18.3: posterior mass of the true best >= 0.9

# Frozen policy (plan D5 / section 11) -- identical for every condition, never changed after results.
PROTOCOL: Dict[str, object] = {
    "schema_version": SCHEMA_VERSION,
    "question_budget": QUESTION_BUDGET,
    "user_model": USER_MODEL,
    "no_preference_eps": NO_PREFERENCE_EPS,
    "answers": list(ANSWERS),
    "question_parser": "sft_format.parse_question(text, seen_titles) (strict: the whole stripped output must be exactly one "
                       "<question>Would you prefer watching A over B?</question> tag with A, B two DIFFERENT seen titles, "
                       "exact match after whitespace normalisation)",
    "final_parser": "sft_format.parse_recommendation (strict: exactly one <recommend>TITLE</recommend> tag) + exact match "
                    "against the unseen list (a well-formed tag with a title that is not in the unseen list = parse failure)",
    "invalid_question": {
        "consume_turn": True,
        "record_flag": "valid = false",
        "hidden_answer_revealed": False,
        "feedback": INVALID_FEEDBACK,
        "repair": False,
        "free_retry": False,
        "transcript": "the model's own stripped raw output as the assistant turn, 'Invalid question.' as the user turn",
    },
    "repeated_valid_question": {
        "consume_turn": True,
        "record_flag": "repeated = true (same unordered pair asked before)",
        "answer": "answered consistently by the deterministic user (A over B and B over A are consistent)",
        "repair": False,
        "free_retry": False,
    },
    "valid_question_transcript": "the canonical sft_format.question_text(A, B) of the parsed titles as the assistant turn "
                                 "(byte-identical to the SFT transcript for the same interactions; raw_equals_canonical "
                                 "records whether the raw output already was that string), the environment feedback as the user turn",
    "malformed_final_recommendation": {
        "final_parse_success": False,
        "success_at_10": 0,
        "top1_stage1": 0,
        "norm_rank": 1.0,
        "norm_regret": 1.0,
        "repair": False,
    },
    "success_definition": "success_at_10 = utility(recommended) == max_j utility(unseen_j) on the raw scores (tie-aware, D10); "
                          "top1_stage1 = recommended index == first argmax (Stage-1 continuity)",
    "reference_eig_diagnostics": "particle_eig_diagnostics.diagnose on the model's own [i, j, answer] history "
                                 "(invalid turns passed as [None, None, None] -> chosen EIG 0, regret = current max; repeated "
                                 "turns scored as the EIG of that pair under the already-updated reference posterior); "
                                 "identical function and settings for teachers and students",
    "eig_tie_handling": "model question is EIG-optimal iff ref_eig(pair) >= max_pair ref_eig - 1e-6 (complete tied max set)",
    "rate_definitions": {
        "valid_question_rate": "turns whose output parsed as a legal question (two different seen titles) / all question turns "
                               "(movie_environment.MovieEnvironment.rates definition; includes repeated pairs)",
        "valid_new_question_rate": "legal AND not previously asked / all question turns",
        "invalid_question_rate": "turns whose output failed the strict parser or named non-seen / identical titles / all question turns",
        "repeated_question_rate": "legal but already asked unordered pair / all question turns",
        "no_preference_rate": "turns answered 'No Preference' / all question turns",
        "note": "valid_new + invalid + repeated = 1 per condition",
    },
    "history_shown_to_model": "system instruction, the per-episode configuration message (whitelist D4), then for every past "
                              "turn the assistant text (see valid_question_transcript / invalid_question) and the user feedback",
}

_LENIENT_QUESTION_RE = re.compile(r"<question>\s*Would you prefer watching\s+(.+?)\s+over\s+(.+?)\s*\?\s*</question>", re.DOTALL)
_LENIENT_RECOMMEND_RE = re.compile(r"<recommend>\s*(.+?)\s*</recommend>", re.DOTALL)


# ---------------------------------------------------------------------------
# official rows
# ---------------------------------------------------------------------------
def load_official_episodes(manifest_path: str = DEFAULT_MANIFEST) -> List[dict]:
    """The 1000 frozen official rows as Stage-2 episode dicts (movie_task.episode_from_row: row_idx, public,
    theta_star, u_seen, u_unseen, ...) plus row_sha256, best_unseen_idx, n_optimal, tie_group.  STOPs unless
    exactly EXPECTED_ROWS rows."""
    os.environ["MTP_OFFLINE"] = "1"
    with open(manifest_path) as f:
        raw = json.load(f)
    n = len(raw.get("rows", []))
    if raw.get("num_rows") != EXPECTED_ROWS or n != EXPECTED_ROWS:
        raise RuntimeError(f"STOP: frozen manifest resolves to {n} rows (num_rows={raw.get('num_rows')}), "
                           f"expected {EXPECTED_ROWS}")
    m = load_official_manifest(manifest_path, verify=True)
    eps = []
    for k, row in enumerate(m["rows"]):
        if int(row.get("row_idx", k)) != k:
            raise RuntimeError(f"STOP: manifest row {k} carries row_idx {row.get('row_idx')}")
        ep = episode_from_row(row, k)
        best, umax = optimal_unseen(ep["u_unseen"])
        ep["row_sha256"] = m["row_sha256"][k]
        ep["best_unseen_idx"] = best
        ep["best_unseen_utility"] = umax
        ep["n_optimal"] = len(best)
        ep["tie_group"] = tie_group_of(len(best))
        eps.append(ep)
    assert [e["row_idx"] for e in eps] == list(range(EXPECTED_ROWS))
    return eps


def tie_group_of(n_optimal: int) -> str:
    return "tied_optimum" if int(n_optimal) > 1 else "untied_optimum"


def make_environment(ep: dict, cfg: Optional[dict] = None) -> MovieEnvironment:
    """The D1 environment of plan section 11 for one official episode (config keys user_model / no_preference_eps)."""
    cfg = cfg or {}
    user_model = cfg.get("user_model", USER_MODEL)
    eps = float(cfg.get("no_preference_eps", NO_PREFERENCE_EPS))
    if user_model != USER_MODEL:
        raise RuntimeError(f"STOP: user_model {user_model!r} is not the frozen D1 protocol ({USER_MODEL})")
    return MovieEnvironment(ep, user_model=user_model, no_preference_eps=eps, budget=QUESTION_BUDGET)


# ---------------------------------------------------------------------------
# model-visible transcript (whitelisted fields only)
# ---------------------------------------------------------------------------
def build_question_messages(prompts: Dict[str, str], public: dict, history: List[Tuple[str, str]]) -> List[dict]:
    """system instruction + public configuration message + (assistant text, environment feedback)*.

    Equality with the SFT transcript: ``sft_format.build_messages(prompts, public, interactions, final)`` produces
    exactly [system, config_message(public)] + [question_text(seen[i], seen[j]), answer_text(answer)]* + ...; the
    evaluator feeds ``history`` = [(question_text(A, B) for valid turns, feedback)], so the prefix is identical."""
    msgs = [{"role": "system", "content": prompts["instruction"]},
            {"role": "user", "content": config_message(public)}]
    for assistant_text, feedback in history:
        msgs.append({"role": "assistant", "content": assistant_text})
        msgs.append({"role": "user", "content": feedback})
    return msgs


def build_final_messages(prompts: Dict[str, str], public: dict, history: List[Tuple[str, str]]) -> List[dict]:
    msgs = build_question_messages(prompts, public, history)
    assert len(history) == QUESTION_BUDGET, len(history)
    msgs.append({"role": "user", "content": prompts["last_turn"]})
    return msgs


# ---------------------------------------------------------------------------
# frozen question / recommendation handling
# ---------------------------------------------------------------------------
def classify_question(raw_output: str, seen_titles: Sequence[str]) -> dict:
    """Apply the frozen policy to one raw model output.

    Returns {parsed_titles, pair_idx, valid, lenient_question_found, transcript_text, raw_equals_canonical}.
    ``repeated`` is decided by the environment (single owner of the asked-pair set)."""
    text = raw_output.strip()
    lenient = bool(_LENIENT_QUESTION_RE.search(text))
    seen_norm = [normalize_title(t) for t in seen_titles]
    try:
        a, b = parse_question(text, seen_norm)
    except ValueError:
        return {"parsed_titles": None, "pair_idx": None, "valid": False, "lenient_question_found": lenient,
                "transcript_text": text, "raw_equals_canonical": False}
    if a == b or a not in seen_norm or b not in seen_norm:
        return {"parsed_titles": [a, b], "pair_idx": None, "valid": False, "lenient_question_found": lenient,
                "transcript_text": text, "raw_equals_canonical": False}
    canon = question_text(a, b)
    return {"parsed_titles": [a, b], "pair_idx": [seen_norm.index(a), seen_norm.index(b)], "valid": True,
            "lenient_question_found": lenient, "transcript_text": canon, "raw_equals_canonical": text == canon}


def environment_step(env: MovieEnvironment, cls: dict) -> dict:
    """One environment turn for a classified output: the MovieEnvironment record
    (turn, i, j, valid, repeated, answer, feedback, u_i, u_j, title_a, title_b)."""
    if cls["valid"]:
        rec = env.ask_titles(cls["parsed_titles"][0], cls["parsed_titles"][1])
    else:
        rec = env.ask_titles(None, None)
    if bool(rec["valid"]) != bool(cls["valid"]):
        raise RuntimeError(f"STOP: parser/environment validity disagreement: {cls} vs {rec}")
    if rec["valid"]:
        assert rec["feedback"] == rec["answer"] in ANSWERS, rec
    else:
        assert rec["answer"] is None and rec["feedback"] == INVALID_FEEDBACK, rec
    return rec


def score_final(raw_final_output: str, env: MovieEnvironment) -> dict:
    """Parse the recommendation, let the environment score it (movie_task.score_recommendation, tie-aware)."""
    text = raw_final_output.strip()
    lenient = bool(_LENIENT_RECOMMEND_RE.search(text))
    try:
        title = parse_recommendation(text)
    except ValueError:
        title = None
    res = env.recommend_title(title)
    return {"parsed_recommendation": title, "final_parse_success": bool(res["final_parse_success"]),
            "recommended_idx": res["rec_idx"], "recommended_title": res["rec_title"],
            "success_at_10": bool(res["success"]), "top1_stage1": bool(res["top1_stage1"]),
            "rank": res["rank"], "norm_rank": float(res["norm_rank"]), "norm_regret": float(res["norm_regret"]),
            "u_rec": res["u_rec"], "u_max": float(res["u_max"]), "n_optimal": int(res["n_optimal"]),
            "lenient_recommendation_found": lenient,
            "final_raw_equals_canonical": bool(title is not None and text == recommend_text(title))}


def prompt_info(prompt_dir: str) -> dict:
    ins = os.path.join(prompt_dir, "movie_recommendation_instruction.txt")
    last = os.path.join(prompt_dir, "movie_recommendation_last_turn_prompt.txt")
    p = load_prompts(ins, last)
    return {"prompts": p, "instruction_sha256": p["instruction_sha256"],
            "last_turn_sha256": p["last_turn_sha256"], "template_sha256": p["template_sha256"],
            "instruction_file_sha256": sha256_file(ins), "last_turn_file_sha256": sha256_file(last)}
