"""v2 evaluator environment (v2 plan D5): the frozen v1 environment (rows, user, scorer, transcript rules) generalised to
(a) a per-condition protocol -- "v1" action-only or "v2" belief scratchpad (the tagged action after the scratchpad is parsed
by the v1 parsers; the scratchpad itself is diagnostics only) -- and (b) a row source: the official manifest or a bank split
(synthetic_test, for the gate).  Copied from evaluation/official/interactive_environment.py, which stays frozen.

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
from sft_format_v2 import belief_text, parse_belief, parse_scores, round_belief, scores_from_belief, split_scratchpad  # noqa: E402
from master_trace_schema import load_raw_bank_split  # noqa: E402
from particle_eig_diagnostics import GRID, N_ATTR, ReferencePosterior  # noqa: E402

SCHEMA_VERSION = "movie_llm_eval_v2"
EXPECTED_ROWS = 1000                                   # official rows; synthetic_test rows come from the bank split
EXPECTED_OFFICIAL_ROWS = 1000
PROTOCOLS = ("v1", "v2")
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
    "protocols": {
        "v1": "action-only: the whole stripped output must be the tag (prompts/, budgets 48 / 32)",
        "v2": "belief scratchpad (prompts_v2/, budgets 96 / 640): a leading <belief>8 x %.2f</belief> (question turns) and "
              "<belief> + <scores>40 x 'TITLE: %.2f'</scores> (final) are split off (sft_format_v2.split_scratchpad) and kept "
              "in the transcript; the remaining text is judged by the v1 parsers exactly as in v1 (invalid/repeat/malformed "
              "policy unchanged).  Belief / scores are never scored; they feed the belief-tracking diagnostics only.",
    },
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


def load_bank_split_episodes(bank_dir: str, split: str) -> List[dict]:
    """Episodes of a frozen bank split (e.g. synthetic_test) in the same layout as the official rows; row_sha256 =
    sha256 of the canonical JSON of the bank row (rows never touched by training or model selection)."""
    import hashlib
    raw = load_raw_bank_split(bank_dir, split)
    eps = []
    for k, row in enumerate(raw):
        ep = episode_from_row(row, k)
        best, umax = optimal_unseen(ep["u_unseen"])
        ep["row_sha256"] = hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        ep["best_unseen_idx"] = best
        ep["best_unseen_utility"] = umax
        ep["n_optimal"] = len(best)
        ep["tie_group"] = tie_group_of(len(best))
        ep["row_source"] = f"{os.path.basename(os.path.normpath(bank_dir))}/{split}"
        eps.append(ep)
    return eps


def load_episodes(cfg: dict) -> List[dict]:
    """cfg['rows'] = {source: official | synthetic_test, bank_dir?, limit}; exactly cfg['expected_rows'] episodes."""
    rows = cfg["rows"]
    src = rows["source"]
    if src == "official":
        eps = load_official_episodes(cfg["official_manifest"] if os.path.isabs(cfg["official_manifest"])
                                     else os.path.join(BUNDLE, cfg["official_manifest"]))
        for e in eps:
            e["row_source"] = "official"
    elif src == "synthetic_test":
        bank = rows["bank_dir"] if os.path.isabs(rows["bank_dir"]) else os.path.join(BUNDLE, rows["bank_dir"])
        eps = load_bank_split_episodes(bank, "synthetic_test")
    else:
        raise RuntimeError(f"STOP: unknown rows source {src!r}")
    limit = int(rows.get("limit") or len(eps))
    eps = eps[:limit]
    if len(eps) != int(cfg["expected_rows"]):
        raise RuntimeError(f"STOP: {len(eps)} rows from {src} != expected_rows {cfg['expected_rows']}")
    return eps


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
def _belief_of(scratch_text: Optional[str]) -> Tuple[Optional[List[float]], bool]:
    if scratch_text is None:
        return None, False
    try:
        return parse_belief(scratch_text), True
    except ValueError:
        return None, False


def classify_question(raw_output: str, seen_titles: Sequence[str], protocol: str = "v1") -> dict:
    """Apply the frozen policy to one raw model output.

    Returns {parsed_titles, pair_idx, valid, lenient_question_found, transcript_text, raw_equals_canonical,
    belief, belief_ok, belief_text}.  Under "v1" the whole stripped output is the action (frozen v1 behaviour, the
    belief fields are None/False).  Under "v2" a leading <belief> tag is split off (kept in the transcript; canonical
    re-serialisation when it parses) and the remaining text is judged exactly as in v1.
    ``repeated`` is decided by the environment (single owner of the asked-pair set)."""
    text = raw_output.strip()
    belief, belief_ok, belief_txt = None, False, None
    if protocol == "v2":
        sp = split_scratchpad(text)
        belief_txt = sp["belief"]
        belief, belief_ok = _belief_of(belief_txt)
        if belief_ok:
            belief_txt = belief_text(belief)
        action = sp["action"] if sp["scores"] is None else (sp["scores"] + "\n" + sp["action"])   # scores on a question turn = invalid
    else:
        action = text
    lenient = bool(_LENIENT_QUESTION_RE.search(action))
    seen_norm = [normalize_title(t) for t in seen_titles]
    base = {"belief": belief, "belief_ok": bool(belief_ok), "belief_text": belief_txt, "protocol": protocol}
    try:
        a, b = parse_question(action, seen_norm)
    except ValueError:
        return {"parsed_titles": None, "pair_idx": None, "valid": False, "lenient_question_found": lenient,
                "transcript_text": text, "raw_equals_canonical": False, **base}
    if a == b or a not in seen_norm or b not in seen_norm:
        return {"parsed_titles": [a, b], "pair_idx": None, "valid": False, "lenient_question_found": lenient,
                "transcript_text": text, "raw_equals_canonical": False, **base}
    canon = question_text(a, b)
    transcript = canon if belief_txt is None else belief_txt + "\n" + canon
    return {"parsed_titles": [a, b], "pair_idx": [seen_norm.index(a), seen_norm.index(b)], "valid": True,
            "lenient_question_found": lenient, "transcript_text": transcript,
            "raw_equals_canonical": text == transcript, **base}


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


def score_final(raw_final_output: str, env: MovieEnvironment, protocol: str = "v1") -> dict:
    """Parse the recommendation, let the environment score it (movie_task.score_recommendation, tie-aware).
    Under "v2" the leading <belief> and <scores> are split off first (diagnostics: final_belief, scores, arithmetic
    error = mean |written score - written belief . x|, recommend_is_argmax_of_scores, belief_argmax_is_optimal)."""
    text = raw_final_output.strip()
    extra = {"protocol": protocol, "final_belief": None, "final_belief_ok": False, "scores": None, "scores_ok": False,
             "arithmetic_error": None, "recommend_is_argmax_of_scores": None, "belief_argmax_idx": None,
             "belief_argmax_is_optimal": None}
    if protocol == "v2":
        sp = split_scratchpad(text)
        belief, belief_ok = _belief_of(sp["belief"])
        extra.update(final_belief=belief, final_belief_ok=bool(belief_ok))
        pub = env.ep["public"]
        if sp["scores"] is not None:
            try:
                sc = parse_scores(sp["scores"], pub["unseen_movies_names"])
                extra["scores"] = [v for _, v in sc]
                extra["scores_ok"] = True
            except ValueError:
                pass
        if belief_ok:
            truth = scores_from_belief(belief, pub["unseen_movies_attribute_scores"])
            k = max(range(len(truth)), key=lambda i: truth[i])
            extra["belief_argmax_idx"] = int(k)
            extra["belief_argmax_is_optimal"] = bool(float(env.u_unseen[k]) == float(env.u_unseen.max()))
            if extra["scores_ok"]:
                extra["arithmetic_error"] = float(sum(abs(a - b) for a, b in zip(extra["scores"], truth)) / len(truth))
        action = sp["action"]
    else:
        action = text
    lenient = bool(_LENIENT_RECOMMEND_RE.search(action))
    try:
        title = parse_recommendation(action)
    except ValueError:
        title = None
    res = env.recommend_title(title)
    if protocol == "v2" and extra["scores_ok"] and res["rec_idx"] is not None:
        best = max(extra["scores"])
        extra["recommend_is_argmax_of_scores"] = bool(extra["scores"][res["rec_idx"]] == best)
    elif protocol == "v2":
        extra["recommend_is_argmax_of_scores"] = False
    return {"parsed_recommendation": title, "final_parse_success": bool(res["final_parse_success"]),
            "recommended_idx": res["rec_idx"], "recommended_title": res["rec_title"],
            "success_at_10": bool(res["success"]), "top1_stage1": bool(res["top1_stage1"]),
            "rank": res["rank"], "norm_rank": float(res["norm_rank"]), "norm_regret": float(res["norm_regret"]),
            "u_rec": res["u_rec"], "u_max": float(res["u_max"]), "n_optimal": int(res["n_optimal"]),
            "lenient_recommendation_found": lenient,
            "final_raw_equals_canonical": bool(title is not None and action == recommend_text(title)), **extra}


# ---------------------------------------------------------------------------
# belief tracking (v2 diagnostics): the reference posterior mean after each answer vs the written belief
# ---------------------------------------------------------------------------
def reference_belief_by_turn(public: dict, interactions: Sequence[Sequence], n_particles: int, seed: int, tau: float,
                             ref: Optional[ReferencePosterior] = None) -> List[List[float]]:
    """E_w[theta] under the 200k-particle reference posterior after 0..10 answers (same particles as
    particle_eig_diagnostics.ReferencePosterior: GRID[RandomState(seed).randint(...)] -- reconstructed here)."""
    import numpy as np
    rng = np.random.RandomState(seed)
    theta = np.asarray(GRID, dtype=np.float32)[rng.randint(0, len(GRID), size=(int(n_particles), N_ATTR))]
    if ref is None:
        ref = ReferencePosterior(public["seen_movies_attribute_scores"], public["unseen_movies_attribute_scores"],
                                 int(n_particles), int(seed), float(tau))
    else:
        ref.reset()
    means = [[float(x) for x in (ref.w @ theta)]]
    for it in interactions:
        i, j, a = it[0], it[1], it[2]
        if i is not None and j is not None:
            ref.update(int(i), int(j), a)
        means.append([float(x) for x in (ref.w @ theta)])
    return means


def belief_errors(beliefs: Sequence[Optional[Sequence[float]]], ref_means: Sequence[Sequence[float]],
                  theta_star: Sequence[float]) -> dict:
    """Per turn: L2 / cosine of the written belief to the reference mean and L2 to the true theta (None if unparsed)."""
    import numpy as np
    l2_ref, cos_ref, l2_truth = [], [], []
    ts = np.asarray(theta_star, dtype=float)
    for b, m in zip(beliefs, ref_means):
        if b is None:
            l2_ref.append(None); cos_ref.append(None); l2_truth.append(None)
            continue
        bb, mm = np.asarray(b, dtype=float), np.asarray(m, dtype=float)
        l2_ref.append(float(np.linalg.norm(bb - mm)))
        cos_ref.append(float(bb @ mm / (np.linalg.norm(bb) * np.linalg.norm(mm) + 1e-12)))
        l2_truth.append(float(np.linalg.norm(bb - ts)))
    return {"belief_l2_to_ref_by_turn": l2_ref, "belief_cos_to_ref_by_turn": cos_ref, "belief_l2_to_truth_by_turn": l2_truth,
            "ref_mean_l2_to_truth_by_turn": [float(np.linalg.norm(np.asarray(m, dtype=float) - ts)) for m in ref_means]}


def prompt_info(prompt_dir: str) -> dict:
    ins = os.path.join(prompt_dir, "movie_recommendation_instruction.txt")
    last = os.path.join(prompt_dir, "movie_recommendation_last_turn_prompt.txt")
    p = load_prompts(ins, last)
    return {"prompts": p, "instruction_sha256": p["instruction_sha256"],
            "last_turn_sha256": p["last_turn_sha256"], "template_sha256": p["template_sha256"],
            "instruction_file_sha256": sha256_file(ins), "last_turn_file_sha256": sha256_file(last)}
