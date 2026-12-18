"""Frozen evaluator environment (word plan D8): rows (official manifest or a bank split), the LLM-facing environment that
owns the secret, the frozen invalid/repeat policy, the transcript builder (shared renderer sft_format) and the shadow
exact-posterior diagnostics.  Port of the movie evaluation/official_v2/interactive_environment.py to Word Guess.

* Rows come ONLY from the frozen manifest data/word_guess/official_test_manifest.json (or the frozen bank split
  synthetic_test); nothing is downloaded or regenerated.
* Every condition (base and students) sees byte-identical prompts: the official instruction with the vocabulary, then
  the assistant turns and the environment feedback.  No system prompt.
* Policy (PROTOCOL, written to evaluation_protocol.json before any result): the LAST <attempt> tag is the guess; a
  missing tag or a word outside the vocabulary = invalid attempt (turn consumed, feedback INVALID_FEEDBACK); a repeated
  legal guess = legal, feedback repeated, counted, flagged; a leading <candidates> tag is diagnostics only.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

from stage2_word_guess.common import MAX_TURNS, OFFICIAL_MANIFEST, VOCAB_SIZE, sha256_file, sha256_obj  # noqa: E402
from stage2_word_guess.episode_bank import load_bank_split  # noqa: E402
from stage2_word_guess.sft_format import (INVALID_FEEDBACK, attempt_text, candidates_text, feedback_text, instruction_message,  # noqa: E402
                                          messages_from_history, parse_attempt, parse_candidates, split_scratchpad, template_info)
from stage1_word_guess.eig import eig_exact  # noqa: E402
from stage1_word_guess.feedback import ALL_GREEN_CODE, COLOR_NAMES, encode, feedback_matrix, wordle_feedback  # noqa: E402
from stage2_word_guess.sft_format_v2 import (canonical_turn_v2, check_reason, parse_candidates_v2, parse_check_line,  # noqa: E402
                                             parse_feedback_line, split_scratchpad_v2)

PROTOCOLS = ("v1", "v2")

SCHEMA_VERSION = "word_llm_eval_v1"
EXPECTED_OFFICIAL_ROWS = 400
SUCCESS_KS = (1, 2, 3, 4, 5, 6, 8, 10, 20, 40)
EXACT_EIG_TOL = 1e-9

PROTOCOL: Dict[str, object] = {
    "schema_version": SCHEMA_VERSION,
    "max_turns": MAX_TURNS,
    "prompt": "the official MTP instruction verbatim (prompts/word_guess_instruction.txt, sha256-pinned) with [VOCAB] rendered as "
              "'[W1, W2, ..., W40]' in vocabulary order; no system prompt; identical for every condition",
    "feedback": "five colour names ', '-separated (e.g. 'green, grey, grey, grey, yellow'; standard two-pass Wordle rule, "
                "stage1_word_guess.feedback.wordle_feedback); the episode ends after the correct guess",
    "attempt_parser": "the LAST <attempt>...</attempt> tag of the raw output, content stripped and upper-cased, exact match against the vocabulary",
    "invalid_attempt": {"definition": "no <attempt> tag, or a word that is not in the vocabulary", "consume_turn": True,
                        "feedback": INVALID_FEEDBACK, "repair": False, "free_retry": False,
                        "transcript": "the model's own stripped raw output as the assistant turn"},
    "repeated_legal_guess": {"consume_turn": True, "record_flag": "repeated = true", "feedback": "the same feedback again", "repair": False},
    "valid_attempt_transcript": "canonical: the parsed <candidates> tag re-serialised (when it parsed) + '\\n' + <attempt>WORD</attempt>; "
                                "raw_equals_canonical records whether the raw output already was that string",
    "scratchpad": "a leading <candidates>...</candidates> tag is split off and never scored; diagnostics: parsed, equals the exact consistent "
                  "set, Jaccard, secret retained, attempt in the written set",
    "scoring": "attempts = number of turns used until the correct guess (invalid and repeated turns count); unsolved episodes = 40; "
               "Success@k = solved within k attempts",
    "diagnostics": "shadow exact posterior over the vocabulary from the valid guesses' feedback (never shown to the model): exact "
                   "consistent set before each turn, exact-EIG optimality/regret of valid guesses among unguessed words, commit behaviour "
                   "(one candidate left -> guessed it)",
    "success_ks": list(SUCCESS_KS),
}


def tie_hash(row: dict) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_official_episodes(manifest_path: str = OFFICIAL_MANIFEST) -> List[dict]:
    with open(manifest_path) as f:
        m = json.load(f)
    if m.get("num_rows") != EXPECTED_OFFICIAL_ROWS or len(m["rows"]) != EXPECTED_OFFICIAL_ROWS:
        raise RuntimeError(f"STOP: frozen manifest has {len(m.get('rows', []))} rows, expected {EXPECTED_OFFICIAL_ROWS}")
    if sha256_obj(m["rows"]) != m["manifest_sha256"]:
        raise RuntimeError("STOP: official manifest rows were modified")
    eps = []
    for k, r in enumerate(m["rows"]):
        assert int(r["episode_id"]) == k
        vocab = [w.upper() for w in r["wordle_vocab"]]
        assert len(vocab) == VOCAB_SIZE and r["secret_word"] in vocab
        eps.append({"row_idx": k, "row_sha256": r["row_sha256"], "episode_id": f"official_{k:04d}", "vocab_group_id": r["vocab_group_id"],
                    "vocab": vocab, "secret_word": r["secret_word"], "row_source": "official"})
    return eps


def load_bank_split_episodes(bank_dir: str, split: str) -> List[dict]:
    rows = load_bank_split(split, bank_dir)
    eps = []
    for k, r in enumerate(rows):
        eps.append({"row_idx": k, "row_sha256": tie_hash(r), "episode_id": r["episode_id"], "vocab_group_id": r["vocab_group_id"],
                    "vocab": list(r["wordle_vocab"]), "secret_word": r["secret_word"],
                    "row_source": f"{os.path.basename(os.path.normpath(bank_dir))}/{split}"})
    return eps


def resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(BUNDLE, path)


def load_episodes(cfg: dict) -> List[dict]:
    rows = cfg["rows"]
    src = rows["source"]
    if src == "official":
        eps = load_official_episodes(resolve(cfg["official_manifest"]))
    elif src == "synthetic_test":
        eps = load_bank_split_episodes(resolve(rows["bank_dir"]), "synthetic_test")
    else:
        raise RuntimeError(f"STOP: unknown rows source {src!r}")
    limit = int(rows.get("limit") or len(eps))
    eps = eps[:limit]
    if len(eps) != int(cfg["expected_rows"]):
        raise RuntimeError(f"STOP: {len(eps)} rows from {src} != expected_rows {cfg['expected_rows']}")
    return eps


def consistent_indices(vocab: Sequence[str], history: Sequence[Tuple[str, int]]) -> List[int]:
    return [k for k, w in enumerate(vocab) if all(encode(wordle_feedback(w, g)) == code for g, code in history)]


class LLMWordEnv:
    """Owns the secret.  ``step(raw_output)`` applies the frozen policy and returns the turn record."""

    def __init__(self, ep: dict, max_turns: int = MAX_TURNS, protocol: str = "v1"):
        assert protocol in PROTOCOLS, protocol
        self.protocol = protocol            # "v1": leading <candidates> only; "v2": <feedback> <check> <candidates> (spelled) before <attempt>
        self.ep = ep
        self.vocab: List[str] = list(ep["vocab"])
        self._secret = ep["secret_word"]
        self.secret_idx = self.vocab.index(self._secret)
        self.max_turns = int(max_turns)
        self.turns: List[dict] = []
        self.solved = False
        self.history: List[Tuple[str, int]] = []                 # valid (guess, code) pairs -> shadow exact posterior
        self.guessed: List[str] = []
        self.fb = feedback_matrix(tuple(self.vocab))

    @property
    def turns_used(self) -> int:
        return len(self.turns)

    @property
    def attempts(self) -> int:
        return len(self.turns) if self.solved else self.max_turns

    def exact_set(self) -> List[int]:
        return consistent_indices(self.vocab, self.history)

    def _classify_v2(self, raw_output: str) -> dict:
        """Protocol v2: leading <feedback>? <check>? <candidates>? tags (spelled words) are diagnostics; the LAST <attempt> is the guess."""
        text = raw_output.strip()
        sp = split_scratchpad_v2(text)
        cands, cands_ok, cand_words = None, False, None
        if sp["candidates"] is not None:
            try:
                words = parse_candidates_v2(sp["candidates"])
                idx = [self.vocab.index(w) if w in self.vocab else None for w in words]
                cands_ok = all(c is not None for c in idx) and len(set(idx)) == len(idx)
                cands = [c for c in idx if c is not None] if cands_ok else None
                cand_words = words if cands_ok else None
            except ValueError:
                cands, cands_ok = None, False
        pairs = entries = None
        fb_ok = ck_ok = None
        if sp["feedback"] is not None:
            try:
                pairs, fb_ok = parse_feedback_line(sp["feedback"]), True
            except ValueError:
                fb_ok = False
        if sp["check"] is not None:
            try:
                entries, ck_ok = parse_check_line(sp["check"]), True
            except ValueError:
                ck_ok = False
        try:
            guess = parse_attempt(sp["action"])
        except ValueError:
            guess = None
        valid = guess is not None and guess in self.vocab
        if valid and cands_ok and fb_ok is not False and ck_ok is not False:
            transcript = canonical_turn_v2(pairs, entries, cand_words, guess)       # whitespace/case normalised, content as written
        else:
            transcript = text
        return {"parsed_attempt": guess, "valid": bool(valid), "candidates": cands, "candidates_ok": bool(cands_ok),
                "candidates_tag_present": sp["candidates"] is not None, "transcript_text": transcript,
                "raw_equals_canonical": bool(valid and text == transcript), "lenient_attempt_found": "<attempt>" in text,
                "feedback_tag_present": sp["feedback"] is not None, "feedback_ok": fb_ok, "feedback_pairs": pairs,
                "check_tag_present": sp["check"] is not None, "check_ok": ck_ok,
                "check_entries": ([[w, r, v] for w, r, v in entries] if entries is not None else None)}

    def _v2_diagnostics(self, cls: dict) -> dict:
        """Turn >= 2: is the feedback line the previous guess x feedback, does the check line visit the previous written
        candidates with verdicts equal to the exact rule (and reasons equal to the compiler's), do the ok-words equal the
        new candidates line.  Turn 1: only the format (no feedback/check expected)."""
        d = {"feedback_line_correct": None, "check_covers_previous": None, "check_verdict_accuracy": None, "check_reason_exact": None,
             "check_ok_equals_candidates": None, "v2_turn_kind": "first" if not self.turns else "later"}
        if not self.turns:
            d["v2_format_ok"] = bool(cls["valid"] and cls["candidates_ok"] and not cls["feedback_tag_present"] and not cls["check_tag_present"])
            return d
        prev = self.turns[-1]
        d["v2_format_ok"] = bool(cls["valid"] and cls["candidates_ok"] and cls["feedback_ok"] and cls["check_ok"])
        if not prev["valid"]:                                   # previous attempt invalid -> nothing to restate
            return d
        pg, pfb = prev["parsed_attempt"], [int(y) for y in prev["feedback"]]
        if cls["feedback_ok"]:
            d["feedback_line_correct"] = list(map(tuple, cls["feedback_pairs"])) == [(pg[i], COLOR_NAMES[pfb[i]]) for i in range(len(pg))]
        if cls["check_ok"] and cls["check_entries"] is not None:
            entries = cls["check_entries"]
            code = encode(pfb)
            if entries:
                d["check_verdict_accuracy"] = sum((v == "ok") == (w in self.vocab and encode(wordle_feedback(w, pg)) == code) for w, _, v in entries) / len(entries)
                d["check_reason_exact"] = sum((w in self.vocab) and r == check_reason(w, pg, pfb) for w, r, _ in entries) / len(entries)
            prev_words = [self.vocab[i] for i in prev["candidates"]] if prev.get("candidates_ok") else None
            d["check_covers_previous"] = bool(prev_words is not None and [w for w, _, _ in entries] == prev_words)
            if cls["candidates_ok"]:
                d["check_ok_equals_candidates"] = [w for w, _, v in entries if v == "ok"] == [self.vocab[i] for i in cls["candidates"]]
        return d

    def classify(self, raw_output: str) -> dict:
        if self.protocol == "v2":
            return self._classify_v2(raw_output)
        text = raw_output.strip()
        sp = split_scratchpad(text)
        cands, cands_ok = None, False
        if sp["candidates"] is not None:
            try:
                words = parse_candidates(sp["candidates"])
                cands = [self.vocab.index(w) if w in self.vocab else None for w in words]
                cands_ok = all(c is not None for c in cands) and len(set(cands)) == len(cands)
                cands = [c for c in cands if c is not None] if cands_ok else None
            except ValueError:
                cands, cands_ok = None, False
        try:
            guess = parse_attempt(sp["action"])
        except ValueError:
            guess = None
        valid = guess is not None and guess in self.vocab
        if valid:
            canon = attempt_text(guess)
            if cands_ok:
                canon = candidates_text([self.vocab[i] for i in cands]) + "\n" + canon
            transcript = canon
        else:
            transcript = text
        return {"parsed_attempt": guess, "valid": bool(valid), "candidates": cands, "candidates_ok": bool(cands_ok),
                "candidates_tag_present": sp["candidates"] is not None, "transcript_text": transcript,
                "raw_equals_canonical": bool(valid and text == transcript), "lenient_attempt_found": "<attempt>" in text}

    def step(self, raw_output: str) -> dict:
        if self.solved or self.turns_used >= self.max_turns:
            raise RuntimeError("episode finished")
        cls = self.classify(raw_output)
        exact_before = self.exact_set()
        legal = [k for k in range(len(self.vocab)) if self.vocab[k] not in self.guessed]
        rec = {"turn": self.turns_used + 1, **cls, "n_exact_before": len(exact_before), "exact_set_before": exact_before,
               "repeated": False, "feedback_text": INVALID_FEEDBACK, "feedback_code": None, "solved": False,
               "attempt_in_exact_set": None, "exact_eig_optimal": None, "exact_eig_regret": None, "exact_eig_chosen": None,
               "exact_eig_max": None, "commit_opportunity": len(exact_before) == 1, "commit_taken": None,
               "candidates_equal_exact": None, "candidates_jaccard": None, "secret_in_candidates": None, "attempt_in_candidates": None}
        if cls["candidates_ok"]:
            c, e = set(cls["candidates"]), set(exact_before)
            rec["candidates_equal_exact"] = c == e
            rec["candidates_jaccard"] = (len(c & e) / len(c | e)) if (c | e) else 1.0
            rec["secret_in_candidates"] = self.secret_idx in c
        if self.protocol == "v2":
            rec.update(self._v2_diagnostics(cls))
        if cls["valid"]:
            g = cls["parsed_attempt"]
            a = self.vocab.index(g)
            fb = wordle_feedback(self._secret, g)
            code = encode(fb)
            rec.update(feedback_text=feedback_text(fb), feedback_code=int(code), feedback=[int(y) for y in fb],
                       repeated=g in self.guessed, attempt_in_exact_set=a in exact_before)
            if cls["candidates_ok"]:
                rec["attempt_in_candidates"] = a in set(cls["candidates"])
            if legal:
                probs = np.zeros(len(self.vocab))
                probs[exact_before] = 1.0 / len(exact_before)
                if a in legal:
                    ex = eig_exact(probs, self.fb, legal)
                    mx = float(ex.max())
                    ch = float(ex[legal.index(a)])
                    rec.update(exact_eig_max=mx, exact_eig_chosen=ch, exact_eig_optimal=bool(ch >= mx - EXACT_EIG_TOL),
                               exact_eig_regret=float(max(0.0, mx - ch)))
            if rec["commit_opportunity"]:
                rec["commit_taken"] = a == exact_before[0]
            if g not in self.guessed:
                self.guessed.append(g)
                self.history.append((g, code))
            if code == ALL_GREEN_CODE:
                self.solved = True
                rec["solved"] = True
        else:
            if rec["commit_opportunity"]:
                rec["commit_taken"] = False
        self.turns.append(rec)
        return rec

    def messages(self, prompts: dict) -> List[dict]:
        hist = [(t["transcript_text"], t["feedback_text"]) for t in self.turns]
        return messages_from_history(self.vocab, hist, prompts["text"])

    def result(self) -> dict:
        att = self.attempts
        return {"solved": bool(self.solved), "attempts": int(att), "n_turns": self.turns_used,
                "success_at": {str(k): bool(self.solved and att <= k) for k in SUCCESS_KS},
                "first_guess": next((t["parsed_attempt"] for t in self.turns if t["valid"]), None),
                "final_guess": (self.turns[-1]["parsed_attempt"] if self.turns else None),
                "n_valid": sum(t["valid"] for t in self.turns), "n_invalid": sum(not t["valid"] for t in self.turns),
                "n_repeated": sum(t["repeated"] for t in self.turns)}


def prompt_info_frozen() -> dict:
    p = template_info()
    return {"prompts": {"text": p["text"]}, "instruction_file_sha256": p["instruction_file_sha256"], "template_sha256": p["template_sha256"],
            "instruction_path": p["instruction_path"]}
