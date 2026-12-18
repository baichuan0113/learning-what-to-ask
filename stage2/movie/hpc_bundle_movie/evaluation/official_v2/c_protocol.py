"""Stage-3 Track C: the canonical outer interface (stage3 plan revision 2, Appendix A; revision 1, sections 5-7).

Every assistant turn of every task is serialised as

    <state>                      (optional; task-specific lines 'key: value')
    key: value
    </state>
    <action>PAYLOAD</action>     (exactly one; the only thing the environment executes)

The state semantics stay task-specific and the payloads are the frozen Stage-2 payloads verbatim:

* circuit  query  <query>C(0,0,1)</query>                       -> <action>C(0,0,1)</action>            (no state)
           final  <guess>24 bits</guess>                        -> <action>24 bits</action>
* movie    query  <belief>B</belief>\\n<question>Q</question>     -> <state>\\nbelief: B\\n</state>\\n<action>Q</action>
           final  <belief>B</belief>\\n<scores>S</scores>\\n<recommend>T</recommend>
                                                                -> <state>\\nbelief: B\\nscores: S\\n</state>\\n<action>T</action>
* word     turn   [<feedback>F</feedback>\\n][<check>K</check>\\n]<candidates>C</candidates>\\n<attempt>W</attempt>
                                                                -> <state>\\n[feedback: F\\n][check: K\\n]candidates: C\\n</state>\\n<action>W</action>

This module is the single source of truth for (1) the SFT-level mapping used to recompile the frozen Stage-2 dialogues
(``canonicalize_assistant`` / ``decanonicalize_assistant``, 100 % round-trip asserted by stage3/canonical/canonicalize.py),
(2) the evaluation protocol ``c`` of the three Stage-2 evaluators: the raw output is split into the optional state and
the action (strict for circuit and movie -- the whole stripped output must be the envelope, as the frozen parsers demand
of the native tags; the word task keeps its frozen "LAST action tag" rule), the state lines that belong to the task are
turned into its native scratchpad tags and the action into its native action tag (the action / state adapters), and the
task's FROZEN parser judges the result (circuit v1 strict; movie v2 path; word v2 path).  Nothing else changes: a
missing action = invalid = turn consumed, repeats as frozen, budgets as under s3.  The transcript kept for later turns
is the canonical envelope of the parsed turn (movie, word) or the model's own stripped output (circuit, as frozen).
(3) the task-agnostic prompt wrapper (revision 1, section 6) that precedes every task prompt under Track C.

Reference copy: stage3/evaluation/c_protocol/c_protocol.py; the copies in the evaluator directories must be byte-identical
(stage3/evaluation/preflight_c.py checks).  The task-specific wrappers import the evaluator's frozen modules lazily."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

C_VERSION = "c_protocol_v1"
TASKS = ("circuit", "movie", "word")
STATE_TAG, ACTION_TAG = "state", "action"
WRAPPER = ("You are solving a sequential information-seeking task.\n"
           "At each assistant turn, you may write one optional <state>...</state> block\n"
           "containing task-specific intermediate state, followed by exactly one\n"
           "<action>...</action> block. Only the action is executed by the environment.")
# the task's own state keys, in the frozen order of its native scratchpad tags
STATE_KEYS = {"circuit": (), "movie": ("belief", "scores"), "word": ("feedback", "check", "candidates")}
# the native action tag of a query turn / the final turn
ACTION_TAGS = {"circuit": {"query": "query", "final": "guess"}, "movie": {"query": "question", "final": "recommend"},
               "word": {"query": "attempt", "final": "attempt"}}
NATIVE_TAGS = ("query", "guess", "question", "recommend", "attempt", "belief", "scores", "feedback", "check", "candidates")
STRICT = {"circuit": True, "movie": True, "word": False}      # word: the LAST <action> anywhere (frozen 'last <attempt>' rule)
# decoding budgets (new tokens): as under s3 (a state block precedes the action; movie final = belief + 40 scores + title)
BUDGETS = {"circuit": {"query_max_new_tokens": 256, "final_max_new_tokens": 128},
           "movie": {"question_max_new_tokens": 256, "final_max_new_tokens": 640},
           "word": {"max_new_tokens": 1024}}

_STATE_RE = re.compile(r"^<state>(?P<body>.*?)</state>\s*", re.DOTALL)
_ACTION_STRICT_RE = re.compile(r"^<action>(?P<p>[^<>]*)</action>$")      # strict: one tag, no nested tag inside
_ACTION_ANY_RE = re.compile(r"<action>(.*?)</action>", re.DOTALL)
_LINE_RE = re.compile(r"^(?P<k>[a-z_]+): (?P<v>.*)$")
_NATIVE_RE = re.compile(r"<(" + "|".join(NATIVE_TAGS) + r")>")


# ---------------------------------------------------------------------------
# serialisation
# ---------------------------------------------------------------------------
def canonical_turn(state_lines: Optional[Sequence[Tuple[str, str]]], action_payload: str) -> str:
    """The canonical envelope of one assistant turn."""
    for k, v in (state_lines or ()):
        if "\n" in v or not _LINE_RE.match(f"{k}: {v}"):
            raise ValueError(f"state line not serialisable: {k!r}: {v[:60]!r}")
    if "\n" in action_payload:
        raise ValueError("action payload must be a single line")
    act = f"<{ACTION_TAG}>{action_payload}</{ACTION_TAG}>"
    if not state_lines:
        return act
    return f"<{STATE_TAG}>\n" + "".join(f"{k}: {v}\n" for k, v in state_lines) + f"</{STATE_TAG}>\n" + act


def split_canonical(raw: str, strict: bool = True) -> Dict[str, object]:
    """Parse one raw model output written in the canonical envelope.

    Returns {text, state (block text or None), state_lines [(key, value)], state_ok, action_payload (None when no
    action was found), action_anywhere, native_tags_found}.  strict: after the optional leading state block the
    remainder must be exactly one <action>...</action>; otherwise the LAST <action> tag of the remainder counts."""
    text = raw.strip()
    state = None
    lines: List[Tuple[str, str]] = []
    state_ok = True
    rest = text
    m = _STATE_RE.match(text)
    if m:
        state = m.group(0).rstrip()
        rest = text[m.end():].strip()
        for ln in m.group("body").strip("\n").split("\n") if m.group("body").strip() else []:
            lm = _LINE_RE.match(ln)
            if lm:
                lines.append((lm.group("k"), lm.group("v")))
            else:
                state_ok = False
    payload = None
    if strict:
        am = _ACTION_STRICT_RE.match(rest)
        if am:
            payload = am.group("p")
    else:
        hits = _ACTION_ANY_RE.findall(rest)
        if hits:
            payload = hits[-1]
    return {"text": text, "state": state, "state_lines": lines, "state_ok": bool(state_ok), "action_payload": payload,
            "action_anywhere": bool(_ACTION_ANY_RE.search(text)), "native_tags_found": sorted(set(_NATIVE_RE.findall(text)))}


# ---------------------------------------------------------------------------
# the adapters: canonical <-> native
# ---------------------------------------------------------------------------
def state_to_native(task: str, state_lines: Sequence[Tuple[str, str]]) -> Tuple[List[str], List[str]]:
    """The task's own state lines -> its native scratchpad tags in the frozen order; the other keys are reported."""
    own = STATE_KEYS[task]
    got = {k: v for k, v in state_lines if k in own}
    tags = [f"<{k}>{got[k]}</{k}>" for k in own if k in got]
    unknown = [k for k, _ in state_lines if k not in own]
    return tags, unknown


def to_native(task: str, raw: str, kind: str) -> Dict[str, object]:
    """Canonical raw output -> the text the task's frozen parser judges (+ the c_* diagnostics)."""
    if task not in TASKS or kind not in ("query", "final"):
        raise ValueError((task, kind))
    s = split_canonical(raw, STRICT[task])
    tags, unknown = state_to_native(task, s["state_lines"])
    if s["action_payload"] is None:
        native = ""                                          # no <action>: the frozen parser sees nothing (-> invalid; native tags are NOT accepted under c)
    else:
        t = ACTION_TAGS[task][kind]
        native = "\n".join(tags + [f"<{t}>{s['action_payload']}</{t}>"])
    fields = {"c_state_present": s["state"] is not None, "c_state_ok": bool(s["state_ok"]) if s["state"] is not None else None,
              "c_state_keys": [k for k, _ in s["state_lines"]], "c_state_chars": (len(s["state"]) if s["state"] is not None else 0),
              "c_unknown_state_keys": unknown, "c_action_found": s["action_payload"] is not None,
              "c_action_anywhere": bool(s["action_anywhere"]), "c_native_tags_found": list(s["native_tags_found"])}
    return {"native_text": native, "split": s, "fields": fields}


_NATIVE_FORMS = {
    "circuit": re.compile(r"^<(?P<t>query|guess)>(?P<p>[^<\n]*)</(?P=t)>$"),
    "movie": re.compile(r"^(?:<belief>(?P<belief>[^<\n]*)</belief>\n)?(?:<scores>(?P<scores>[^<\n]*)</scores>\n)?"
                        r"<(?P<t>question|recommend)>(?P<p>[^<\n]*)</(?P=t)>$"),
    "word": re.compile(r"^(?:<feedback>(?P<feedback>[^<\n]*)</feedback>\n)?(?:<check>(?P<check>[^<\n]*)</check>\n)?"
                       r"(?:<candidates>(?P<candidates>[^<\n]*)</candidates>\n)?<(?P<t>attempt)>(?P<p>[^<\n]*)</(?P=t)>$"),
}


def native_to_canonical(task: str, native: str) -> Optional[str]:
    """A well-formed NATIVE turn (the frozen serialisation, as in the SFT files / the frozen canonical transcripts) ->
    the canonical envelope; None when the text is not of that form."""
    m = _NATIVE_FORMS[task].match(native.strip())
    if not m:
        return None
    lines = [(k, m.group(k)) for k in STATE_KEYS[task] if m.groupdict().get(k) is not None]
    return canonical_turn(lines, m.group("p"))


def canonicalize_assistant(task: str, content: str) -> str:
    """SFT-level mapping of one frozen assistant message (raises when it is not a well-formed native turn)."""
    out = native_to_canonical(task, content)
    if out is None or content != content.strip():
        raise ValueError(f"{task}: assistant message is not a well-formed native turn: {content[:80]!r}")
    return out


def decanonicalize_assistant(task: str, content: str) -> str:
    """Inverse of canonicalize_assistant (the kind of the action is inferred from the payload / the state)."""
    s = split_canonical(content, strict=True)
    if s["action_payload"] is None or content != content.strip():
        raise ValueError(f"{task}: not a canonical turn: {content[:80]!r}")
    p = s["action_payload"]
    keys = [k for k, _ in s["state_lines"]]
    if task == "circuit":
        if keys:
            raise ValueError("circuit turns carry no state")
        tag = "guess" if re.fullmatch(r"[01]{24}", p) else "query"
        return f"<{tag}>{p}</{tag}>"
    if task == "movie":
        tag = "recommend" if "scores" in keys else "question"
    else:
        tag = "attempt"
    if keys != [k for k in STATE_KEYS[task] if k in keys] or len(set(keys)) != len(keys):
        raise ValueError(f"{task}: state keys {keys} not in the frozen order")
    tags, unknown = state_to_native(task, s["state_lines"])
    if unknown:
        raise ValueError(f"{task}: unknown state keys {unknown}")
    return "\n".join(tags + [f"<{tag}>{p}</{tag}>"])


def c_fields(nat: Dict[str, object]) -> Dict[str, object]:
    return dict(nat["fields"])


def protocol_doc(task: str) -> dict:
    """The c entry written next to the frozen PROTOCOL into evaluation_protocol.json."""
    return {"version": C_VERSION, "task": task, "envelope": "<state>...</state> (optional, 'key: value' lines) then exactly one <action>...</action>",
            "state_keys": list(STATE_KEYS[task]), "action_tags": dict(ACTION_TAGS[task]), "strict": STRICT[task],
            "budgets": dict(BUDGETS[task]), "wrapper_sha256": __import__("hashlib").sha256(WRAPPER.encode()).hexdigest(),
            "rule": ("the raw output is split into the optional leading <state> block and the action (circuit/movie: the remainder "
                     "must be exactly one <action> tag; word: the LAST <action> tag), the task's own state lines become its native "
                     "scratchpad tags, the action becomes its native action tag, and the frozen parser judges the result "
                     "(circuit v1 strict; movie v2 path; word v2 path); no action = invalid = turn consumed; repeats as frozen"),
            "prompt": "the task prompt with its tag mentions rewritten to <action> / <state>, preceded by the task-agnostic wrapper; "
                      "frozen and sha256-pinned (stage3/prompts_c/)",
            "transcript": "circuit: the model's own stripped output (frozen rule); movie/word: the canonical envelope of the parsed "
                          "turn for a valid turn, the raw stripped output for an invalid one",
            "diagnostics": "per turn: c_state_present, c_state_ok, c_state_keys, c_state_chars, c_unknown_state_keys, c_action_found, "
                           "c_action_anywhere, c_native_tags_found"}


# ---------------------------------------------------------------------------
# task-specific wrappers (lazy imports of the evaluator's frozen modules; only usable inside an evaluator directory)
# ---------------------------------------------------------------------------
def classify_query_c(raw_output: str, asked: dict) -> dict:
    """Circuit query turn under c: <action>P</action> -> <query>P</query> -> the frozen strict classify_query."""
    from interactive_environment import classify_query
    nat = to_native("circuit", raw_output, "query")
    cls = classify_query(nat["native_text"], asked)
    cls.update(c_fields(nat))
    return cls


def score_final_c(raw_final_output: str, theta_star) -> dict:
    """Circuit final guess under c: <action>bits</action> -> <guess>bits</guess> -> the frozen strict score_final."""
    from interactive_environment import score_final
    nat = to_native("circuit", raw_final_output, "final")
    fin = score_final(nat["native_text"], theta_star)
    fin.update(c_fields(nat))
    return fin


def _canonical_transcript(task: str, cls: dict, raw_output: str) -> None:
    if cls["valid"]:
        canon = native_to_canonical(task, cls["transcript_text"])
        cls["transcript_text"] = canon if canon is not None else raw_output.strip()
    else:
        cls["transcript_text"] = raw_output.strip()
    cls["raw_equals_canonical"] = bool(cls["valid"] and raw_output.strip() == cls["transcript_text"])


def classify_question_c(raw_output: str, seen_titles: Sequence[str]) -> dict:
    """Movie question turn under c: state belief -> <belief>, <action>Q</action> -> <question>Q</question>, then the frozen v2
    classify_question (belief = diagnostics); transcript = the canonical envelope of the parsed turn."""
    from interactive_environment import classify_question
    nat = to_native("movie", raw_output, "query")
    cls = classify_question(nat["native_text"], seen_titles, "v2")
    cls["protocol"] = "c"
    _canonical_transcript("movie", cls, raw_output)
    cls.update(c_fields(nat))
    return cls


def score_final_movie_c(raw_final_output: str, env) -> dict:
    """Movie recommendation under c: state belief/scores -> tags, <action>T</action> -> <recommend>T</recommend>, frozen v2 score_final."""
    from interactive_environment import score_final
    nat = to_native("movie", raw_final_output, "final")
    fin = score_final(nat["native_text"], env, "v2")
    fin["protocol"] = "c"
    fin["final_raw_equals_canonical"] = bool(fin.get("parsed_recommendation") is not None and
                                             raw_final_output.strip() == native_to_canonical("movie", nat["native_text"]))
    fin.update(c_fields(nat))
    return fin


def make_word_env_c(ep: dict, max_turns: int):
    """Word environment under c: the frozen LLMWordEnv on the v2 path whose classify() first maps the canonical envelope
    (state feedback/check/candidates -> tags, the LAST <action>W</action> -> <attempt>W</attempt>)."""
    from interactive_environment import LLMWordEnv

    class LLMWordEnvC(LLMWordEnv):
        def __init__(self, ep, max_turns):
            super().__init__(ep, max_turns, "v2")
            self.c = True

        def classify(self, raw_output: str) -> dict:
            nat = to_native("word", raw_output, "query")
            cls = self._classify_v2(nat["native_text"])
            cls["lenient_attempt_found"] = bool(nat["fields"]["c_action_anywhere"])
            _canonical_transcript("word", cls, raw_output)
            cls.update(c_fields(nat))
            return cls

    return LLMWordEnvC(ep, max_turns)
