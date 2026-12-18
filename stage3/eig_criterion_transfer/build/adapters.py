"""Stage 3b task adapters: frozen source dialogues -> decision states; legal next actions; reference EIG of any candidate
set at a state; canonical payload / feedback rendering; official episodes + the frozen environment answer for rollouts.
Each adapter imports ONLY its own bundle (the three bundles share module names), so one process handles one task.
Nothing frozen is modified; all EIG code is the bundles' own (plan stage3b sections 4-5, 9)."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from s3b_common import STAGE2, STAGE3, TASK_NAMES

SUBSETS = {t: os.path.join(STAGE3, "data", "subsets", f"{t}_1800_seed0.jsonl") for t in ("circuit", "movie", "word")}
VAL_FILES = {"circuit": f"{STAGE2}/circuit/hpc_bundle/data/circuit_decoding/sft/circuit_sft_v1/elbo_eig/val.jsonl",
             "movie": f"{STAGE2}/movie/hpc_bundle_movie/data/movie_recommendation/sft/movie_sft_v2/elbo_eig/val.jsonl",
             "word": f"{STAGE2}/word/hpc_bundle_word/data/word_guess_stage2/sft/word_sft_v2/elbo_eig/val.jsonl"}
BUNDLES = {"circuit": f"{STAGE2}/circuit/hpc_bundle", "movie": f"{STAGE2}/movie/hpc_bundle_movie", "word": f"{STAGE2}/word/hpc_bundle_word"}
MANIFESTS = {"circuit": f"{STAGE2}/circuit/hpc_bundle/data/circuit_decoding/official_test_manifest.json",
             "movie": f"{STAGE2}/movie/hpc_bundle_movie/data/movie_recommendation/official_test_manifest.json",
             "word": f"{STAGE2}/word/hpc_bundle_word/data/word_guess/official_test_manifest.json"}
PROMPT_FILES = {"circuit": f"{STAGE2}/circuit/hpc_bundle/prompts/circuit_decoding_instruction.txt",
                "movie": f"{STAGE2}/movie/hpc_bundle_movie/prompts/movie_recommendation_instruction.txt",
                "word": f"{STAGE2}/word/hpc_bundle_word/prompts/word_guess_instruction.txt"}


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _read_rows(path: str) -> List[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def task_description(task: str) -> str:
    """The frozen task statement: the instruction text before its 'Rules:' (circuit, movie) / before the format lines (word)."""
    txt = open(PROMPT_FILES[task], encoding="utf-8").read()
    if task in ("circuit", "movie"):
        return txt.split("\nRules:")[0].strip()
    return txt.split("\nAll of your guesses should be structured")[0].strip()


# ---------------------------------------------------------------------------
class CircuitAdapter:
    task = "circuit"
    max_turns = 18

    def __init__(self):
        b = BUNDLES["circuit"]
        for p in (os.path.join(b, "evaluation"), b):
            if p not in sys.path:
                sys.path.insert(0, p)
        os.environ.setdefault("MTP_OFFLINE", "1")
        self.ch = importlib.import_module("circuit_hypotheses")
        self.sf = importlib.import_module("sft_format")
        self.eigd = importlib.import_module("exact_eig_diagnostics")
        self.ie = importlib.import_module("interactive_environment")
        self._pred: Dict[tuple, np.ndarray] = {}
        self.desc = task_description("circuit")

    # --- source dialogues -------------------------------------------------
    def load_dialogues(self, split: str, limit: Optional[int] = None) -> List[dict]:
        rows = _read_rows(SUBSETS["circuit"] if split == "train" else VAL_FILES["circuit"])
        out = []
        for r in rows[: limit] if limit else rows:
            msgs = r["messages"]
            m = re.search(r"AND=(\d+), OR=(\d+), NOT=(\d+)", msgs[1]["content"])
            inv = tuple(int(x) for x in m.groups())
            turns = []
            i = 2
            while i + 1 < len(msgs) and msgs[i]["role"] == "assistant" and msgs[i]["content"].startswith("<query>"):
                a = self.sf.parse_query(msgs[i]["content"])
                y = int(msgs[i + 1]["content"].strip())
                turns.append((a, y))
                i += 2
            assert len(turns) == 18, (r["episode_id"], len(turns))
            out.append({"episode_id": r["episode_id"], "public": {"inventory": inv, "config_text": msgs[1]["content"]}, "turns": turns})
        return out

    def task_text(self, public: dict) -> str:
        return self.desc + "\n\n" + public["config_text"].replace("\n\nAsk your first query.", "")

    # --- states -----------------------------------------------------------
    def pred(self, inv):
        if inv not in self._pred:
            self._pred[inv] = self.ch.build_hypothesis_space(tuple(inv))[1]
        return self._pred[inv]

    def new_state(self, public: dict):
        return self.eigd.EIGTracker(self.pred(tuple(public["inventory"])))

    def observe(self, state, action: int, feedback: int) -> None:
        state.observe(int(action), int(feedback))

    def legal(self, state) -> List[int]:
        return [int(a) for a in state.unqueried]

    def eig(self, state, actions: Sequence[int]) -> np.ndarray:
        return np.asarray(state.bayes.eig_bits(np.asarray(actions, dtype=int)), dtype=np.float64)

    def payload(self, public: dict, action: int) -> str:
        return self.sf.action_to_query_text(int(action))[len("<query>"):-len("</query>")]

    def feedback_str(self, public: dict, action: int, feedback) -> str:
        return str(int(feedback))

    # --- official episodes + frozen environment ----------------------------
    def official_episodes(self, n: Optional[int] = None) -> List[dict]:
        eps = self.ie.load_official_episodes(MANIFESTS["circuit"])
        out = []
        for e in eps[: n] if n else eps:
            comp = {"AND": int(e["inventory"][0]), "OR": int(e["inventory"][1]), "NOT": int(e["inventory"][2])}
            out.append({"episode_id": f"official_{e['row_idx']:04d}", "row_idx": int(e["row_idx"]),
                        "public": {"inventory": tuple(int(x) for x in e["inventory"]), "config_text": self.sf.config_message(3, 3, comp)},
                        "hidden": {"theta_star": [int(b) for b in e["theta_star"]]}})
        return out

    def env_answer(self, ep: dict, action: int):
        return int(ep["hidden"]["theta_star"][int(action)])

    def done(self, ep: dict, history) -> bool:
        return len(history) >= self.max_turns


# ---------------------------------------------------------------------------
class WordAdapter:
    task = "word"
    max_turns = 40

    def __init__(self):
        b = BUNDLES["word"]
        for p in (os.path.join(b, "stage2_word_guess"), os.path.join(b, "stage1_word_guess"), b):   # the packages import each other as top-level names
            if p not in sys.path:
                sys.path.insert(0, p)
        os.environ.setdefault("MTP_OFFLINE", "1")
        self.fb = importlib.import_module("stage1_word_guess.feedback")
        self.eigm = importlib.import_module("stage1_word_guess.eig")
        self.sf = importlib.import_module("stage2_word_guess.sft_format")
        self.ie = _load_module("word_eval_interactive_environment", os.path.join(b, "evaluation", "official", "interactive_environment.py"))
        self.name_to_code = {v: k for k, v in self.fb.COLOR_NAMES.items()}
        self._fbm: Dict[tuple, np.ndarray] = {}
        self.desc_template = task_description("word")

    def load_dialogues(self, split: str, limit: Optional[int] = None) -> List[dict]:
        rows = _read_rows(SUBSETS["word"] if split == "train" else VAL_FILES["word"])
        out = []
        for r in rows[: limit] if limit else rows:
            msgs = r["messages"]
            m = re.search(r"vocabulary: \[([A-Z, ]+)\]", msgs[0]["content"])
            vocab = [w.strip() for w in m.group(1).split(",")]
            assert len(vocab) == 40, r.get("episode_id")
            turns = []
            for i in range(1, len(msgs), 2):
                g = self.sf.parse_attempt(msgs[i]["content"])
                code = None
                if i + 1 < len(msgs):
                    names = [x.strip() for x in msgs[i + 1]["content"].split(",")]
                    code = self.fb.encode([self.name_to_code[x] for x in names])
                turns.append((vocab.index(g), code))
            out.append({"episode_id": r["episode_id"], "public": {"vocab": vocab}, "turns": turns})
        return out

    def task_text(self, public: dict) -> str:
        return self.desc_template.replace("[VOCAB]", "[" + ", ".join(public["vocab"]) + "]")

    def fbm(self, vocab):
        key = tuple(vocab)
        if key not in self._fbm:
            self._fbm[key] = self.fb.feedback_matrix(key)
        return self._fbm[key]

    def new_state(self, public: dict):
        return {"vocab": list(public["vocab"]), "history": [], "guessed": []}

    def observe(self, state, action: int, feedback: int) -> None:
        w = state["vocab"][int(action)]
        if w not in state["guessed"]:
            state["guessed"].append(w)
            state["history"].append((w, int(feedback)))

    def consistent(self, state) -> List[int]:
        return [k for k, w in enumerate(state["vocab"]) if all(self.fb.encode(self.fb.wordle_feedback(w, g)) == c for g, c in state["history"])]

    def legal(self, state) -> List[int]:
        return [k for k, w in enumerate(state["vocab"]) if w not in state["guessed"]]

    def eig(self, state, actions: Sequence[int]) -> np.ndarray:
        cons = self.consistent(state)
        q = np.zeros(len(state["vocab"]))
        q[cons] = 1.0 / len(cons)
        return np.asarray(self.eigm.eig_exact(q, self.fbm(state["vocab"]), list(actions)), dtype=np.float64)

    def payload(self, public: dict, action: int) -> str:
        return public["vocab"][int(action)]

    def feedback_str(self, public: dict, action: int, feedback) -> str:
        return self.sf.feedback_text(self.fb.decode(int(feedback)))

    def official_episodes(self, n: Optional[int] = None) -> List[dict]:
        eps = self.ie.load_official_episodes(MANIFESTS["word"])
        return [{"episode_id": e["episode_id"], "row_idx": int(e["row_idx"]), "public": {"vocab": list(e["vocab"])}, "hidden": {"secret": e["secret_word"]}}
                for e in (eps[: n] if n else eps)]

    def env_answer(self, ep: dict, action: int):
        return int(self.fb.encode(self.fb.wordle_feedback(ep["hidden"]["secret"], ep["public"]["vocab"][int(action)])))

    def done(self, ep: dict, history) -> bool:
        return len(history) >= self.max_turns or any(c == self.fb.ALL_GREEN_CODE for _, c in history)


# ---------------------------------------------------------------------------
class MovieAdapter:
    task = "movie"
    max_turns = 10

    def __init__(self, n_particles: int = 200_000, seed: int = 0, tau: float = 0.1):
        b = BUNDLES["movie"]
        for p in (os.path.join(b, "evaluation", "official_v2"), b):
            if p not in sys.path:
                sys.path.insert(0, p)
        os.environ.setdefault("MTP_OFFLINE", "1")
        self.mt = importlib.import_module("movie_task")
        self.sf = importlib.import_module("sft_format")
        self.ped = importlib.import_module("particle_eig_diagnostics")
        self.ie = importlib.import_module("interactive_environment")
        self.mts = importlib.import_module("master_trace_schema")
        self.n_particles, self.seed, self.tau = int(n_particles), int(seed), float(tau)
        self.pairs = [tuple(p) for p in self.mt.ALL_PAIRS]
        self._bank: Dict[str, dict] = {}
        self._ref_cache: Tuple[Optional[str], Optional[object]] = (None, None)
        self.desc = task_description("movie")

    def _bank_rows(self, split: str) -> Dict[str, dict]:
        if split not in self._bank:
            d = os.path.join(BUNDLES["movie"], "data", "movie_recommendation", "episode_bank_main")
            self._bank[split] = {r["episode_id"]: r for r in self.mts.load_raw_bank_split(d, split)}
        return self._bank[split]

    def load_dialogues(self, split: str, limit: Optional[int] = None) -> List[dict]:
        rows = _read_rows(SUBSETS["movie"] if split == "train" else VAL_FILES["movie"])
        bank = self._bank_rows(split)
        out = []
        for r in rows[: limit] if limit else rows:
            br = bank[r["episode_id"]]
            pub = self.mt.public_view(br)
            seen = [self.mt.normalize_title(t) for t in pub["seen_movies_names"]]
            msgs = r["messages"]
            turns = []
            i = 2
            while i + 1 < len(msgs) and msgs[i]["role"] == "assistant" and "<question>" in msgs[i]["content"]:
                action = msgs[i]["content"].split("</belief>", 1)[-1].strip()
                a, bb = self.sf.parse_question(action, seen)
                ia, ib = seen.index(a), seen.index(bb)
                turns.append(((ia, ib), msgs[i + 1]["content"].strip()))
                i += 2
            assert len(turns) == 10, (r["episode_id"], len(turns))
            out.append({"episode_id": r["episode_id"], "public": pub, "turns": turns})
        return out

    def task_text(self, public: dict) -> str:
        return self.desc + "\n\n" + self.sf.config_message(public).replace("\n\nAsk your first question.", "")

    def new_state(self, public: dict):
        key = self.mt.table_hash(public["seen_movies_attribute_scores"], public["unseen_movies_attribute_scores"])
        if self._ref_cache[0] != key:
            ref = self.ped.ReferencePosterior(public["seen_movies_attribute_scores"], public["unseen_movies_attribute_scores"], self.n_particles, self.seed, self.tau)
            self._ref_cache = (key, ref)
        ref = self._ref_cache[1]
        ref.reset()
        return {"ref": ref, "asked": set(), "public": public}

    def observe(self, state, action, feedback: str) -> None:
        i, j = (int(action[0]), int(action[1]))
        state["ref"].update(i, j, feedback)
        state["asked"].add((min(i, j), max(i, j)))

    def legal(self, state) -> List[tuple]:
        return [p for p in self.pairs if p not in state["asked"]]

    def eig(self, state, actions: Sequence[tuple]) -> np.ndarray:
        all_e = state["ref"].eig_all_pairs()
        return np.asarray([all_e[self.mt.pair_index(int(a[0]), int(a[1]))] for a in actions], dtype=np.float64)

    def payload(self, public: dict, action) -> str:
        seen = public["seen_movies_names"]
        return self.sf.question_text(seen[int(action[0])], seen[int(action[1])])[len("<question>"):-len("</question>")]

    def feedback_str(self, public: dict, action, feedback) -> str:
        return str(feedback)

    def official_episodes(self, n: Optional[int] = None) -> List[dict]:
        eps = self.ie.load_official_episodes(MANIFESTS["movie"])
        return [{"episode_id": e["episode_id"], "row_idx": int(e["row_idx"]), "public": e["public"], "hidden": {"u_seen": [float(x) for x in e["u_seen"]]}}
                for e in (eps[: n] if n else eps)]

    def env_answer(self, ep: dict, action):
        u = ep["hidden"]["u_seen"]
        return self.mt.answer_for_pair(u[int(action[0])], u[int(action[1])], 0.0)

    def done(self, ep: dict, history) -> bool:
        return len(history) >= self.max_turns


ADAPTERS = {"circuit": CircuitAdapter, "word": WordAdapter, "movie": MovieAdapter}


def get_adapter(task: str):
    return ADAPTERS[task]()


def action_key_json(a):
    return list(a) if isinstance(a, tuple) else a
