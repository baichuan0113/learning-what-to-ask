"""Track C prompts (stage3 plan rev 2, Appendix A): the frozen Stage-2 prompt files with their tag mentions rewritten to the
canonical envelope (<action>, and for the movie v2 belief rule a <state> block), everything else verbatim, preceded by the
task-agnostic wrapper (c_protocol.WRAPPER).  Deterministic exact-match edits (each must occur exactly once); the outputs
keep the frozen file names so the evaluators' prompt loaders read them unchanged; a manifest records every edit + sha256.

    python stage3/canonical/make_prompts_c.py            -> stage3/prompts_c/{circuit,movie_v1,movie_v2,word}/..., prompts_c_manifest.json"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE3 = os.path.abspath(os.path.join(HERE, ".."))
STAGE2 = os.path.join(os.path.dirname(STAGE3), "stage2")
sys.path.insert(0, os.path.join(STAGE3, "evaluation", "c_protocol"))
from c_protocol import WRAPPER  # noqa: E402

OUT = os.path.join(STAGE3, "prompts_c")
SRC = {"circuit": f"{STAGE2}/circuit/hpc_bundle/prompts", "movie_v1": f"{STAGE2}/movie/hpc_bundle_movie/prompts",
       "movie_v2": f"{STAGE2}/movie/hpc_bundle_movie/prompts_v2", "word": f"{STAGE2}/word/hpc_bundle_word/prompts"}
FILES = {"circuit": ("circuit_decoding_instruction.txt", "circuit_decoding_last_turn_prompt.txt"),
         "movie_v1": ("movie_recommendation_instruction.txt", "movie_recommendation_last_turn_prompt.txt"),
         "movie_v2": ("movie_recommendation_instruction.txt", "movie_recommendation_last_turn_prompt.txt"),
         "word": ("word_guess_instruction.txt",)}
WRAPPED = {"circuit": "circuit_decoding_instruction.txt", "movie_v1": "movie_recommendation_instruction.txt",
           "movie_v2": "movie_recommendation_instruction.txt", "word": "word_guess_instruction.txt"}   # the message that opens the dialogue
OPT_STATE = " (after an optional <state>...</state> block)"
EDITS = {
 ("circuit", "circuit_decoding_instruction.txt"): [
  ("Write it as <query>C(x0,x1,x2)</query>, where C is A, B or C and x0,x1,x2 are bits, for example <query>B(0,1,1)</query>.",
   "Write it as <action>C(x0,x1,x2)</action>, where C is A, B or C and x0,x1,x2 are bits, for example <action>B(0,1,1)</action>."),
  ("5. On query turns respond with exactly one <query>...</query> tag and nothing else.",
   "5. On query turns respond with exactly one <action>...</action> tag" + OPT_STATE + " and nothing else."),
 ],
 ("circuit", "circuit_decoding_last_turn_prompt.txt"): [
  ("as one 24-bit string inside <guess>...</guess>:", "as one 24-bit string inside <action>...</action>:"),
  ("For example, <guess>000000000000000000000000</guess> would mean", "For example, <action>000000000000000000000000</action> would mean"),
  ("Respond with exactly one <guess>...</guess> tag and nothing else.", "Respond with exactly one <action>...</action> tag" + OPT_STATE + " and nothing else."),
 ],
 ("movie_v1", "movie_recommendation_instruction.txt"): [
  ("of the form <question>Would you prefer watching A over B?</question>,", "of the form <action>Would you prefer watching A over B?</action>,"),
  ("4. On question turns respond with exactly one <question>...</question> tag and nothing else.",
   "4. On question turns respond with exactly one <action>...</action> tag" + OPT_STATE + " and nothing else."),
 ],
 ("movie_v1", "movie_recommendation_last_turn_prompt.txt"): [
  ("reply with exactly one <recommend>TITLE</recommend> tag containing the title of one movie from the unseen list, written exactly as listed, and nothing else.",
   "reply with exactly one <action>TITLE</action> tag" + OPT_STATE + " containing the title of one movie from the unseen list, written exactly as listed, and nothing else."),
 ],
 ("movie_v2", "movie_recommendation_instruction.txt"): [
  ("of the form <question>Would you prefer watching A over B?</question>,", "of the form <action>Would you prefer watching A over B?</action>,"),
  ("4. Before every question, write your current estimate of the user's weights as <belief>w1, w2, w3, w4, w5, w6, w7, w8</belief> (eight numbers between 0.00 and 0.90 with two decimals, in the attribute order given; before the first question use your prior estimate), then exactly one <question>...</question> tag, and nothing else. Update the estimate after each answer.",
   "4. Before every question, write your current estimate of the user's weights as a state block <state>\nbelief: w1, w2, w3, w4, w5, w6, w7, w8\n</state> (eight numbers between 0.00 and 0.90 with two decimals, in the attribute order given; before the first question use your prior estimate), then exactly one <action>...</action> tag, and nothing else. Update the estimate after each answer."),
 ],
 ("movie_v2", "movie_recommendation_last_turn_prompt.txt"): [
  ("Recommend now: first write your final estimate of the user's weights as <belief>w1, w2, w3, w4, w5, w6, w7, w8</belief>, then <scores>TITLE: S; TITLE: S; ...</scores> listing every unseen movie in the order given with S = its score under your estimated weights (two decimals), then exactly one <recommend>TITLE</recommend> tag containing the title of the unseen movie with the highest score, written exactly as listed, and nothing else.",
   "Recommend now: first write a state block <state>\nbelief: w1, w2, w3, w4, w5, w6, w7, w8\nscores: TITLE: S; TITLE: S; ...\n</state> with your final estimate of the user's weights on the belief line and, on the scores line, every unseen movie in the order given with S = its score under your estimated weights (two decimals), then exactly one <action>TITLE</action> tag containing the title of the unseen movie with the highest score, written exactly as listed, and nothing else."),
 ],
 ("word", "word_guess_instruction.txt"): [
  ("All of your guesses should be structured as follows:\n<attempt>Your guess</attempt>",
   "All of your guesses should be structured as follows:\n<action>Your guess</action>"),
 ],
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main(argv=None):
    man = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "wrapper": WRAPPER, "wrapper_sha256": sha256_bytes(WRAPPER.encode()),
           "rule": "exact-match edits of the frozen prompt files (each once); the dialogue-opening file gets the wrapper + a blank line in front; "
                   "everything else byte-identical", "files": {}}
    for key, files in FILES.items():
        os.makedirs(os.path.join(OUT, key), exist_ok=True)
        for fn in files:
            src = os.path.join(SRC[key], fn)
            raw = open(src, "rb").read()
            text = raw.decode("utf-8")
            edits = EDITS.get((key, fn), [])
            applied = []
            for old, new in edits:
                k = text.count(old)
                if k != 1:
                    raise SystemExit(f"STOP: {src}: edit anchor occurs {k} times:\n{old[:120]!r}")
                text = text.replace(old, new)
                applied.append({"old": old, "new": new})
            if fn == WRAPPED[key]:
                text = WRAPPER + "\n\n" + text
            for tag in ("<query>", "<guess>", "<question>", "<recommend>", "<attempt>", "<belief>", "<scores>"):
                if tag in text:
                    raise SystemExit(f"STOP: {key}/{fn}: native tag {tag} still mentioned after the edits")
            dst = os.path.join(OUT, key, fn)
            with open(dst, "w", encoding="utf-8") as f:
                f.write(text)
            man["files"][f"{key}/{fn}"] = {"source": src, "source_sha256": sha256_bytes(raw), "output": dst, "output_sha256": sha256_bytes(text.encode("utf-8")),
                                          "edits": applied, "wrapper_prepended": fn == WRAPPED[key]}
            print(f"{key}/{fn}: {len(applied)} edits{' + wrapper' if fn == WRAPPED[key] else ''} -> {dst}")
    with open(os.path.join(OUT, "prompts_c_manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    readme = ["# Track C prompts (stage3 plan rev 2, Appendix A)", "",
              "Generated by `stage3/canonical/make_prompts_c.py` from the frozen Stage-2 prompt files: the tag mentions are rewritten to the",
              "canonical envelope (`<action>`; the movie v2 belief rule and last-turn prompt describe a `<state>` block), everything else is",
              "verbatim, and the file that opens the dialogue (the system prompt of circuit / movie, the word user instruction) is preceded by the",
              "task-agnostic wrapper (rev 1, section 6) + a blank line.  `prompts_c_manifest.json` lists every edit and the sha256 of every",
              "source and output file.  The evaluators load these directories through their ordinary prompt loaders (protocol `c` configs).", "",
              "```text", WRAPPER, "```", ""]
    with open(os.path.join(OUT, "README.md"), "w") as f:
        f.write("\n".join(readme))
    return 0


if __name__ == "__main__":
    sys.exit(main())
