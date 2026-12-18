# Track C canonical data: build + round-trip QC

Generated 2026-09-16T23:54:12-0500 by `stage3/canonical/canonicalize.py` (wrapper sha256 d40f0e8c693e5928…).

| Task | source (Track N subset / frozen val) | rows | assistant turns mapped | round trip | canonical file | prompt template sha256 (frozen -> canonical) |
|---|---|---:|---:|---|---|---|
| circuit | circuit_1800_seed0.jsonl (774f5eb9bb82…) / val.jsonl | 1800 + 435 val | 34,200 + 8,265 val | PASS | circuit_1800_seed0_c.jsonl (0b5e70b966b9…) | a598c05cd227… -> c6434549be18… |
| movie | movie_1800_seed0.jsonl (15cd2cc91545…) / val.jsonl | 1800 + 400 val | 19,800 + 4,400 val | PASS | movie_1800_seed0_c.jsonl (684bb4cc5939…) | d2e2469071e4… -> 9d367a1b3e86… |
| word | word_1800_seed0.jsonl (b4d3ad41c1da…) / val.jsonl | 1800 + 400 val | 4,167 + 923 val | PASS | word_1800_seed0_c.jsonl (a4ac3288b64c…) | ce8f759a6e7b… -> ce361d65cea5… |

Prompt edits (from `stage3/prompts_c/prompts_c_manifest.json`):

- `circuit/circuit_decoding_instruction.txt`: 2 edit(s) + wrapper; sha256 723cad5c1694… -> 469486bc718b…
  - `Write it as <query>C(x0,x1,x2)</query>, where C is A, B or C and x0,x1,x2 are bits, for example <query>B(0,1,1` -> `Write it as <action>C(x0,x1,x2)</action>, where C is A, B or C and x0,x1,x2 are bits, for example <action>B(0,`
  - `5. On query turns respond with exactly one <query>...</query> tag and nothing else.` -> `5. On query turns respond with exactly one <action>...</action> tag (after an optional <state>...</state> bloc`
- `circuit/circuit_decoding_last_turn_prompt.txt`: 3 edit(s); sha256 d99f2913caa3… -> b06fe3a82b86…
  - `as one 24-bit string inside <guess>...</guess>:` -> `as one 24-bit string inside <action>...</action>:`
  - `For example, <guess>000000000000000000000000</guess> would mean` -> `For example, <action>000000000000000000000000</action> would mean`
  - `Respond with exactly one <guess>...</guess> tag and nothing else.` -> `Respond with exactly one <action>...</action> tag (after an optional <state>...</state> block) and nothing els`
- `movie_v1/movie_recommendation_instruction.txt`: 2 edit(s) + wrapper; sha256 2bd42f3dc6f8… -> 86537d26b042…
  - `of the form <question>Would you prefer watching A over B?</question>,` -> `of the form <action>Would you prefer watching A over B?</action>,`
  - `4. On question turns respond with exactly one <question>...</question> tag and nothing else.` -> `4. On question turns respond with exactly one <action>...</action> tag (after an optional <state>...</state> b`
- `movie_v1/movie_recommendation_last_turn_prompt.txt`: 1 edit(s); sha256 dc7f3aa8ab60… -> 68b2230f6b75…
  - `reply with exactly one <recommend>TITLE</recommend> tag containing the title of one movie from the unseen list` -> `reply with exactly one <action>TITLE</action> tag (after an optional <state>...</state> block) containing the `
- `movie_v2/movie_recommendation_instruction.txt`: 2 edit(s) + wrapper; sha256 c39706e688e7… -> 953bd705c903…
  - `of the form <question>Would you prefer watching A over B?</question>,` -> `of the form <action>Would you prefer watching A over B?</action>,`
  - `4. Before every question, write your current estimate of the user's weights as <belief>w1, w2, w3, w4, w5, w6,` -> `4. Before every question, write your current estimate of the user's weights as a state block <state>
belief: w`
- `movie_v2/movie_recommendation_last_turn_prompt.txt`: 1 edit(s); sha256 9730985b92ca… -> 9ae2db041b06…
  - `Recommend now: first write your final estimate of the user's weights as <belief>w1, w2, w3, w4, w5, w6, w7, w8` -> `Recommend now: first write a state block <state>
belief: w1, w2, w3, w4, w5, w6, w7, w8
scores: TITLE: S; TITL`
- `word/word_guess_instruction.txt`: 1 edit(s) + wrapper; sha256 b4bbdfa4ef0a… -> 5b6efe8e9a04…
  - `All of your guesses should be structured as follows:
<attempt>Your guess</attempt>` -> `All of your guesses should be structured as follows:
<action>Your guess</action>`

```text
CANONICAL DATA QC PASS
```
