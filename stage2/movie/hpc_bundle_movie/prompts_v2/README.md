# prompts_v2 — reasoning-distilled (belief scratchpad) protocol

v2 plan (stage2/movie/stepbystep/stage2_movie_v2_reasoning_distillation_plan.md, D4). Same configuration message as v1
(`sft_format.config_message`); rule 4 of the instruction and the last-turn prompt require the scratchpad:
`<belief>8 x %.2f in [0.00, 0.90]</belief>` before every `<question>`, and `<belief>` + `<scores>TITLE: %.2f; ... (40, listed order)</scores>`
before `<recommend>`.  Loaded by `sft_format_v2.load_prompts_v2()` (template hash differs from v1).  v1 `prompts/` are untouched.
