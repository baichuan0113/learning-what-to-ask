# Circuit Decoding belief-scratchpad prompt template (v2)

Written 2026-09-19 for the belief-scratchpad distillation condition (the circuit counterpart of the movie
`prompts_v2/`).  The v1 template in `../prompts/` is untouched and stays the template of every action-only
condition.  Differences from v1:

* `circuit_decoding_instruction.txt`: rule 5 asks for `<belief>b1, ..., b24</belief>` (24 per-bit marginals,
  two decimals, final-answer bit order; the prior before the first query) before every `<query>`.
* `circuit_decoding_last_turn_prompt.txt`: the final turn writes the belief, then the `<guess>`; a guess bit
  should be 1 exactly when the written marginal is above 0.50 (read-out consistency, mirrors the movie
  "recommend = argmax of the written scores" rule).

The belief in the training targets is the TEACHER's own belief after the answers so far: for the ELBO
teachers the variational posterior q_t (sum_k q_t(theta_k) * pred[k, bit]); for the exact-Bayes teacher the
exact posterior on the version space.  The scratchpad is never scored: the evaluator strips a leading
`<belief>...</belief>` block and parses the remaining text with the frozen v1 parsers.
