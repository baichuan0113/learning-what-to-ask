# Frozen Circuit Decoding prompt template (Stage 2, canonical)

Provenance (plan section 24): the supplied `hpc_bundle/` and the parent
repository `paper_distilliation/` contain **no** upstream MTP
`circuit_decoding/instruction.txt` or `last_turn_prompt.txt` files (searched
2026-09-07: no file named *instruction*/*last_turn*/*prompt* and no
`<query>`/`<guess>` strings outside the plan documents).  These two files are
therefore ONE frozen canonical template written from the documented task
protocol (docs/stage1_circuit_summary.md: public inventory only, one
(circuit, input) query per turn, single-bit answer, 18-query budget, final
full-truth-table answer, 24-bit canonical theta ordering A|B|C, row index
i = 4*x0 + 2*x1 + x2).

* `circuit_decoding_instruction.txt`  -> system message (no per-episode fields)
* `circuit_decoding_last_turn_prompt.txt` -> user message after the 18th answer

The per-episode configuration user message and the query / answer / guess
serialisation live in `sft_format.py` (one canonical parser + serializer for
training and for later evaluation).  The same template must be used for the
controlled student evaluation unless the human changes the protocol.  The
example guess in the last-turn prompt is the all-zeros table, which no
circuit in the grammar can realise (each input is used exactly once), so it
can never coincide with a hidden truth table.
