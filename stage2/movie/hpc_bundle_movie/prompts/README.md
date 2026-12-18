# Frozen Movie Recommendation prompt template (Stage 2, canonical)

Provenance (plan section 14): the paper (arXiv:2508.10142, appendix A.1) gives the question wording
"Would you prefer watching $option_1 over $option_2?" and the answer set Yes / No / No Preference, the
10-question budget and the single final recommendation from the unseen list; it does not publish its
system prompt.  These two files are therefore ONE frozen canonical template written from that protocol
in the style of the circuit template (tag convention `<question>...</question>` / `<recommend>...</recommend>`).

* `movie_recommendation_instruction.txt`      -> system message (no per-episode fields)
* `movie_recommendation_last_turn_prompt.txt` -> user message after the 10th answer

The per-episode configuration user message (attribute names, the 20 seen and 40 unseen movies with their
scores, 1 / 2 decimals exactly as in the dataset) and the question / answer / recommendation serialisation
live in `sft_format.py` (one canonical parser + serialiser for training and for the student evaluation).
The same template must be used for the controlled student evaluation unless the human changes the protocol.
The template sha256 = sha256(instruction + SEP + last_turn + SEP + CONFIG_FORMAT_VERSION) is pinned by every job.
