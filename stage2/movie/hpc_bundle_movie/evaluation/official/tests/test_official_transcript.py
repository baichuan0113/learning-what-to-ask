"""Transcript equality with the SFT format, invalid/repeat transcript, hidden-field leakage."""
import os

from conftest import OFFICIAL

FORBIDDEN_WORDS = ["theta", "user_preference_function", "utility", "u_seen", "u_unseen", "best_unseen", "posterior",
                   "EIG", "eig_", "row_idx", "episode_id", "official_", "weights are"]


def _valid_history(ep, pairs):
    from interactive_environment import make_environment
    from movie_task import normalize_title
    from sft_format import question_text
    env = make_environment(ep)
    seen = [normalize_title(t) for t in ep["public"]["seen_movies_names"]]
    inter, hist = [], []
    for i, j in pairs:
        rec = env.ask_idx(i, j)
        inter.append([i, j, rec["answer"]])
        hist.append((question_text(seen[i], seen[j]), rec["feedback"]))
    return inter, hist, env


def test_eval_prefix_equals_sft_transcript(episodes, prompts):
    """For every well-formed prefix the evaluator prompt == sft_format.build_messages minus the final assistant message."""
    from interactive_environment import build_final_messages, build_question_messages
    from sft_format import build_messages, expected_message_count
    pairs = [(0, 1), (2, 3), (4, 5), (1, 0), (6, 7), (8, 9), (0, 1), (10, 11), (12, 13), (14, 15)]   # incl. repeats
    for ep in episodes:
        inter, hist, _ = _valid_history(ep, pairs)
        train = build_messages(prompts["prompts"], ep["public"], inter, 0)
        assert len(train) == expected_message_count() == 24
        for k in range(11):                                   # every question-turn prefix
            assert build_question_messages(prompts["prompts"], ep["public"], hist[:k]) == train[:2 + 2 * k]
        assert build_final_messages(prompts["prompts"], ep["public"], hist) == train[:-1]


def test_classified_valid_turn_uses_canonical_text(episodes, prompts):
    from interactive_environment import classify_question, environment_step, make_environment
    from movie_task import normalize_title
    from sft_format import question_text
    ep = episodes[0]
    seen = [normalize_title(t) for t in ep["public"]["seen_movies_names"]]
    env = make_environment(ep)
    raw = f"  <question>Would you prefer watching  {seen[3]}   over {seen[7]} ?</question>\n"
    cls = classify_question(raw, ep["public"]["seen_movies_names"])
    assert cls["valid"] and cls["parsed_titles"] == [seen[3], seen[7]] and cls["pair_idx"] == [3, 7]
    assert cls["transcript_text"] == question_text(seen[3], seen[7]) and not cls["raw_equals_canonical"]
    cls2 = classify_question(question_text(seen[3], seen[7]), seen)
    assert cls2["valid"] and cls2["raw_equals_canonical"]
    rec = environment_step(env, cls2)
    assert rec["valid"] and not rec["repeated"] and rec["feedback"] in ("Yes", "No", "No Preference")
    rec2 = environment_step(env, classify_question(question_text(seen[7], seen[3]), seen))
    assert rec2["repeated"] and {rec["answer"], rec2["answer"]} in ({"Yes", "No"}, {"No Preference"})


def test_invalid_turns_keep_raw_text_and_feedback(episodes, prompts):
    from interactive_environment import INVALID_FEEDBACK, build_question_messages, classify_question, environment_step, make_environment
    from movie_task import normalize_title
    ep = episodes[1]
    seen = [normalize_title(t) for t in ep["public"]["seen_movies_names"]]
    unseen = ep["public"]["unseen_movies_names"]
    env = make_environment(ep)
    bad = ["Let me think.", f"<question>Would you prefer watching {seen[0]} over {seen[0]}?</question>",
           f"<question>Would you prefer watching {seen[0]} over {unseen[0]}?</question>",
           f"Sure! <question>Would you prefer watching {seen[0]} over {seen[1]}?</question>",
           f"<question>Would you prefer watching {seen[0]} over {seen[1]}?</question><question>x</question>", ""]
    hist = []
    for raw in bad:
        cls = classify_question(raw, seen)
        assert not cls["valid"] and cls["pair_idx"] is None and cls["transcript_text"] == raw.strip()
        rec = environment_step(env, cls)
        assert rec["valid"] is False and rec["answer"] is None and rec["feedback"] == INVALID_FEEDBACK == "Invalid question."
        hist.append((cls["transcript_text"], rec["feedback"]))
    assert classify_question(bad[3], seen)["lenient_question_found"] and not classify_question(bad[0], seen)["lenient_question_found"]
    msgs = build_question_messages(prompts["prompts"], ep["public"], hist)
    assert msgs[2] == {"role": "assistant", "content": "Let me think."} and msgs[3] == {"role": "user", "content": "Invalid question."}
    assert env.rates()["valid_question_rate"] == 0.0 and len(env.asked_pairs) == 0


def test_hidden_state_never_model_visible(episodes, prompts):
    from interactive_environment import build_final_messages
    from movie_task import normalize_title
    from sft_format import question_text
    for ep in episodes:
        seen = [normalize_title(t) for t in ep["public"]["seen_movies_names"]]
        hist = [(question_text(seen[k], seen[k + 1]), "Yes") for k in range(10)]
        text = "\n".join(m["content"] for m in build_final_messages(prompts["prompts"], ep["public"], hist))
        assert str(ep["theta_star"]) not in text and ", ".join(f"{v:.1f}" for v in ep["theta_star"]) + "\n" not in text
        for w in FORBIDDEN_WORDS:
            assert w not in text, w
        for t in ep["public"]["seen_movies_names"] + ep["public"]["unseen_movies_names"]:
            assert normalize_title(t) in text


def test_prompt_builder_source_has_no_private_fields():
    src = open(os.path.join(OFFICIAL, "interactive_environment.py")).read()
    body = src.split("def build_question_messages")[1].split("def classify_question")[0]
    for w in ("theta", "u_seen", "u_unseen", "best_unseen", "posterior", "eig", "score_recommendation"):
        assert w not in body, w
