"""Plan 32.3 / 40: no future query/answer and no turn 19-24 information in context."""
import os

from master_trace_schema import TEACHERS, read_jsonl, trace_path
from sft_format import action_to_query_text, load_prompts, parse_query
from tests.conftest import SMALL_N


def _name(a):
    return action_to_query_text(a)[len("<query>"):-len("</query>")]


def test_sft_contains_no_turn_19_to_24_information(small_sft, small_traces):
    ins = load_prompts()["instruction"]
    for t in TEACHERS:
        for s in SMALL_N:
            rows = read_jsonl(os.path.join(small_sft, t, f"{s}.jsonl"))
            traces = read_jsonl(trace_path(small_traces, s, t))
            for r, tr in zip(rows, traces):
                text = "\n".join(m["content"] for m in r["messages"])
                first18 = [a for a, _ in tr["interactions"][:18]]
                for a, _ in tr["interactions"][18:]:
                    assert a not in first18
                    assert text.count(_name(a)) == ins.count(_name(a))
                assert tr["map_table_by_turn"][24] not in text or tr["map_table_by_turn"][24] == tr["map_table_by_turn"][18]


def test_prefix_before_each_query_has_only_past_observations(small_sft):
    ins = load_prompts()["instruction"]
    for t in TEACHERS:
        rows = read_jsonl(os.path.join(small_sft, t, "train.jsonl"))
        for r in rows:
            msgs = r["messages"]
            actions = [parse_query(msgs[2 + 2 * k]["content"]) for k in range(18)]
            for k in range(18):
                prefix = "\n".join(m["content"] for m in msgs[: 2 + 2 * k])
                for a in actions[:k]:
                    assert prefix.count(_name(a)) >= 1
                for a in actions[k:]:
                    assert prefix.count(_name(a)) == ins.count(_name(a))
                # answers seen so far are exactly the k past answers
                answers = [m["content"] for m in msgs[3: 2 + 2 * k: 2]]
                assert len(answers) == k and all(x in ("0", "1") for x in answers)
