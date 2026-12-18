import numpy as np


def test_final_guess_scoring():
    from interactive_environment import score_final
    theta = np.array([int(c) for c in "100000001111011100010011"], dtype=np.uint8)
    ok = score_final("<guess>100000001111011100010011</guess>", theta)
    assert ok["final_parse_success"] and ok["success_at_18"] and ok["bit_accuracy_at_18"] == 1.0
    one_off = score_final(" <guess>000000001111011100010011</guess>\n", theta)
    assert one_off["final_parse_success"] and not one_off["success_at_18"]
    assert abs(one_off["bit_accuracy_at_18"] - 23 / 24) < 1e-12
    for bad in ["<guess>1000000011110111000100</guess>", "Answer: <guess>100000001111011100010011</guess>",
                "100000001111011100010011", "<guess>100000001111011100010011</guess><guess>0</guess>", ""]:
        r = score_final(bad, theta)
        assert not r["final_parse_success"] and not r["success_at_18"] and r["bit_accuracy_at_18"] == 0.0
    assert score_final("Answer: <guess>100000001111011100010011</guess>", theta)["lenient_guess_found"]
