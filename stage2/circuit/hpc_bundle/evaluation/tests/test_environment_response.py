import numpy as np


def test_action_answer_mapping(episodes):
    from interactive_environment import CircuitEnvironment
    from sft_format import action_to_query_text
    for ep in episodes[:: 30]:
        env = CircuitEnvironment(ep["theta_star"])
        theta = "".join(str(int(b)) for b in ep["theta_star"])
        for a in range(24):
            assert env.answer(a) == int(theta[a])
        # A(0,0,0) -> bit 0 of A; B(0,0,0) -> bit 8; C(1,1,1) -> bit 23 (A|B|C, i = 4*x0+2*x1+x2)
        assert action_to_query_text(0) == "<query>A(0,0,0)</query>"
        assert action_to_query_text(8) == "<query>B(0,0,0)</query>"
        assert action_to_query_text(23) == "<query>C(1,1,1)</query>"


def test_environment_matches_stage1_simulator(episodes):
    from circuit_validation import CircuitEnvironment as Stage1Env
    from interactive_environment import CircuitEnvironment
    ep = episodes[7]
    e1, e2 = Stage1Env(ep["theta_star"]), CircuitEnvironment(ep["theta_star"])
    assert [e1.step(a) for a in range(24)] == [e2.answer(a) for a in range(24)]


def test_environment_exposes_only_answer():
    from interactive_environment import CircuitEnvironment
    env = CircuitEnvironment(np.zeros(24, dtype=np.uint8))
    public = [n for n in dir(env) if not n.startswith("_")]
    assert public == ["answer"]
