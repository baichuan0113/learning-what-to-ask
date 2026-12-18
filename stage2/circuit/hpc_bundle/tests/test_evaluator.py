import random

import pytest

from circuit_evaluator import (INPUT_ORDER, THETA_LEN, canonicalize_theta, evaluate_circuit,
                               evaluate_joint_truth_table, evaluate_truth_tables)
from circuit_generator import generate_circuit
from circuit_hypotheses import mask_to_str


def test_truth_table_ordering():
    # rows are 000,001,...,111 with x0 the most significant bit
    assert INPUT_ORDER == ["000", "001", "010", "011", "100", "101", "110", "111"]
    assert evaluate_circuit("x[0]") == "00001111"
    assert evaluate_circuit("x[1]") == "00110011"
    assert evaluate_circuit("x[2]") == "01010101"
    assert evaluate_circuit("( not ( x[2] | ( x[0] | x[1] ) ) )") == "10000000"


def test_official_rows_reproduce_lookup(official_manifest):
    for row in official_manifest["rows"]:
        assert evaluate_joint_truth_table(row["circuits"]) == row["theta_star"]


def test_joint_truth_table_length():
    circuits = ["( x[2] | ( x[0] & x[1] ) )", "( x[0] & ( x[1] | x[2] ) )", "( x[1] | ( x[0] & x[2] ) )"]
    theta = evaluate_joint_truth_table(circuits)
    assert len(theta) == THETA_LEN == 24 and set(theta) <= {"0", "1"}
    assert theta == "010101110000011100110111"
    tables = evaluate_truth_tables(circuits)
    assert [tables[k] for k in "ABC"] == ["01010111", "00000111", "00110111"]
    with pytest.raises(AssertionError):
        evaluate_joint_truth_table(circuits[:2])


def test_canonicalize_theta():
    assert canonicalize_theta(" 01010111 00000111 00110111 ") == "010101110000011100110111"
    for bad in ["0101", "0" * 23, "0" * 24 + "1", "2" * 24]:
        with pytest.raises(ValueError):
            canonicalize_theta(bad)


def test_ast_matches_string_evaluation():
    # the generator's mask arithmetic and the canonical string evaluator must agree
    rng = random.Random(0)
    for _ in range(500):
        n_and = rng.randrange(3)
        node = generate_circuit(rng, n_and, 2 - n_and, rng.randrange(3))
        assert evaluate_circuit(node.to_str()) == mask_to_str(node.mask)
