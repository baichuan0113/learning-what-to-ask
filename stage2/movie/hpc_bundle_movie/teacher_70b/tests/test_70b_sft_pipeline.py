"""Plan section 21 tests for the 70B SFT compiler / QC / freeze on mock traces (CPU)."""
import copy
import json
import os
import subprocess

import pytest

from teacher_70b.tests.conftest import TEST_PARTICLES, dump_cfg, mock_teacher  # noqa: F401


@pytest.fixture(scope="module")
def sft_cfg(tmp_path_factory, mini_cfg, bank, prompts):
    """mini_cfg with EIG-mock 70B traces (train / val / synthetic_test) in a fresh temp tree."""
    from common import trace_file
    from diagnose_70b_traces import add_diagnostics
    from generate_70b_master_traces import EpisodeState, run_wave
    from master_trace_schema import load_raw_bank_split, write_jsonl_atomic
    root = tmp_path_factory.mktemp("s70")
    c = copy.deepcopy(mini_cfg)
    c["traces_dir"], c["sft_dir"], c["frozen_dir"] = str(root / "traces"), str(root / "sft"), str(root / "frozen")
    mock = mock_teacher(policy="eig", final="map")
    for split in c["splits"]:
        raw = load_raw_bank_split(c["bank"], split)
        recs = run_wave(mock, prompts, c, bank, [EpisodeState(i, raw[i], split, c) for i in range(len(raw))], 0)
        add_diagnostics(recs, TEST_PARTICLES, 0, 0.1, workers=1)
        write_jsonl_atomic(trace_file(c, split), recs)
    c["_cfg_path"] = dump_cfg(c, root / "cfg.yaml")
    return c


def _ensure_compiled(sft_cfg):
    import compile_70b_sft as C
    from common import sft_file
    if not os.path.exists(sft_file(sft_cfg, "train")):
        assert C.main(["--config", sft_cfg["_cfg_path"], "--force"]) == 0


def test_master_trace_qc_passes_on_mock(sft_cfg, tmp_path):
    import validate_70b_master_traces as V
    out = tmp_path / "qc.json"
    assert V.main(["--config", sft_cfg["_cfg_path"], "--out", str(out)]) == 0
    res = json.load(open(out))
    assert res["status"] == "PASS" and res["n_failed"] == 0 and set(res["files"]) == {f"{s}/llama31_70b_instruct" for s in sft_cfg["splits"]}


def test_sft_compile_matches_the_reference_structure(sft_cfg):
    import compile_70b_sft as C
    from common import reference_sft_file, resolve, sft_file, sft_teacher_dir
    from master_trace_schema import read_jsonl
    from sft_format import expected_message_count
    assert C.main(["--config", sft_cfg["_cfg_path"], "--force"]) == 0
    for split in sft_cfg["sft_splits"]:
        rows = read_jsonl(sft_file(sft_cfg, split))
        ref = read_jsonl(reference_sft_file(sft_cfg, split))
        assert len(rows) == sft_cfg["_n"][split] == len(ref)
        assert [r["episode_id"] for r in rows] == [x["episode_id"] for x in ref]
        for r, x in zip(rows, ref):
            assert len(r["messages"]) == expected_message_count(10) == 24
            assert [m["role"] for m in r["messages"]] == [m["role"] for m in x["messages"]]
            assert r["messages"][0] == x["messages"][0] and r["messages"][1] == x["messages"][1] and r["messages"][-2] == x["messages"][-2]
            assert r["schema_version"] == x["schema_version"] == "movie_sft_v1" and r["prompt_template_sha256"] == x["prompt_template_sha256"]
            assert r["teacher"] == "llama31_70b_instruct" and r["teacher_model"] == sft_cfg["teacher_model"]
            assert r["compiler_version_70b"] == "compile_70b_sft_v1" and r["final_target_source"] == "teacher_recommendation_at_10"
            assert r["messages"][-1]["content"].startswith("<recommend>")
    tdir = sft_teacher_dir(sft_cfg)
    assert all(os.path.exists(os.path.join(tdir, f)) for f in ("stats.json", "report.md"))
    assert os.path.exists(os.path.join(resolve(sft_cfg["sft_dir"]), "compile_summary.json"))
    assert C.main(["--config", sft_cfg["_cfg_path"]]) == 3            # refuses to overwrite without --force


def test_sft_qc_and_hidden_leakage_zero(sft_cfg, tmp_path):
    import validate_70b_sft as S
    from common import sft_file
    from master_trace_schema import PRIVATE_FIELDS, load_raw_bank_split, read_jsonl
    from movie_task import utilities
    from sft_format import visible_text
    from validate_sft_dataset import _theta_strings
    _ensure_compiled(sft_cfg)
    out = tmp_path / "sft_qc.json"
    assert S.main(["--config", sft_cfg["_cfg_path"], "--out", str(out)]) == 0
    res = json.load(open(out))
    assert res["status"] == "PASS" and res["n_failed"] == 0
    for split in sft_cfg["sft_splits"]:
        raw = load_raw_bank_split(sft_cfg["bank"], split)
        rows = read_jsonl(sft_file(sft_cfg, split))
        assert len(rows) == len(raw)
        for r, x in zip(rows, raw):
            vis = visible_text(r["messages"])
            assert not any(s in vis for s in _theta_strings(x["theta_star"]))
            for u in list(utilities(x["theta_star"], x["seen_movies_attribute_scores"])) + list(utilities(x["theta_star"], x["unseen_movies_attribute_scores"])):
                assert f"{u:.4f}" not in vis and f"{u:.3f}" not in vis
            keys = set(r) - {"messages"}
            assert not (keys & set(PRIVATE_FIELDS)) and not (keys & {"turns", "raw_outputs", "raw_final_output", "decoding"})


def test_sft_tokenizer_check_fits_4096(sft_cfg, tmp_path):
    transformers = pytest.importorskip("transformers")
    try:
        transformers.AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", local_files_only=True)
    except Exception as e:                                             # pragma: no cover - cache-dependent
        pytest.skip(f"8B tokenizer not cached: {e!r}")
    import validate_70b_sft as S
    _ensure_compiled(sft_cfg)
    out = tmp_path / "sft_qc_tok.json"
    assert S.main(["--config", sft_cfg["_cfg_path"], "--tokenizer-check", "--out", str(out)]) == 0
    res = json.load(open(out))
    tok_checks = {k: v for k, v in res["checks"].items() if "truncated at max_seq_length" in k}
    assert len(tok_checks) == 2 and all(v["status"] == "PASS" and v["detail"]["max"] <= 4096 for v in tok_checks.values())


def test_freeze_manifest_verifies(sft_cfg):
    import freeze_70b_sft as F
    from common import BUNDLE, frozen_manifest_path, frozen_sha256_path
    _ensure_compiled(sft_cfg)
    assert F.main(["--config", sft_cfg["_cfg_path"]]) == 0
    man = json.load(open(frozen_manifest_path(sft_cfg)))
    for k in ("prompt_template_sha256", "master_trace_schema", "sft_schema", "episode_bank_hash", "teacher", "master_traces", "sft",
              "teacher_code", "reused_frozen_code", "pre_job_d_frozen"):
        assert k in man
    assert man["teacher"]["model"] == sft_cfg["teacher_model"] and man["teacher"]["revision"] == sft_cfg["teacher_revision"]
    assert set(man["master_traces"]) == set(sft_cfg["splits"]) and set(man["sft"]) >= {"train", "val", "stats", "compile_summary"}
    assert man["episode_bank_hash"] == sft_cfg["expected_bank_manifest_sha256"]
    txt = frozen_sha256_path(sft_cfg)
    listed = {l.split("  ", 1)[1].strip() for l in open(txt)}
    assert any(p.endswith("teacher_70b/generate_70b_master_traces.py") for p in listed) and any(p.endswith("sft_format.py") for p in listed)
    r = subprocess.run(["sha256sum", "--quiet", "-c", txt], cwd=BUNDLE, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert F.main(["--config", sft_cfg["_cfg_path"]]) == 3            # refuses to overwrite


def test_compile_refuses_incomplete_or_malformed_traces(sft_cfg, prompts):
    import compile_70b_sft as C
    from common import trace_file
    from master_trace_schema import read_jsonl
    tr = read_jsonl(trace_file(sft_cfg, "train"))[0]
    assert C.compile_record(tr, prompts)["episode_id"] == tr["episode_id"]
    short = copy.deepcopy(tr)
    short["interactions"] = short["interactions"][:9]
    with pytest.raises(AssertionError, match="needs exactly 10"):
        C.compile_record(short, prompts)
    rep = copy.deepcopy(tr)
    rep["interactions"][3] = list(rep["interactions"][0])
    with pytest.raises(AssertionError, match="repeated question"):
        C.compile_record(rep, prompts)
    inv = copy.deepcopy(tr)
    inv["interactions"][2] = [None, None, None]
    with pytest.raises(AssertionError, match="invalid question"):
        C.compile_record(inv, prompts)
    fin = copy.deepcopy(tr)
    fin["final_parse_success"] = False
    fin["teacher_recommendation_idx"] = None
    with pytest.raises(AssertionError, match="malformed final"):
        C.compile_record(fin, prompts)
