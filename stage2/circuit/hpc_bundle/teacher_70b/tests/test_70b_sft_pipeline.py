"""Plan section 37 tests for the SFT compiler / QC / freeze on mock traces (CPU)."""
import copy
import json
import os

import pytest

from teacher_70b.tests.conftest import BUNDLE  # noqa: F401


@pytest.fixture(scope="module")
def mini_cfg(tmp_path_factory, cfg, bank, pinfo, raw_train):
    """A config whose traces_dir/sft_dir/frozen_dir point to a temp tree holding 6 mock train rows + 4 mock val rows."""
    from common import resolve
    from generate_70b_master_traces import EpisodeState, run_wave
    from master_trace_schema import load_raw_bank_split, write_jsonl_atomic
    from teacher_backends import MockTeacher
    root = tmp_path_factory.mktemp("t70")
    c = copy.deepcopy(cfg)
    c["traces_dir"], c["sft_dir"], c["frozen_dir"] = str(root / "traces"), str(root / "sft"), str(root / "frozen")
    c["_n"] = {"train": 6, "val": 4}
    mock = MockTeacher(policy="eig", final="map")
    for split, n in c["_n"].items():
        raw = load_raw_bank_split(resolve(c["bank"]), split)
        recs = run_wave(mock, pinfo["prompts"], pinfo, c, bank, [EpisodeState(i, raw[i], split) for i in range(n)], 0)
        write_jsonl_atomic(os.path.join(c["traces_dir"], split, f"{c['teacher_name']}.jsonl"), recs)
    return c


def _truncate_refs(mini_cfg, monkeypatch):
    """Point the reference (ELBO+EIG) loaders at the first N rows so counts line up with the mock traces."""
    import common
    from master_trace_schema import read_jsonl
    import validate_70b_master_traces as V
    import validate_70b_sft as S
    n = mini_cfg["_n"]

    def short_read(path):
        rows = read_jsonl(path)
        for split, k in n.items():
            if f"/{split}/" in path or path.endswith(f"/{split}.jsonl"):
                return rows[:k]
        return rows

    def short_bank(bank_dir, split):
        return read_jsonl(os.path.join(bank_dir, f"{split}.jsonl"))[: n[split]]
    monkeypatch.setattr(V, "read_jsonl", short_read)
    monkeypatch.setattr(V, "load_raw_bank_split", short_bank)
    monkeypatch.setattr(S, "read_jsonl", short_read)
    monkeypatch.setattr(S, "load_raw_bank_split", short_bank)


def test_70b_master_trace_qc_passes_on_mock(mini_cfg, monkeypatch, tmp_path):
    import yaml
    import validate_70b_master_traces as V
    _truncate_refs(mini_cfg, monkeypatch)
    cfg_path = tmp_path / "cfg.yaml"
    yaml.safe_dump({k: v for k, v in mini_cfg.items() if not k.startswith("_")}, open(cfg_path, "w"))
    out = tmp_path / "qc.json"
    assert V.main(["--config", str(cfg_path), "--out", str(out)]) == 0
    res = json.load(open(out))
    assert res["status"] == "PASS" and res["n_failed"] == 0


def test_70b_sft_train_val_ids_match_elbo(mini_cfg, monkeypatch, tmp_path):
    import yaml
    import compile_70b_sft as C
    from common import reference_sft_file
    from master_trace_schema import read_jsonl
    cfg_path = tmp_path / "cfg.yaml"
    yaml.safe_dump({k: v for k, v in mini_cfg.items() if not k.startswith("_")}, open(cfg_path, "w"))
    assert C.main(["--config", str(cfg_path), "--force"]) == 0
    for split, n in mini_cfg["_n"].items():
        rows = read_jsonl(os.path.join(mini_cfg["sft_dir"], mini_cfg["teacher_name"], f"{split}.jsonl"))
        ref = read_jsonl(reference_sft_file(mini_cfg, split))[:n]
        assert [r["episode_id"] for r in rows] == [r["episode_id"] for r in ref]
        assert all(len(r["messages"]) == 40 for r in rows)
        for r, x in zip(rows, ref):
            assert [m["role"] for m in r["messages"]] == [m["role"] for m in x["messages"]]
            assert r["messages"][0] == x["messages"][0] and r["messages"][1] == x["messages"][1] and r["messages"][-2] == x["messages"][-2]


def test_70b_sft_hidden_leakage_zero(mini_cfg, monkeypatch, tmp_path):
    import yaml
    import validate_70b_sft as S
    from common import resolve
    from master_trace_schema import load_raw_bank_split, read_jsonl
    from sft_format import visible_text
    _truncate_refs(mini_cfg, monkeypatch)
    cfg_path = tmp_path / "cfg.yaml"
    yaml.safe_dump({k: v for k, v in mini_cfg.items() if not k.startswith("_")}, open(cfg_path, "w"))
    out = tmp_path / "sft_qc.json"
    assert S.main(["--config", str(cfg_path), "--out", str(out)]) == 0
    assert json.load(open(out))["status"] == "PASS"
    for split, n in mini_cfg["_n"].items():
        raw = load_raw_bank_split(resolve(mini_cfg["bank"]), split)[:n]
        rows = read_jsonl(os.path.join(mini_cfg["sft_dir"], mini_cfg["teacher_name"], f"{split}.jsonl"))
        for r, x in zip(rows, raw):
            vis = visible_text(r["messages"])
            assert x["theta_star"] not in vis and all(c not in vis for c in x["circuits_hidden"])
            assert json.dumps(x["gate_allocation_hidden"]) not in vis
            keys = set(r) - {"messages"}
            assert not (keys & {"theta_star", "circuits_hidden", "truth_tables_hidden", "turns", "eig_regret"})


def test_70b_sft_prompt_hash_matches_elbo(mini_cfg):
    from common import reference_sft_file
    from master_trace_schema import read_jsonl
    from sft_format import load_prompts
    rows = read_jsonl(os.path.join(mini_cfg["sft_dir"], mini_cfg["teacher_name"], "train.jsonl"))
    ref = read_jsonl(reference_sft_file(mini_cfg, "train"))[:1]
    ph = load_prompts()["template_sha256"]
    assert {r["prompt_template_sha256"] for r in rows} == {ref[0]["prompt_template_sha256"]} == {ph}
    assert ph == mini_cfg["expected_prompt_template_sha256"]
    assert {r["schema_version"] for r in rows} == {ref[0]["schema_version"]} == {"circuit_sft_v1"}


def test_70b_freeze_manifest_verifies(mini_cfg, tmp_path, monkeypatch):
    import subprocess
    import sys
    import yaml
    import freeze_70b_sft as F
    from common import BUNDLE as B
    cfg_path = tmp_path / "cfg.yaml"
    yaml.safe_dump({k: v for k, v in mini_cfg.items() if not k.startswith("_")}, open(cfg_path, "w"))
    assert F.main(["--config", str(cfg_path)]) == 0
    man = json.load(open(os.path.join(mini_cfg["frozen_dir"], f"{mini_cfg['frozen_version']}_manifest.json")))
    for k in ("prompt_template_sha256", "master_trace_schema", "sft_schema", "episode_bank_hash", "teacher", "master_traces", "sft", "teacher_code"):
        assert k in man
    assert man["teacher"]["model"] == mini_cfg["teacher_model"] and man["teacher"]["revision"] == mini_cfg["teacher_revision"]
    txt = os.path.join(mini_cfg["frozen_dir"], f"{mini_cfg['frozen_version']}_sha256.txt")
    r = subprocess.run(["sha256sum", "--quiet", "-c", txt], cwd=B, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert F.main(["--config", str(cfg_path)]) == 3          # refuses to overwrite


def test_compile_refuses_incomplete_trajectory(mini_cfg, pinfo):
    import compile_70b_sft as C
    from master_trace_schema import read_jsonl
    from sft_format import load_prompts
    tr = read_jsonl(os.path.join(mini_cfg["traces_dir"], "train", f"{mini_cfg['teacher_name']}.jsonl"))[0]
    bad = copy.deepcopy(tr)
    bad["interactions"] = bad["interactions"][:17]
    with pytest.raises(AssertionError, match="distinct valid queries"):
        C.compile_record(bad, load_prompts(), 18)
    bad2 = copy.deepcopy(tr)
    bad2["final_parse_success"] = False
    with pytest.raises(AssertionError, match="malformed final guess"):
        C.compile_record(bad2, load_prompts(), 18)
