"""The report / freeze / readiness CLIs run end-to-end on the small fixture set."""
import json
import os

from tests.conftest import SMALL_N


def test_reports_freeze_and_readiness_cli(small_sft, small_traces, small_bank, tmp_path):
    from freeze_pre_job_d import main as freeze_main
    from pre_job_d_report import main as report_main
    from report_master_traces import main as mt_report_main
    from report_sft_dataset import main as sft_report_main
    from validate_master_traces import DEFAULT_OFFICIAL
    from validate_master_traces import main as mt_qc_main
    from validate_sft_dataset import main as sft_qc_main
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    splits = ",".join(SMALL_N)
    assert mt_qc_main(["--traces-dir", small_traces, "--bank", small_bank, "--splits", splits]) == 0
    rc = mt_report_main(["--traces-dir", small_traces, "--bank", small_bank, "--splits", splits, "--no-ordering-gate"])
    assert rc == 0
    rep = json.load(open(os.path.join(small_traces, "reports", "master_trace_report.json")))
    assert set(rep["by_split"]) == set(SMALL_N) and os.path.exists(os.path.join(small_traces, "reports", "master_trace_report.md"))
    sug = json.load(open(os.path.join(small_traces, "reports", "inventory_sampling_suggestion.json")))
    assert sug["applied"] is False and sum(sug["train_rows_per_inventory"].values()) == SMALL_N["train"]
    assert sft_qc_main(["--sft-dir", small_sft, "--traces-dir", small_traces, "--bank", small_bank, "--splits", splits]) == 0
    assert sft_report_main(["--sft-dir", small_sft, "--splits", splits]) == 0
    assert os.path.exists(os.path.join(small_sft, "report.md"))
    frozen = tmp_path / "frozen"
    assert freeze_main(["--root", root, "--bank", small_bank, "--official", DEFAULT_OFFICIAL, "--traces-dir", small_traces,
                        "--sft-dir", small_sft, "--frozen-dir", str(frozen), "--version", "v1"]) == 0
    log = tmp_path / "pytest.log"
    log.write_text("51 passed in 1.0s\n")
    out = tmp_path / "report.md"
    rc = report_main(["--traces-dir", small_traces, "--sft-dir", small_sft, "--frozen-manifest",
                      str(frozen / "circuit_pre_job_d_v1_manifest.json"), "--pytest-log", str(log), "--out", str(out)])
    text = out.read_text()
    assert "Job-D-ready paths" in text and "prompt-template hash" in text
    # ordering check on 4 episodes is not meaningful; every other controlled check must PASS
    import re
    for k in ("official overlap = 0", "hidden-state leakage = 0", "future-turn leakage = 0",
              "trace-to-SFT fidelity", "same Episode Bank", "same theta multiset"):
        assert re.search(re.escape(k) + r":\s+PASS", text), k
    assert rc in (0, 1)
