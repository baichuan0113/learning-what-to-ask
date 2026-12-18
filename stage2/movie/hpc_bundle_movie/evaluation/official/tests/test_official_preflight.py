"""preflight_official1000.py: NOT READY with the reason while the students do not exist; fake students pass the adapter checks."""
import json
import os

from conftest import CONFIG_PATH, OFFICIAL
from helpers import write_test_config


def test_preflight_not_ready_without_adapters(tmp_path):
    """The real config with every student's output directory redirected to a non-existent location (the five
    students are trained by now, so the real directories exist and pass)."""
    import preflight_official1000 as P
    import yaml
    with open(CONFIG_PATH) as f:
        c = yaml.safe_load(f)
    for cond, s in c["students"].items():
        d = str(tmp_path / "missing" / os.path.basename(os.path.dirname(s["adapter"])))
        s.update({"adapter": os.path.join(d, "adapter_final"), "training_report": os.path.join(d, "training_report.md"),
                  "training_tokenizer": os.path.join(d, "tokenizer")})
    cfg_missing = tmp_path / "official1000_6cond_missing_students.yaml"
    with open(cfg_missing, "w") as f:
        yaml.safe_dump(c, f, sort_keys=False, allow_unicode=True)
    rep = tmp_path / "preflight.md"
    rc = P.main(["--config", str(cfg_missing), "--skip-pytest", "--report", str(rep)])
    txt = rep.read_text()
    R = json.load(open(tmp_path / "preflight.json"))
    assert rc == 1 and "NOT READY" in txt and "READY FOR SBATCH" not in txt
    for c in ("elbo_eig_student", "elbo_random_student", "elbo_unc_student", "particle_bayes_eig_student", "llama31_70b_student"):
        k = f"{c}: adapter present, LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct"
        assert R[k]["status"] == "FAIL" and "adapter missing" in R[k]["detail"], c
        assert R[f"{c}: training report COMPLETE + format smoke 8/8/8"]["status"] == "FAIL"
    for k in ("Official manifest resolves to exactly 1000 rows", "Official manifest file hash",
              "Prompt template hash (same evaluation prompt for every condition)", "Conditions = base + five students (base first)",
              "Base has no adapter", "Question budget = 10", "D1 user model (deterministic, no_preference_eps 0.0)",
              "One greedy decoding config for all conditions (question 48 / final 32, bf16, sdpa)",
              "Reference-posterior diagnostics config (200000 particles, seed 0, tau 0.1)",
              "Slurm script (batch, 6 x A100, 10 h, smoke x6 then full x6 one per GPU, compare + report, no sbatch inside)",
              "Slurm script symlinked from ~/paper_distilliation/scripts/", "Output directory unique"):
        assert R[k]["status"] == "PASS", (k, R[k])
    assert R["Pytest suite (evaluation/official/tests)"]["status"] == "SKIP"
    assert "Estimated wall time" in " ".join(R) and any(v["status"] == "PASS" and "1000 x 20 s" in v["detail"] for k, v in R.items() if k.startswith("Estimated"))


def test_preflight_with_fake_students(tmp_path, cfg, monkeypatch):
    import preflight_official1000 as P
    conds = cfg["conditions"]
    cfg_path, tcfg = write_test_config(cfg, str(tmp_path / "out"), str(tmp_path / "students"), conds,
                                       n_particles=cfg["diagnostics"]["n_particles"])   # the preflight requires the frozen 200k
    monkeypatch.setattr(P, "load_training_tokenizer", lambda path: P.load_tokenizer(cfg))       # fake tokenizer dirs
    rep = tmp_path / "pf.md"
    rc = P.main(["--config", cfg_path, "--skip-pytest", "--report", str(rep)])
    R = json.load(open(tmp_path / "pf.json"))
    for c in conds[1:]:
        assert R[f"{c}: adapter present, LoRA r=32 on meta-llama/Llama-3.1-8B-Instruct"]["status"] == "PASS"
        assert R[f"{c}: training report COMPLETE + format smoke 8/8/8"]["status"] == "PASS"
        assert R[f"{c}: adapter hash frozen (adapter_final_sha256.txt)"]["detail"].startswith("recorded now")
    assert R["Same tokenizer for every condition (base == every student's training tokenizer)"]["status"] == "PASS"
    assert R["Output directory unique"]["status"] == "PASS"
    frozen = R["Frozen v1 hash list (manifest, prompts, parser code, SFT datasets)"]
    assert rc == (0 if frozen["status"] == "PASS" else 1)                 # only the not-yet-frozen list can block
    rc2 = P.main(["--config", cfg_path, "--skip-pytest", "--report", str(rep)])
    R2 = json.load(open(tmp_path / "pf.json"))
    assert R2[f"{conds[1]}: adapter hash frozen (adapter_final_sha256.txt)"]["detail"].startswith("verified")
    ad = tcfg["students"]["elbo_eig_student"]["adapter"]
    with open(os.path.join(ad, "adapter_model.safetensors"), "ab") as f:
        f.write(b"x")
    P.main(["--config", cfg_path, "--skip-pytest", "--report", str(rep)])
    assert json.load(open(tmp_path / "pf.json"))["elbo_eig_student: adapter hash frozen (adapter_final_sha256.txt)"]["status"] == "FAIL"


def test_training_report_parser(tmp_path):
    import preflight_official1000 as P
    p = tmp_path / "training_report.md"
    p.write_text("format smoke-test    = PASS {'first_question': 8, 'mid_question': 8, 'final_recommendation': 8}\nTRAINING COMPLETE.\n")
    assert P.training_report_ok(str(p)) == (True, "format smoke-test = PASS 8/8/8")
    p.write_text("format smoke-test    = PASS {'first_question': 8, 'mid_question': 7, 'final_recommendation': 8}\nTRAINING COMPLETE.\n")
    assert P.training_report_ok(str(p))[0] is False
    p.write_text("format smoke-test    = PASS {'a': 8, 'b': 8, 'c': 8}\n")
    assert P.training_report_ok(str(p))[0] is False                       # no TRAINING COMPLETE
    assert P.training_report_ok(str(tmp_path / "missing.md"))[0] is False
