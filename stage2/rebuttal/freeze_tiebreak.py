#!/usr/bin/env python
"""Frozen hash list + manifest for the deterministic-tie-break dataset (circuit_sft_v1_tiebreak): the frozen v1 code/prompt
entries (verified unchanged) + the new master traces, SFT files, QC reports and the wrapper teacher_tiebreak.py.  Mirrors the
control-dataset precedent (circuit_sft_v2_control_uninfbelief); nothing frozen is modified."""
import datetime as dt, hashlib, json, os, sys
BUNDLE = "/path/to/REPO_ROOT/stage2/circuit/hpc_bundle"; os.chdir(BUNDLE)
V1_LIST = "data/circuit_decoding/frozen/circuit_pre_job_d_v1_sha256.txt"; V1_MAN = "data/circuit_decoding/frozen/circuit_pre_job_d_v1_manifest.json"
NEW_LIST = "data/circuit_decoding/frozen/circuit_pre_job_d_v1_tiebreak_sha256.txt"; NEW_MAN = "data/circuit_decoding/frozen/circuit_pre_job_d_v1_tiebreak_manifest.json"
TR = "data/circuit_decoding/master_traces_tiebreak"; SFT = "data/circuit_decoding/sft/circuit_sft_v1_tiebreak"

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()

lines = []
for line in open(V1_LIST):
    d, rel = line.split()
    if rel.startswith("data/circuit_decoding/master_traces/") or rel.startswith("data/circuit_decoding/sft/"):
        continue                                            # the old teachers' data are not inputs of this run
    assert sha(rel) == d, f"frozen v1 file changed on disk: {rel}"; lines.append((d, rel))
new_files = ["teacher_tiebreak.py", f"{TR}/train/exact_bayes_eig_lowidx.jsonl", f"{TR}/val/exact_bayes_eig_lowidx.jsonl", f"{TR}/reports/master_trace_qc.json",
             f"{SFT}/exact_bayes_eig_lowidx/train.jsonl", f"{SFT}/exact_bayes_eig_lowidx/val.jsonl", f"{SFT}/exact_bayes_eig_lowidx/stats.json", f"{SFT}/sft_qc.json", f"{SFT}/compile_summary.json"]
for rel in new_files:
    assert os.path.exists(rel), f"missing {rel}"; lines.append((sha(rel), rel))
lines += [(sha(V1_LIST), V1_LIST), (sha(V1_MAN), V1_MAN)]
with open(NEW_LIST, "w") as f:
    for d, rel in lines: f.write(f"{d}  {rel}\n")
man = json.load(open(V1_MAN))
man.update(version="circuit_pre_job_d_v1_tiebreak", created_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           derived_from={"manifest": V1_MAN, "manifest_sha256": sha(V1_MAN), "sha256_list": V1_LIST},
           change="Exact-Bayes+EIG teacher with lowest-index tie-breaking among EIG-optimal queries (teacher_tiebreak.py); everything else frozen v1",
           sft={"exact_bayes_eig_lowidx": {fn: sha(f"{SFT}/exact_bayes_eig_lowidx/{fn}") for fn in ("train.jsonl", "val.jsonl", "stats.json")}}, sha256_list=NEW_LIST)
json.dump(man, open(NEW_MAN, "w"), indent=1)
print(f"wrote {NEW_LIST} ({len(lines)} entries) + {NEW_MAN}; prompt_template_sha256={man.get('prompt_template_sha256', '')[:16]}")
