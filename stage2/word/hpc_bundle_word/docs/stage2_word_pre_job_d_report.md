# W-A readiness report (Stage-2 Word Guess pre-Job-D)

Generated 2026-09-14T18:34:24+00:00 on bcm-dgxa100-0002; wall 13.4 min; workers 16

| check | status |
|---|---|
| Stage-1 regression exact on all 400 official rows | PASS |
| Master-trace QC PASS | PASS |
| SFT QC PASS | PASS |
| Frozen v1 verifies | PASS |

bank: 4400 episodes, 110 vocabularies, rows sha256 d854a55e6289b316...; frozen files 47

Teacher quality on the bank (mean attempts / Success@3):
- elbo_eig: train 2.306 / 0.999, val 2.308 / 0.998, synthetic_test 2.305 / 1.000
- elbo_random: train 3.116 / 0.718, val 3.062 / 0.748, synthetic_test 3.197 / 0.718
- exact_eig: train 2.306 / 0.999, val 2.308 / 0.998, synthetic_test 2.305 / 1.000
- ELBO+EIG vs Exact Bayes+EIG identical guess sequences: 1.0000

**READY**
