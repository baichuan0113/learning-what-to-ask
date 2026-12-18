# baselines_total.md — Unified baseline roster for both tasks

One list of baselines for the pre-training comparison round, covering:

- **REC** — movie recommendation / preference elicitation
  (`arianhosseini/mt_puzzles / movie_recommendation`: hidden linear utility over
  8 attributes, pairwise questions, ≤11 turns, normalized-rank metric;
  protocol details in [`evaluation/BASELINES.md`](evaluation/BASELINES.md)).
- **REASON** — hidden-rule discovery (Wason 2-4-6 closed-set, 34 rules,
  20 turns, exact id-match; protocol in [`reasoning/reasoning.tex`](reasoning/reasoning.tex)).

Both tasks run the *same* underlying loop — maintain a belief over a latent,
choose the most informative query, read the belief out — so a baseline is
listed once and tagged **REC**, **REASON**, or **BOTH**. Selection criterion:
methods *methodologically similar to ours* (Bayesian/amortized posterior +
decision-theoretic query selection) and *state-of-the-art in preference
optimization / active elicitation*; frontier-LLM agents are kept as the
published reference points each benchmark already defines.

Status legend: ✅ implemented in this repo · 🔧 runnable with small new code ·
🧩 needs a real adaptation · 📄 cite published numbers.

---

## 0. Already in the repo (the current roster)

| baseline | task | what it is | status |
|---|---|---|---|
| **GBS oracle** (`reasoning/competitors.py:GBSOracle`) | REASON | exact discrete Bayes + optimal balanced splits; the normative ceiling (Dasgupta 2004; Golovin & Krause 2011). Not portable to REC: the version space needs a *finite* hypothesis set and *noiseless* labels — REC has continuous θ and noisy answers. The REC analogue of "exact reference" is the closed-form Bayesian linear posterior below. | ✅ |
| **PABBO** (official code) | REC | amortized preferential BO — transformer neural process, meta-learned surrogate + acquisition (Zhang et al., ICLR 2025, arXiv:2503.00924). The head-to-head twin of our amortized encoder; already evaluated (`evaluation/result.md`, `pabbo_official.json`). In principle re-trainable for REASON's pointwise binary channel, but that means retraining their model on our simulator — tagged REC until someone wants that. | ✅ |
| Random query (both harnesses) | BOTH | the non-active floor every active policy must beat | ✅ |
| Logistic MAP · Mean-of-liked · prior-only | REC | point-estimate / cold floors (`evaluation/`, `test/`) | ✅ |
| Qwen3-8B/14B/32B sweep (baseline + Think-in-Opposites) | REASON | open-weight LLM agents, closed-set protocol (`results_llm.json`) | ✅ |
| GPT-4o · Claude 3.5 Sonnet · Gemini 2.5 Pro | REC | the mt_puzzles paper's own frontier-LLM numbers (Badola et al., arXiv:2508.10142) | 📄 |

## 1. Baselines that cover BOTH tasks

The most valuable additions — one implementation, two comparison columns.

| baseline | citation | why it matches our models | status |
|---|---|---|---|
| **PFN / TNP amortized posterior** | Müller et al., *Transformers Can Do Bayesian Inference* (ICLR 2022, arXiv:2112.10510); Nguyen & Grover, *Transformer Neural Processes* (ICML 2022) | the general recipe our `neural/` encoder instantiates: meta-train a transformer to emit the posterior in-context. Train one PFN on the REC simulator (pairwise) and one on the rule simulator (binary labels), plug into our EIG selector → isolates *our encoder architecture* vs the generic amortization recipe. | 🔧 |
| **BED-LLM** | Choudhury et al., arXiv:2508.21184 | sequential Bayesian experimental design *inside* an LLM: EIG computed from the LLM's own predictive distribution. Their two showcase settings — 20-questions and active preference inference — are near-isomorphic to REASON and REC. The strongest published "LLM + our acquisition criterion" competitor. | 🧩 (LLM adapter; open-weight backbone OK) |
| **UoT — Uncertainty of Thoughts** | Hu et al. 2024, arXiv:2402.03271 | LLM plans questions by simulating answers and maximizing information gain — a Monte-Carlo, in-context approximation of our `pointwise_eig`. Natively 20-questions-style (REASON); ports to REC by scoring candidate pairwise questions. | 🧩 |
| **BALD/BatchBALD acquisition on a fixed posterior** | Houlsby et al. 2011 (arXiv:1112.5745); Kirsch et al., NeurIPS 2019 | our own criterion under a different belief carrier (e.g., deep ensemble or Laplace posterior instead of our mean-field/amortized q). Ablates "is it the EIG policy or the posterior that wins?" on both channels. | 🔧 |
| **Frontier LLM agents (current generation)** | — | same in-context protocol both benchmarks already define; the "no explicit Bayesian machinery" reference. REC: re-run or cite mt_puzzles numbers; REASON: extend the Qwen3 sweep (QwQ-32B, 70B-class, API models pending in the tex). | 🔧/📄 |

## 2. Recommendation-only (preference optimization SOTA)

Condensed from [`evaluation/BASELINES.md`](evaluation/BASELINES.md) families B–D
— these all consume *pairwise preference* feedback, which REASON does not emit.

| baseline | citation | why it matters | status |
|---|---|---|---|
| **qEUBO** (PBO) | Astudillo et al., AISTATS 2023, arXiv:2303.15746 | the modern decision-theoretic PBO acquisition (expected utility of the best option, one-step Bayes-optimal); our EIG is the cheaper information-theoretic cousin. Together with Principled PBO this is the "**PBO**" entry of the current roster, upgraded to its strongest published forms. | 🔧 (GP surrogate + acquisition, pure tensor) |
| **Principled PBO** | Xu et al. 2024, arXiv:2402.05367 | PBO with likelihood-ratio confidence sets → regret *guarantees*; the rigorous UCB-style PBO reference | 🔧 |
| **PEBOL** | Austin et al., RecSys 2024, arXiv:2405.00981 | SOTA LLM-driven Bayesian preference elicitation (NLI beliefs + TS/UCB/entropy acquisition) — our recipe, text-native | 🧩 (needs NL templating of attributes) |
| **Neural Dueling Bandits** | Verma et al., ICLR 2025, arXiv:2407.17112 | UCB/TS from pairwise preferences with a *neural* utility — drops our linearity assumption; earns its keep on the misspecification ablation | 🔧 |
| **Active Preference Optimization (APO)** | Das et al. 2024, arXiv:2402.10500 | active-query RLHF under Bradley–Terry with O(1/√T) guarantees — the RLHF framing of our elicitation problem | 🔧 |
| **Bayesian linear posterior (exact/Laplace)** | Bishop 2006, ch. 3 | closed-form Gaussian posterior over θ — the REC counterpart of the GBS oracle: exact inference, no approximation, same feedback | 🔧 |
| *lineage (cite, don't run):* Chu & Ghahramani 2005 (GP preference learning); Viappiani & Boutilier 2010 (EVOI) | — | ancestors the rows above modernize | 📄 |

## 3. Reasoning-only

| baseline | citation | why it matters | status |
|---|---|---|---|
| **LLM hypotheses + probabilistic inference + info-theoretic experiments** | Piriyakulkij, Langenfeld, Le & Ellis, *Doing Experiments and Revising Rules with Natural Language and Probabilistic Reasoning*, **NeurIPS 2024**, arXiv:2402.06025 | the closest published system to ours: LLM-generated (fuzzy) rule hypotheses, sequential Monte-Carlo belief updates, experiments chosen by information-theoretic criteria — on Zendo-style active rule discovery, a sibling of Wason 2-4-6. Beats generate-and-revise LLM agents at recovering the true rule. The strongest modern REASON competitor; in closed-set form its SMC posterior replaces our q(θ). | 🧩 (LLM backbone + SMC; closed-set port is moderate) |
| **BoxingGym agents (Box's Apprentice)** | Gandhi et al., *BoxingGym*, arXiv:2501.01540 (**NeurIPS 2025**) | LLM scientist agents that design experiments and revise models in generative-probabilistic environments, evaluated with EIG-based metrics; found GPT-4o-class agents weak even *with* a statistical-model assistant — independent corroboration of our LLM-gap result. Run their agent loop on our rule environment, or cite. | 🧩/📄 |
| **Hypothesis Search** | Wang et al., *Hypothesis Search: Inductive Reasoning with Language Models*, **ICLR 2024**, arXiv:2309.05660 | LLM proposes candidate rules as natural-language hypotheses → programs, filtered by consistency with observations — the SOTA *proposer* baseline for the open-set variant (and the natural partner for our engine in training.md Direction 5) | 🧩 |
| **Soft-Bayes oracle (ε-likelihood)** | cf. Nowak, *Geometry of Generalized Binary Search*, IEEE T-IT 2011 | exact discrete posterior with flip-probability ε — the *correct* oracle for the noisy curriculum, where hard-elimination GBS breaks (0.706 vs our iterative 0.926 at ε=0.1). ~10 extra lines on `GBSOracle`. | 🔧 |
| **Positive-test-strategy floor** | Klayman & Ha 1987; operationalized for LLMs by Jhaveri et al., arXiv:2604.02485 | the confirmation-bias agent: always test triples the current guess predicts YES on. Anchors the I:C axis, mimics the measured LLM behavior — the "floor" the tex still defers | 🔧 |
| *lineage (cite, don't run):* query-by-committee (Seung et al., COLT 1992) · uncertainty sampling (Lewis & Gale 1994) | — | ancestors of the acquisition rules above; superseded as baselines by the EIG/BALD ablation in §1 | 📄 |

## Priority (what to run before training)

1. **Soft-Bayes oracle + positive-test floor** (REASON, 🔧, hours) — completes
   the normative scale top *and* bottom that `reasoning.tex` promises.
2. **qEUBO + Principled PBO** (REC, 🔧) — upgrades the "PBO" roster entry to its
   strongest published form; pure tensor, runs in the existing harness.
3. **PFN/TNP** (BOTH, 🔧) — the one new baseline that tests our *amortization*
   claim on both tasks at once; reuses the `neural/` training recipe.
4. **BED-LLM or UoT** (BOTH, 🧩) — the strongest LLM-side competitor; one gives
   the "LLM + principled acquisition" column both benchmarks currently lack.
5. **Piriyakulkij et al. (NeurIPS 2024)** (REASON, 🧩) — the strongest published
   active rule-discovery system; the head-to-head that makes the reasoning
   comparison current rather than LLM-only.
6. **Neural dueling bandits / APO** (REC, 🔧) — the acquisition-policy ablation.
7. **PEBOL + frontier API agents** (REC, 🧩/📄) — headline comparisons, API
   budget permitting.

## References

*Both-task rows:* Müller et al. 2022 (arXiv:2112.10510) · Nguyen & Grover 2022
(TNP, ICML) · BED-LLM (arXiv:2508.21184) · Hu et al. 2024 (UoT,
arXiv:2402.03271) · Houlsby et al. 2011 (arXiv:1112.5745) · Kirsch et al. 2019
(BatchBALD, NeurIPS).

*REC rows:* Zhang et al. 2025 (PABBO, ICLR, arXiv:2503.00924) · Astudillo et
al. 2023 (qEUBO, AISTATS, arXiv:2303.15746) · Xu et al. 2024 (arXiv:2402.05367)
· Austin et al. 2024 (PEBOL, RecSys, arXiv:2405.00981) · Verma et al. 2025
(ICLR, arXiv:2407.17112) · Das et al. 2024 (arXiv:2402.10500) · Badola et al.
2025 (mt_puzzles, arXiv:2508.10142) · Bishop 2006 · Chu & Ghahramani 2005 ·
Viappiani & Boutilier 2010.

*REASON rows:* Piriyakulkij, Langenfeld, Le & Ellis 2024 (NeurIPS,
arXiv:2402.06025) · Gandhi et al. 2025 (BoxingGym, arXiv:2501.01540) · Wang et
al. 2024 (Hypothesis Search, ICLR, arXiv:2309.05660) · Dasgupta 2004 (NeurIPS)
· Golovin & Krause 2011 (JAIR) · Nowak 2011 (IEEE T-IT) · Klayman & Ha 1987 ·
Jhaveri et al. (arXiv:2604.02485) · *lineage:* Seung et al. 1992 · Lewis &
Gale 1994.
