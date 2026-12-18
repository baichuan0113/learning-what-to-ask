# Baselines from the literature for the mt_puzzles comparison

Candidate models to benchmark **against our latent-preference engine** on
`arianhosseini/mt_puzzles / movie_recommendation`. Each entry notes what the
method is, the citation, **how it maps onto our benchmark** (which uses 8-dim
attribute vectors, not raw text), the data/metric it natively reports, whether
it needs an API/GPU or is pure tensor ops, and why it is a fair, strong
comparison. Models are grouped into five families, roughly from "most directly
comparable on this dataset" to "classic reference points."

Legend for **Cost**: 🟢 pure-tensor / CPU-cheap · 🟡 local LLM or GP, moderate ·
🔴 paid API per turn.

---

## The benchmark we hold fixed

`mt_puzzles / movie_recommendation` (Badola et al. 2025, arXiv:2508.10142):
**1000 users**, each with a hidden **linear** utility `u(d)=θ·φ(d)` over **8
interpretable attributes**; **20 seen** movies (query pool) and **40 unseen**
movies (eval pool). The dataset also ships movie **names** and **attribute
names**, so a model may be fed either the raw attribute vectors or
natural-language renderings.

**The paper's own protocol & metric** (this is what makes a clean head-to-head
possible): up to **11 turns** (10 interaction + 1 final pick), each interaction a
**binary preference question comparing two movies** with answer ∈ {Yes, No, No
Preference}; the model is scored by the **normalized rank of the final movie it
selects**. Our harness already computes this exact quantity (`rank_true_best`,
`regret`) alongside NDCG/Spearman — so we can report the paper's metric *and*
richer ranking metrics for every model.

---

## Family A — Frontier LLM agents (the published baseline on this exact task)

The most important comparison: the models the mt_puzzles paper itself ran. Beating
(or matching at far lower cost) these is the headline claim.

| model | cite | maps to mt_puzzles | native metric | cost |
|---|---|---|---|---|
| **GPT-4o** (in-context agent) | Badola et al. 2025 | given attribute names+scores or movie names; picks next pairwise question, ingests Yes/No/No-Pref, emits final pick/ranking | normalized rank of final movie | 🔴 |
| **Claude 3.5 Sonnet** (in-context agent) | Badola et al. 2025 | same protocol | same | 🔴 |
| **Gemini 2.5 Pro** (in-context agent) | Badola et al. 2025 | same protocol; **top performer** in the paper | same | 🔴 |
| Newer frontier (Claude Opus 4.x, GPT-5-class, Gemini 2.x) | — | same protocol, stronger reference | same | 🔴 |

- **Why fair:** identical dataset, identical 11-turn binary-preference protocol,
  identical "normalized rank of final movie" metric — the paper defines it. We
  can either re-run the agents through our adapter or cite the paper's published
  numbers directly (and re-run for the richer metrics).
- **What it stresses for us:** these are general-purpose reasoners with no
  decision-theoretic query policy. Our advantage should be **sample efficiency
  per turn** (principled EIG question selection) and **cost/latency** (our model
  is milliseconds and free per turn vs. a paid API call per turn).
- **Zero-shot LLM ranker variant** (Hou et al. 2024, *LLMs are Zero-Shot Rankers
  for Recommender Systems*, ECIR; He et al. 2023, *LLMs as Zero-Shot
  Conversational Recommenders*, CIKM): the same frontier models used as a *pure
  ranker* of the 40 unseen items from the elicited dialogue, isolating ranking
  ability from query selection. Useful as an upper-bound-on-ranking control.

## Family B — LLM + decision-theoretic preference elicitation (our closest cousin)

| model | cite | maps to mt_puzzles | native metric | cost |
|---|---|---|---|---|
| **PEBOL** | Austin, Korikov, Toroghi & Sanner 2024 (RecSys '24), arXiv:2405.00981 | needs item *descriptions*; mt_puzzles has none, so template attributes into NL ("high Pace, low Violence …") and embed, OR run on our text channel | MRR@10 (cold-start, 10 turns) | 🔴/🟡 |

- **What it is:** maintains **Bayesian beliefs** over item utilities via NLI
  entailment between user utterances and item descriptions, and selects queries
  with **Thompson Sampling / UCB / entropy reduction** — i.e. exactly our
  "Bayesian posterior + active acquisition" recipe, but LLM- and text-driven.
  Reported ~2× the MRR@10 of a monolithic GPT-3.5/Gemini-Pro baseline.
- **Why fair / important:** it is the state-of-the-art *decision-theoretic LLM
  elicitation* method and the most direct methodological competitor to our EIG
  policy. It validates that "active beats monolithic LLM," which our story also
  needs.
- **Caveat:** PEBOL operates over natural-language item descriptions; mt_puzzles
  is a pure 8-attribute space. A faithful comparison needs either (i) templating
  attributes → sentences (then PEBOL's NLI runs), or (ii) running PEBOL on our
  synthetic text channel. Flagged as an adaptation, not a drop-in.

## Family C — Modern Bayesian / decision-theoretic preference elicitation (non-LLM, our home turf)

State-of-the-art **preferential Bayesian optimization (PBO)** — the current name
for "find a user's preferred item from pairwise/choice feedback." These run
**natively** in the 8-dim linear-utility space (no API) and are the rigorous "did
the Bayesian machinery earn its keep?" comparisons. We lead with 2023–2025 work;
the classical ancestors are kept only as lineage.

| model | cite | what it is | cost |
|---|---|---|---|
| **PABBO** (amortized PBO) | Zhang, Huang, Kaski & Martinelli 2025 (**ICLR**), arXiv:2503.00924 | transformer **neural process** that meta-learns surrogate **and** acquisition; **single forward pass**, orders-of-magnitude speedup over GP-PBO — the **direct head-to-head for our amortized `neural/` model** | 🟡 |
| **qEUBO** | Astudillo, Lin, Bakshy & Frazier 2023 (**AISTATS**), arXiv:2303.15746 | decision-theoretic acquisition (expected utility of best option); **one-step Bayes-optimal**, the modern successor to Viappiani–Boutilier EVOI that our EIG approximates | 🟡 |
| **Principled PBO** | Xu, Jiang, González & Lawrence 2024, arXiv:2402.05367 | PBO with a likelihood-ratio confidence set → **regret guarantees**; rigorous modern UCB-style PBO | 🟡 |
| **Bayesian linear-utility posterior** (exact / Laplace) | Bishop 2006, ch. 3 | closed-form Gaussian posterior over θ — the "exact" version of what our variational `q(θ)` approximates | 🟢 |
| **Logistic MAP**, **mean-of-liked** *(already in `test/`)* | — | point-estimate floors on the same feedback stream | 🟢 |
| *lineage (older):* GP preference learning (Chu & Ghahramani 2005); EVOI choice queries (Viappiani & Boutilier 2010); adaptive utility elicitation (Chajewska, Koller & Parr 2000) | — | the foundations the three rows above modernize; cite, don't necessarily run | — |

- **Why fair:** identical Bradley–Terry / Plackett–Luce likelihood and identical
  feedback stream — these isolate **inference + query quality** from data
  quality. `test/results.md` already found logistic MAP slightly out-ranks our
  posterior *mean*, so these keep us honest: our win must come from active
  querying, calibration, and speed, not point accuracy.
- **The two that matter most:** **PABBO** is the current amortized competitor to
  our `neural/` model (same paradigm: amortized, transformer, one forward pass) —
  the cleanest modern comparison. **qEUBO** is the up-to-date decision-theoretic
  acquisition our EIG is a cheaper approximation of; EIG ≈ qEUBO at lower compute
  is a clean, citable result.

## Family D — Neural bandits & active preference learning (dueling / RLHF)

The modern sequential-decision references. These stress our **query policy** (the
§8 active selection) — the part that drives sample efficiency — and the
preference/dueling variants match our exact feedback type. Several are framed as
**active RLHF**, which is precisely our problem (query-efficient elicitation of a
latent preference). Again, recent first; linear ancestors as lineage.

| model | cite | what it is | cost |
|---|---|---|---|
| **Neural Dueling Bandits** | Verma, Dai, Lin, Jaillet & Low 2025 (**ICLR**), arXiv:2407.17112 | UCB/TS dueling bandit with a **neural** (nonlinear) reward from pairwise preference feedback — directly our channel, without the linearity assumption | 🟡 |
| **Active Neural Contextual Dueling Bandits** | Mehta, Das et al. 2025, arXiv:2504.12016 | **active** pairwise-query selection for human-preference collection (AE-Borda / AE-DB); on-topic for "which comparison to ask next" | 🟡 |
| **Active Preference Optimization (APO)** | Das, Jain & Pacchiano 2024, arXiv:2402.10500 | **active-query RLHF** under Bradley–Terry; queries the most informative pairs, O(1/√T) suboptimality — the RLHF framing of our linear-utility elicitation | 🟢 |
| **NeuralUCB / NeuralTS** | Zhou, Li & Gu 2020 (ICML); Zhang, Yu, Wang & Gu 2021 (ICLR) | neural contextual bandits (UCB / Thompson) — modern nonlinear replacements for LinUCB/LinTS | 🟡 |
| **BatchBALD** + epistemic uncertainty | Kirsch, van Amersfoort & Gal 2019 (NeurIPS); Osband et al. 2023 (epistemic neural nets, NeurIPS) | modern information-theoretic acquisition — the current form of the BALD criterion our EIG implements | 🟢 |
| **Uniform-random query** *(already in `test/`)* | — | the non-active floor every active method must beat | 🟢 |
| *lineage (older):* LinUCB (Li et al. 2010), LinTS (Agrawal & Goyal 2013), BALD (Houlsby et al. 2011) | — | the linear/origin versions the rows above update | — |

- **Why fair:** same feedback channels — the dueling/preference variants ingest
  exactly our pairwise picks. This is the cleanest acquisition ablation: random <
  NeuralUCB/TS ≤ active-dueling/APO ≈ our EIG in turns-to-target.
- **Note on linear vs. neural:** mt_puzzles utility is *linear*, so on the clean
  task a well-specified linear model can match these heavier neural baselines —
  that itself is a result (we get nonlinear-grade performance without the cost).
  The neural baselines earn their keep on the **misspecification ablation**, where
  nonlinearity could help; we report both regimes.

## Family E — Estimator floors (already implemented)

`prior-only` (cold floor), `mean-of-liked`, and `logistic MAP` already live in
[`test/run_experiment.py`](../test/run_experiment.py). They anchor the bottom of
every plot and require zero new code.

---

## Feasibility summary

| family | new code | external dependency | runs on attribute space directly? |
|---|---|---|---|
| A — frontier LLM agents | LLM adapter (prompt + parser) | paid API keys 🔴 | yes (feed attributes or names) |
| B — PEBOL | port + NL templating | API / NLI model 🟡🔴 | no — needs text adaptation |
| C — modern PBO (qEUBO, Principled PBO) | GP surrogate + acquisition, pure-tensor | none 🟢 | yes |
| C — PABBO (amortized) | train transformer on our simulator (reuse `neural/` recipe) | none, but a training run 🟡 | yes |
| D — APO / random / BatchBALD | small, pure-tensor | none 🟢 | yes |
| D — neural/dueling bandits | small NN per step | none 🟡 | yes |
| E — floors | done | none 🟢 | yes |

**Recommended order** (cheapest, most defensible first): E (done) → D (APO +
random + neural-dueling) → C (qEUBO / Principled PBO, then PABBO as the amortized
head-to-head) → A (frontier LLMs) → B (PEBOL). The non-amortized C/D baselines run
inside our existing harness with no API; PABBO reuses our `neural/` training
recipe; family A is the headline but needs API budget; B is the most involved
adaptation and is optional/stretch.

---

## References

- Badola, Simon, Hosseini, McCarthy, Munkhdalai, Goyal, Kočiský, Upadhyay, Fatemi & Kazemi (2025). *Multi-Turn Puzzles: Evaluating Interactive Reasoning and Strategic Dialogue in LLMs.* arXiv:2508.10142. (the benchmark; frontier-LLM baselines; "normalized rank of final movie" metric)
- Austin, Korikov, Toroghi & Sanner (2024). *Bayesian Optimization with LLM-Based Acquisition Functions for Natural Language Preference Elicitation (PEBOL).* RecSys 2024. arXiv:2405.00981.
- Hou, Zhang, Lin, Lu, Xie, McAuley & Zhao (2024). *Large Language Models are Zero-Shot Rankers for Recommender Systems.* ECIR 2024. arXiv:2305.08845.
- He, Xie, Jin, Ma, Lin, Ma, Sanner et al. (2023). *Large Language Models as Zero-Shot Conversational Recommenders.* CIKM 2023. arXiv:2308.10053.

*Modern PBO (Family C):*
- Zhang, Huang, Kaski & Martinelli (2025). *PABBO: Preferential Amortized Black-Box Optimization.* ICLR 2025. arXiv:2503.00924.
- Astudillo, Lin, Bakshy & Frazier (2023). *qEUBO: A Decision-Theoretic Acquisition Function for Preferential Bayesian Optimization.* AISTATS 2023. arXiv:2303.15746.
- Xu, Jiang, González & Lawrence (2024). *Principled Preferential Bayesian Optimization.* arXiv:2402.05367.
- Bishop (2006). *Pattern Recognition and Machine Learning*, ch. 3 (Bayesian linear regression).

*Neural bandits & active preference learning (Family D):*
- Verma, Dai, Lin, Jaillet & Low (2025). *Neural Dueling Bandits: Preference-Based Optimization with Human Feedback.* ICLR 2025. arXiv:2407.17112.
- Mehta, Das et al. (2025). *Active Human Feedback Collection via Neural Contextual Dueling Bandits.* arXiv:2504.12016.
- Das, Jain & Pacchiano (2024). *Active Preference Optimization for Sample-Efficient RLHF.* arXiv:2402.10500.
- Zhou, Li & Gu (2020). *Neural Contextual Bandits with UCB-Based Exploration (NeuralUCB).* ICML 2020.
- Zhang, Yu, Wang & Gu (2021). *Neural Thompson Sampling (NeuralTS).* ICLR 2021.
- Kirsch, van Amersfoort & Gal (2019). *BatchBALD: Efficient and Diverse Batch Acquisition for Deep Bayesian Active Learning.* NeurIPS 2019.
- Osband et al. (2023). *Epistemic Neural Networks.* NeurIPS 2023.

*Foundations / lineage:*
- Viappiani & Boutilier (2010). *Optimal Bayesian Recommendation Sets and Myopically Optimal Choice Query Sets.* NeurIPS 2010.
- Chajewska, Koller & Parr (2000). *Making Rational Decisions Using Adaptive Utility Elicitation.* AAAI 2000.
- Chu & Ghahramani (2005). *Preference Learning with Gaussian Processes.* ICML 2005.
- Li, Chu, Langford & Schapire (2010). *LinUCB.* WWW 2010. · Agrawal & Goyal (2013). *Linear Thompson Sampling.* ICML 2013. · Houlsby et al. (2011). *BALD.* arXiv:1112.5745.
- Bradley & Terry (1952); Luce (1959); Plackett (1975) — pairwise/listwise choice models (shared with [`neural/PLAN.md`](../neural/PLAN.md)).
