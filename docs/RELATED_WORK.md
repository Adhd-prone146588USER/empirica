# Related work and what is actually new here

Review carried out in December 2026. "Read" means the
paper or page was opened for this review; "abstract" means only the abstract or search extract was
seen; "background" means general knowledge that was **not** re-checked against the source during
this review. Treat "background" entries as pointers, not citations.

## Verdict first

The proposed direction, *cost-aware, intervention-guided hypothesis discrimination*, is **not
novel as an idea**. Choosing tests by expected information about competing causes, weighed against
cost, dates back at least to decision-theoretic troubleshooting in the 1990s. Certifying that no
available experiment can help is also already published (LLM-IDEA, October 2026).

What we did not find is a system that does the following for *trained-model failures*:

1. builds the outcome model for each cause by installing that fault in a simulated twin of the
   user's own dataset, conditioned on reproducing the observed failure, and running the *same
   experiment code* there; and
2. uses the resulting joint distribution both to choose interventions under a budget and to state,
   when it stops, whether the cause is unidentifiable or merely unaffordable.

That is a narrow claim about a combination applied to a problem. A search that finds nothing is
weak evidence of absence, so it should be read as "we found no prior system", not "none exists".

| Component | Status | Closest prior work |
|---|---|---|
| Select tests by information per cost | Established | Breese & Heckerman; multi-fidelity active causal discovery |
| Simulation-based likelihoods for model discrimination | Established | Hainy et al. |
| Rejection-style matching of simulations to data | Established | Approximate Bayesian computation |
| Planning over affordable sets, then re-planning | Established | Open-loop feedback control; COPEx |
| Stop when joint information is exhausted | Follows from data processing; similar verdict published | LLM-IDEA |
| Slice search | Established; ours is a careful baseline | Slice Finder, SliceLine |
| Same experiment code on site and case-matched twins, for ML failure causes | **Not found elsewhere** | n/a |
| Benchmark with (near-)equivalent fault pairs, graded on declining to answer | **Not found for tabular ML failures**; the principle appears in LLM-IDEA's testbed | n/a |

## Monitoring and validation tools

| System | What it does | Relation to EMPIRICA |
|---|---|---|
| **Cleanlab** (background) | Finds likely label errors by confident learning on out-of-sample probabilities | Our `prune_suspect` experiment is a crude cousin. It presupposes label error as the cause; EMPIRICA asks whether that is the cause |
| **NannyML** (abstract) | Estimates performance without labels and links drift alerts to performance changes | Detects and associates; runs no interventions |
| **Evidently** (abstract) | Drift and quality reports; in one comparison it stood out for general drift detection | Upstream of us: could supply the alert |
| **Alibi Detect** (abstract) | Outlier, adversarial and drift detection; returns whether distributions differ | Upstream of us |
| **Deepchecks, Giskard** (background) | Suites of predefined checks and scans for weak segments | Overlap with discovery only |
| **SHAP, counterfactual explanations** (background) | Attribute a *prediction* to features, or find input changes that flip it | Explain the model's function, not why the training process yielded a bad one |

## Finding failure slices

- **Slice Finder** (abstract) searches interpretable slices and treats each as a hypothesis test
  with attention to false discoveries. EMPIRICA v0.1 was a simplified version of this.
- **AutoSlicer** (abstract) scales slice search to distributed settings. **SliceLine** (background)
  prunes the lattice with linear algebra. We are not competitive on scale, by design.
- **HiBug2 / DebugAgent** (abstract; arXiv 2501.16751, ICLR 2025, renamed between versions)
  generates attributes for vision data, enumerates error slices and repairs the model. Its loop is
  discover then repair; competing causes are not tested against each other.
- **GH-ESD** (abstract; arXiv 2512.24592): its "hypotheses" are about *where* errors are, not *why*.

## Explaining why performance changed

- **"Why did the model fail?"** (read; Zhang et al., ICML 2023) divides a performance change among
  shifted distributions by Shapley values, given a known causal graph. It is observational: it runs
  no interventions. As we read it, training-label corruption and genuine concept change would both
  appear as a change in P(Y|X). EMPIRICA's benchmark contains exactly that pair.
- **DISDE** (abstract; Cai, Namkoong & Yadlowsky) splits a drop into harder examples, changed
  Y|X, and unfamiliar examples. Same observational limit.
- **CausalShift** (abstract; 2026) routes from an attribution of covariate versus concept shift to
  an adaptation strategy. Closest in spirit to diagnosis-then-repair; two causes, no experiments.
- **A clinical human-in-the-loop framework** (abstract only; arXiv 2612.34935; the full text could
  not be fetched) pairs subgroup findings with human chart review and targeted fixes. It argues,
  as we do, that retraining on deployment data can hide the cause.
- **BugDoc and MLDebugger** (abstract) iteratively run pipeline configurations to find minimal
  failure-inducing settings. This is genuine experimentation on ML pipelines and the most important
  neighbour. It searches *configuration* space for a pass/fail outcome; it does not weigh
  mechanisms that leave the configuration unchanged, such as bad labels, or use noisy evidence.

## Choosing experiments

- **Decision-theoretic troubleshooting** (abstract; Breese & Heckerman 1996; Heckerman, Breese &
  Rommelse) sequences observations and repairs by expected cost, one step ahead. The conceptual
  ancestor of our planner.
- **Bayesian optimal design for model discrimination via classification** (abstract; Hainy et al.)
  simulates from candidate models and trains classifiers to avoid intractable likelihoods. Our
  `forest_on_twins` baseline is in this family.
- **Active causal discovery** (abstract; e.g. Tigas et al. 2022, 2023; Zhang et al., NeurIPS 2023,
  multi-fidelity) maximises information gain about a causal *graph*, including under costs and
  budgets. We discriminate a fixed list of mechanisms, a much smaller problem.
- **Designing Informative Actions** (read; arXiv 2611.00773) scores research actions by information
  per cost over candidate mechanisms with an assumed Gaussian outcome model. It does not execute
  the experiments and does not address model failure. Our outcome model is simulated, not assumed.

## Automated science

- **POPPER** (abstract; arXiv 2502.09858) has LLM agents design falsification tests and combines
  them as e-values with strict type-I error control. It tests one free-form hypothesis rather than
  discriminating several. Its error control is stronger than ours: our posteriors are only as good
  as the twins.
- **LLM-IDEA** (partly read; arXiv 2610.11253) returns a three-way verdict on a plateau: keep
  searching, better experiment of the same kind, or certified exhausted. Its symbolic certificate is
  a proof about continuous parameters; ours is a statistical bound under a simulated model of
  discrete mechanisms, hence weaker. It targets physical laws, not ML failures.
- **Label-noise identifiability** (abstract; Liu et al.) shows when noise rates cannot be recovered
  without extra information such as repeated labels. This is the theory behind our `no_audit`
  scenarios.

## What remains open

- No accepted benchmark exists for *causal* diagnosis of tabular model failures. Ours is a proposal
  and was mostly written by the author of the method it tests. In v1 one track was designed
  separately (see the protocol).
- We ran none of the systems above. Comparisons in the technical report are against reimplemented
  baselines and must not be read as results about those tools.

## Links

- Breese & Heckerman: <https://arxiv.org/abs/1302.3563>
- Hainy et al.: <https://arxiv.org/abs/1809.05301>
- Zhang et al., "Why did the model fail?": <https://arxiv.org/abs/2210.10769>
- DISDE: <https://arxiv.org/abs/2303.02011>
- CausalShift: <https://doi.org/10.3390/app16157604>
- HiBug2 / DebugAgent: <https://arxiv.org/abs/2501.16751>
- GH-ESD: <https://arxiv.org/abs/2512.24592>
- Slice Finder: <https://arxiv.org/abs/1807.06068>; AutoSlicer: <https://arxiv.org/abs/2212.09032>
- BugDoc: <https://arxiv.org/abs/2004.06530>; MLDebugger: <https://arxiv.org/abs/2002.04640>
- Differentiable multi-target causal design: <https://proceedings.mlr.press/v202/tigas23a/tigas23a.pdf>
- Designing Informative Actions: <https://arxiv.org/abs/2611.00773>
- COPEx is described as cited in <https://arxiv.org/abs/2609.32247>
- POPPER: <https://arxiv.org/abs/2502.09858>; LLM-IDEA: <https://arxiv.org/abs/2610.11253>
- Label-noise identifiability: <https://arxiv.org/abs/2202.02016>
- Drift-tool comparison (Evidently, NannyML, Alibi Detect): <https://arxiv.org/abs/2404.18673>
- Clinical framework: <https://arxiv.org/abs/2612.34935>
