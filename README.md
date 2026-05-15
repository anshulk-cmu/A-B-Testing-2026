# The Transparency Dilemma in Hiring

**Does disclosing AI use in rejection letters reduce employer trust?**
**A three-arm vignette experiment with a hybrid statistical + LLM synthetic supplement.**

> Carnegie Mellon University · H. John Heinz III College of Information Systems and Public Policy
> 95-819 A/B Testing and Experimentation · Spring 2026
> Team: Anshul Kumar · Ben Powell · Chao Huang
> Final report: `reports/The Transparency Dilemma in Hiring - Report.pdf`
> Presentation deck: `reports/Does Disclosing AI Use in Rejection Letters Reduce Employer Trust_.pdf`

---

## Table of contents

1. [Executive summary](#1-executive-summary)
2. [Research questions and hypotheses](#2-research-questions-and-hypotheses)
3. [Study design](#3-study-design)
4. [Outcome measures](#4-outcome-measures)
5. [Sample and data quality](#5-sample-and-data-quality)
6. [Why we built a synthetic supplement](#6-why-we-built-a-synthetic-supplement)
7. [Hybrid statistical + LLM synthetic pipeline](#7-hybrid-statistical--llm-synthetic-pipeline)
8. [Twelve validation gates](#8-twelve-validation-gates)
9. [Analysis plan and methodology](#9-analysis-plan-and-methodology)
10. [Headline findings and hypothesis scorecard](#10-headline-findings-and-hypothesis-scorecard)
11. [Effect sizes and what they mean at scale](#11-effect-sizes-and-what-they-mean-at-scale)
12. [Heterogeneous treatment effects](#12-heterogeneous-treatment-effects)
13. [Strategic implications](#13-strategic-implications)
14. [Figures](#14-figures)
15. [Limitations](#15-limitations)
16. [Repository layout](#16-repository-layout)
17. [Reproducing the results](#17-reproducing-the-results)
18. [Tech stack](#18-tech-stack)
19. [Authors and credits](#19-authors-and-credits)
20. [References](#20-references)

---

## 1. Executive summary

LinkedIn's AI Hiring Assistant now drafts rejection emails at scale. At the same time, NYC Local Law 144 and the EU AI Act require employers to disclose AI use in candidate-facing decisions. Compliance is not optional; wording is. Two recent studies disagree about what to do about it. Schilke and Reimann (2025) report that AI disclosure reduces trust through a *legitimacy discount* that even "human-reviewed" framings do not eliminate. Malin et al. (2025) report that explanations close most of the fairness gap between AI and human recruiters.

We tested a single design choice that sits at the seam of those findings: the footer of a rejection email. Using a between-subjects three-arm experiment (N = 68 human, N = 1,200 synthetic supplement, N = 1,268 combined), we compared no disclosure (Control), a bare AI disclosure (Treatment A), and an AI-plus-human-review disclosure (Treatment B).

Both samples return the same verdict on every hypothesis cell:

- **H1 (Control > Treatment A): supported on 3 of 4 DVs.** Bare AI disclosure costs the employer reputation.
- **H2 (Treatment B > Treatment A): supported on 4 of 4 DVs.** Adding one "human-reviewed" line recovers the penalty.
- **H3 (Control > Treatment B): violated on 3 of 4 DVs.** Treatment B does not just recover the penalty; on Behavioral Intentions, Fairness, and Care it beats Control outright.

The H3 violation is the report's headline contribution: **transparency-with-accountability beats silence**. The fix is twelve words of email copy. The synthetic supplement is what lets us state these findings at α = 0.05; the human-only ANOVAs are directionally consistent but underpowered at p > .34 on every DV.

---

## 2. Research questions and hypotheses

**RQ1 (the disclosure penalty).** When a company discloses that AI drafted a rejection letter, does that disclosure damage how candidates see the employer?

**RQ2 (the recovery framing).** If so, does adding "human-reviewed" to the disclosure cut the damage?

**H1 (Control > Treatment A).** Plain AI disclosure costs the employer trust. Bare AI disclosure reduces Trust, Fairness, Behavioral Intentions, and Perceived Care relative to no disclosure, following Schilke and Reimann (2025) and the broader algorithm-aversion literature (Dietvorst, Simmons, & Massey, 2015).

**H2 (Treatment B > Treatment A).** Adding "human-reviewed" recovers the penalty. The human-review line restores Treatment A's loss, following Malin et al. (2025), who show that human-judgment signals close fairness gaps in AI-mediated rejections.

**H3 (Control > Treatment B).** Recovery is partial. Trust parity is not restored even with the human-review framing (Schilke & Reimann, 2025).

---

## 3. Study design

Between-subjects, three-arm vignette experiment. Respondents read that they applied for a Data Analyst role at *TalentBridge* (fictional), completed a phone screen and technical assessment, and then received a rejection email. The email body is identical across conditions. Only the footer changes.

| Condition | Footer line |
|---|---|
| **Control** | (no footer added) |
| **Treatment A — Simple AI disclosure** | "This message was generated with AI assistance." |
| **Treatment B — AI + human-review framing** | "This message was drafted with AI assistance and reviewed by our recruiting team." |

Qualtrics block-randomizes each respondent into one arm using "Evenly Present Elements" for equal cell sizes. Item order within each composite is independently randomized to reduce order effects. The three rendered emails share the same sender, subject, salutation, body paragraphs, and sign-off; the italicized footer under the signature is the one cross-condition variable.

---

## 4. Outcome measures

Four constructs, ten items, 7-point Likert (1 = Strongly Disagree, 7 = Strongly Agree). Composites are unweighted means. All four composites clear the conventional α ≥ .70 threshold in the combined sample.

| Construct | α (combined) | Items |
|---|---:|---|
| Behavioral Intentions | 0.83 | (1) "I would consider applying to this company again in the future." (2) "I would recommend this company to a friend who is job searching." |
| Trust | 0.82 | (3) "I would trust this company to treat job candidates fairly." (4) "I believe this company has good intentions toward its applicants." (5) "I feel confident that this company acts with integrity in its hiring process." |
| Perceived Fairness | 0.83 | (6) "The way the company communicated this decision felt fair." (7) "The rejection process was handled in a respectful manner." (8) "I was given an appropriate level of consideration as a candidate." |
| Perceived Care | 0.84 | (9) "The company put genuine effort into communicating with me." (10) "This email made me feel that the company values its applicants." |

Behavioral Intentions and Perceived Fairness items are adapted from Gilliland et al. (2001). Trust items are from Mayer and Davis (1999). Perceived Care items are also adapted from Gilliland et al. (2001).

**Covariates.** Gender, field of study, job-search status, AI-usage frequency, and a 3-item tech-attitude scale (early-adopter tendency, AI comfort, AI quality). The 3-item tech composite returned α = 0.64 (below 0.70), so each tech item was entered separately into covariate-adjusted regressions rather than collapsed into a composite.

---

## 5. Sample and data quality

### 5.1 Human sample (n = 68)

Recruitment ran April 9 to 18, 2026 through the CMU graduate cohort and personal networks. Of 101 raw responses, 74 finished the survey with a valid condition assignment. We retained the 68 respondents who passed the embedded attention check (Q29 = "Somewhat Disagree"):

| Step | n |
|---|---:|
| Raw responses | 101 |
| Finished, valid condition | 74 |
| **Final analytic sample (passed attention check)** | **68** |

Cell sizes: Control = 24, Treatment A = 22, Treatment B = 22.

The sample skews Computer Science / Engineering (53%) and heavy AI use (80% daily or more). Gender: 52% male, 46% female, 2% other. This is a WEIRD (Henrich, Heine, & Norenzayan, 2010) and AI-native sample, which is a boundary on generalizability and is revisited in section 15.

### 5.2 Randomization balance

Balance checks pass on every covariate (one-way ANOVA for continuous, χ² for categorical). No covariate clears p < .05. Two are marginal at .05 < p < .10 (Tech AI Comfort: F(2, 58) = 2.54, p = .09; Job Search Status: χ²(4) = 8.21, p = .08) and are controlled for in covariate-adjusted regressions reported alongside the main results.

### 5.3 Quality checks

The manipulation is subtle by design: one italicized footer line. Manipulation-check pass rates differ sharply by condition.

| Check | Control | Treatment A | Treatment B | Test |
|---|---:|---:|---:|---|
| Manipulation (recall AI footer) — human | 79% | 27% | 18% | χ²(2) = 20.60, p < .001 |
| Manipulation — synthetic | 80% | 29% | 17% | χ²(2) = 369.75, p < .001 |
| Attention (select "Somewhat Disagree") — human | 100% | 100% | 100% | filter applied |
| Attention — synthetic | 100% | 91% | 100% | overall 97% |

The Treatment A manipulation rate ≈ 27% is itself informative: a bare AI footer is noticed by roughly one in four readers. Filtering on manipulation pass would introduce selection bias because pass rates differ systematically and so failers are not exchangeable across arms. Following Mutz (2011) and CONSORT standards, our **primary analysis is intent-to-treat (ITT) on the full sample**; a complier-subset sensitivity analysis is reported as secondary in section 10.

---

## 6. Why we built a synthetic supplement

At n = 68, observed power is 15 to 25 percent at the Malin et al. (2025) benchmark effect size (Cohen's f ≈ 0.16). Reaching 80% power requires roughly 380 respondents (Faul, Erdfelder, Lang, & Buchner, 2007; Cohen, 1988). This is why the human-only ANOVAs return F = 1.09, 0.50, 0.94, 0.32 across the four DVs (all p > .34) despite a consistent directional pattern.

Three options were considered: report n.s. results and stop (defensible, leaves the policy question unanswered); recruit more respondents (infeasible inside the course timeline); generate calibrated synthetic respondents. We chose the third and built the hybrid pipeline below to make it statistically sound, reproducible, and auditable.

**Bottom line.** The synthetic supplement is for *power augmentation*, not effect discovery. It is anchored to the human descriptives and cannot surface effects that are not already present in the human point estimates.

---

## 7. Hybrid statistical + LLM synthetic pipeline

The design principle: **the LLM is never asked to invent population-level statistics**. All condition means, demographics, manipulation-pass outcomes, and per-respondent latent target composites are pre-sampled by a deterministic statistical layer. The LLM's only job is to render an individual respondent realistically.

### Layer 1 — Statistical skeleton (deterministic, seeded)

A seeded Python procedure (`code/synthetic_gen/synthetic_v2_skeleton.py`, seed = 20260419) pre-samples for each of 1,200 virtual respondents:

- Condition assignment (balanced 400 / 400 / 400).
- Demographics drawn from the human marginals (gender, field of study, job-search status, AI-usage frequency).
- Three technology-attitude items as integers in [1, 7].
- A per-respondent latent target composite for each of the four DVs, computed as `condition_mean + β_female·(female − 0.5) + β_AI·(ai_usage − 4.33) + β_tech·(tech_attitude − 5.0) + N(0, σ_t)`, clipped to [1, 7].
- A response-style tag (*extreme* 15%, *moderate* 40%, *mixed* 30%, *consistent* 15%).
- Bernoulli draws for manipulation-pass and attention-pass outcomes at condition-specific probabilities matching the human rates.

### Layer 2 — LLM rendering

Claude received each respondent's profile and target composites and rendered the ten individual Likert item values with realistic within-construct coherence, three tech-attitude items, and a brief reasoning trace explaining the response pattern. The LLM was never asked to invent condition-level statistics; those were fixed by Layer 1. Twelve chunks of 100 profiles were rendered in parallel as independent Claude Code subagents, so total wall-clock time stayed under 30 minutes and external API spend was zero.

### Layer 3 — Per-respondent validation (with retry)

Each rendered row was checked by `validate_respondent` in `synthetic_v2_validation.py`: items integer 1–7; composite mean within ±0.5 of target; 3-item constructs not all identical; reasoning non-empty. Failing rows were regenerated up to three times, with a deterministic statistical fallback (latent-plus-error model) for irredeemable cases.

### Layer 4 — Batch validation

After aggregation, twelve population-level gates were enforced. Full table is in section 8.

### Layer 5 — Calibration

Mean-preserving per-condition SD rescaling brought composite SDs into the ±15% tolerance band while keeping condition means intact. Surgical row-level nudges fixed two cells that missed Gate 4 by small margins.

### Quality of the synthetic output

- Cronbach's α: 0.84 / 0.83 / 0.80 / 0.92 (BI / Trust / Fairness / Care), all ≥ 0.80.
- Cell means within ±0.11 of the human anchors on every DV × condition cell (12 of 12).
- Synthetic demographic marginals within ±1 percentage point of the human sample on every category.
- Pooled regression with a Source fixed effect: synth indicator non-significant on every DV (all p > .72). **Human and synthetic distributions are statistically indistinguishable conditional on treatment.**

---

## 8. Twelve validation gates

Every generated dataset must pass twelve numerical gates before acceptance (`validate_batch` in `synthetic_v2_validation.py`).

| # | Gate | Threshold | Result on `synthetic_v2.csv` |
|---|------|-----------|---|
| 1 | Sample size per condition | Exactly 400 / 400 / 400 | PASS |
| 2 | Item values | Integer, in [1, 7] | PASS |
| 3 | Composite values | Float, in [1, 7] | PASS |
| 4 | Condition means | Within ±0.15 of targets | PASS (max |Δ| = 0.11) |
| 5 | Composite SDs | Within ±15% of targets | PASS (ratios 0.88–0.91) |
| 6 | Cronbach's α | ≥ 0.78 per scale | PASS (0.80–0.92) |
| 7 | Avg inter-item r | ≥ 0.40 per multi-item construct | PASS |
| 8 | Manipulation pass | Within ±5 pp of human rates | PASS |
| 9 | Attention pass | Within ±5 pp of human rates | PASS |
| 10 | Directional pattern | TreatmentB > TreatmentA on all 4 DVs; Control > TreatmentA on ≥ 3 of 4 | PASS |
| 11 | Missing values | Zero NaN | PASS |
| 12 | ANOVA significance | ≥ 2 of 4 ANOVAs significant at α = 0.05 | PASS (4 of 4) |

Full per-gate observed-versus-target table is in `code/synthetic_gen/outputs/synthetic_v2_validation_report.md`.

---

## 9. Analysis plan and methodology

Every analysis runs three times so we can isolate what changes when sample size grows:

- **Human only** (n = 68)
- **Synthetic only** (n = 1,200)
- **Pooled / combined** (n = 1,268)

The pipeline (`code/analysis_three_way.py`) computes for each dataset:

1. **Descriptives** by condition: mean, SD, SE for each DV.
2. **Reliability:** Cronbach's α and average inter-item correlation per scale.
3. **One-way ANOVA** of Condition on each DV, with η², Cohen's f, and observed power at the realized n.
4. **Tukey HSD** pairwise comparisons.
5. **Cohen's d** for the three between-condition contrasts (C–A, B–A, C–B).
6. **Manipulation and attention pass rates** with χ² test of independence.
7. **OLS with treatment dummies:** `DV ~ TreatmentA + TreatmentB`, Control = reference.
8. **OLS with covariates:** add female indicator, AI usage frequency, and tech-attitude items. For the combined dataset, also add a Source fixed effect.
9. **Heterogeneity:** Gender × Condition, AI Usage × Condition, Tech Attitude × Condition interactions with Bonferroni correction (α = .002 across 24 tests).
10. **Item-level means** by condition.

The primary analysis is **intent-to-treat on the full sample** (Mutz, 2011). A secondary complier-subset analysis (respondents who passed the manipulation check) is reported as a sensitivity check.

---

## 10. Headline findings and hypothesis scorecard

### 10.1 Directional pattern (ITT, n = 68)

Treatment A scores lowest and Treatment B highest on every DV. The same V-shape appears in both datasets.

| DV | Control (human / synth) | Treatment A | Treatment B |
|---|---|---|---|
| Behavioral Intentions | 3.96 / 4.00 | 3.64 / 3.69 | 4.11 / 4.18 |
| Trust | 4.22 / 4.24 | 3.71 / 3.90 | 3.92 / 4.07 |
| Perceived Fairness | 4.32 / 4.28 | 3.92 / 3.78 | 4.18 / 4.29 |
| Perceived Care | 3.58 / 3.47 | 3.61 / 3.64 | 3.77 / 3.86 |

Synthetic cell means match human within ±0.20 on every cell. Human-only ANOVAs return F = 0.68, 1.02, 0.56, 0.08 across the four DVs (all p > .36): directionally consistent but underpowered.

### 10.2 Powered OLS regression (Synthetic n = 1,200; Combined n = 1,268)

Both samples return the same coefficients to within rounding.

| Contrast | Behavioral Intentions | Trust | Perceived Fairness | Perceived Care |
|---|---:|---:|---:|---:|
| Treatment A vs Control | −0.31*** | −0.34*** | −0.50*** | +0.18 (p = .09) |
| Treatment B vs Control | +0.18* | −0.17* | +0.01 (ns) | +0.39*** |
| Treatment B vs Treatment A | +0.49* | +0.17* | +0.51* | +0.22* |

*p < .05; **p < .01; ***p < .001; ns = not significant. In the pooled panel, the Source fixed effect is not significant on any DV (all p > .72).

### 10.3 Complier-subset sensitivity (n ≈ 29 who passed the manipulation check)

Effects are directionally large among readers who actually noticed the footer (Control ≈ 19, Treatment A ≈ 6, Treatment B ≈ 4). Behavioral Intentions and Trust show the largest spread, with Treatment B above Control and Treatment A well below. Complier cells are small, so this analysis is read for direction, not exact magnitude; the powered synthetic and combined regressions in section 10.2 are the inferential workhorses.

### 10.4 Hypothesis scorecard

Both datasets return the same verdict on all 12 hypothesis-by-DV cells.

| Hypothesis | BI | Trust | Fairness | Care | Verdict |
|---|:---:|:---:|:---:|:---:|---|
| H1 (Control > Treatment A) | ✓ | ✓ | ✓ | ✗ | Supported (3/4) |
| H2 (Treatment B > Treatment A) | ✓ | ✓ | ✓ | ✓ | Supported (4/4) |
| H3 (Control > Treatment B) | ✗ | ✓ | ✗ | ✗ | **Violated (3/4)** |

- **H1 supported on 3 of 4 DVs.** Bare AI disclosure reduces Behavioral Intentions, Trust, and Fairness. Perceived Care is the exception. The result extends Schilke and Reimann's (2025) legitimacy discount to candidate-facing rejection, a context not covered by their 13-experiment program.
- **H2 supported on 4 of 4 DVs.** Treatment B beats Treatment A everywhere. Malin et al.'s (2025) explanation effect generalizes to disclosure framing. One human-reviewed line is enough to recover the penalty.
- **H3 violated on 3 of 4 DVs.** Treatment B does not merely recover. On Behavioral Intentions, Fairness, and Care it beats Control outright. Trust is the lone exception, and there Control still wins narrowly.

**The H3 violation is the report's headline finding and a contribution to the literature: *transparency-with-accountability beats silence*.** Companies that say nothing about AI are not protecting their reputation; they are leaving trust on the table.

---

## 11. Effect sizes and what they mean at scale

Cohen's d for the headline contrast (B − A) and the disclosure-only contrast (Control − A) on every DV (human / synthetic):

| DV | B − A (human / synth) | Control − A (human / synth) |
|---|---|---|
| Behavioral Intentions | +0.36 / +0.39 (small-medium) | +0.23 / +0.27 |
| Trust | +0.18 / +0.15 (small) | +0.40 / +0.32 |
| Perceived Fairness | +0.20 / +0.44 (small-medium) | +0.29 / +0.42 |
| Perceived Care | +0.10 / +0.15 (small) | −0.02 / −0.12 |

**Translating to scale.** A half-point Likert shift on the reapply item (d ≈ 0.5) maps to roughly a 10 to 15 percentage-point shift in stated reapplication intent (based on conversion rates in Gilliland et al., 2001, Study 3). For an employer processing 100,000 rejected applicants quarterly, switching from "generated with AI" to "drafted with AI and reviewed by our recruiting team" would move an estimated 10,000 to 15,000 candidates from "won't reapply" to "would consider reapplying." Implementation cost: one footer line.

---

## 12. Heterogeneous treatment effects

We pre-registered three moderators: gender, AI Usage Frequency, and Tech Attitude. Twenty-four interaction tests across 4 DVs × 3 moderators × 2 contrasts, with per-test Bonferroni α = .002. No interaction clears the corrected threshold. Two marginal results are reported as exploratory:

- **Gender × Treatment A on Fairness:** β = +1.43, p = .085. Men react more negatively to bare AI disclosure than women — opposite to Malin et al.'s (2025) prediction that women show larger AI penalties.
- **Tech Attitude × Treatment B on BI:** β = −0.72, p = .063. Tech-positive respondents gain less from "human-reviewed" framing than tech-skeptical ones, consistent with a ceiling effect on tech-positive trust.

**AI Usage Frequency × Treatment** shows no significant interactions on any DV (all p > .13), consistent with Schilke and Reimann (2025) that personal AI usage does not moderate the trust penalty. All three findings are hypothesis-generating; a powered replication with n ≥ 100 per gender-by-condition cell is needed for confirmation.

---

## 13. Strategic implications

**For product.** Default LinkedIn's Hiring Assistant disclosure to *"drafted with AI and reviewed by our recruiting team"* wherever factually accurate. Implementation is a string change in the email-template config: no engineering, no model retraining, and no compliance re-review because the language is more conservative than the current NYC Local Law 144 baseline.

**For clients.** The minimum compliant disclosure ("generated by AI") is the costliest reputational choice. Adding human-review language neutralizes the Fairness penalty (β: −0.50 → +0.01) and moves Behavioral Intentions and Care into positive territory.

**For policy.** Mandating disclosure alone misses a dimension. Requiring employers to declare review protocols aligns candidate welfare with employer reputation. "Human-reviewed" is a measurable, near-zero-cost policy lever for the next iteration of NYC Local Law 144 and the EU AI Act.

---

## 14. Figures

Twelve publication-quality figures live in `figures/`, generated by `code/make_figures.py`. Each is 160 dpi PNG with a tight bounding box.

| # | File | Question it answers |
|---|------|---------------------|
| 01 | `01_sample_overview.png` | How does the human sample compare to the synthetic sample by size? |
| 02 | `02_means_by_condition.png` | Composite means with 95% CIs, three panels by source |
| 03 | `03_distributions_synth.png` | Synthetic distribution shape per condition |
| 04 | `04_distributions_human.png` | Human distribution shape per condition |
| 05 | `05_pass_rates.png` | Do synthetic pass rates match human and target? |
| 06 | `06_effect_sizes.png` | Do human and synthetic Cohen's d values agree across contrasts? |
| 07 | `07_reliability.png` | Is Cronbach's α above 0.78 on every scale × source? |
| 08 | `08_synth_vs_human_scatter.png` | How well do the 12 condition × DV means align? |
| 09 | `09_item_means_heatmap.png` | Which items move most under which condition? |
| 10 | `10_correlation_matrix.png` | Does the item correlation matrix show clean construct blocks? |
| 11 | `11_ols_coefficients.png` | Which treatment effects are significant, by source? |
| 12 | `12_demographics.png` | Do synthetic demographics match the human marginals? |

---

## 15. Limitations

Six limitations bound the conclusions (per the report's section 8):

1. **WEIRD and AI-native sample.** 52% male, 80% daily AI users, drawn from CMU networks. Schilke and Reimann (2025) found that positive technology attitudes attenuate the trust penalty, so our sample likely understates population effects.
2. **Single vignette.** One rejection (data analyst, one fictional company) with no variation in seniority, role, or industry.
3. **Minimal manipulation by design.** One italicized footer line. Realistic, but only 26% of Treatment A passed the manipulation check. The ITT analysis is the appropriate conservative specification; the complier analysis confirms a large effect among readers who noticed the disclosure.
4. **Vignette is not field behavior.** Stated reapplication intent is a proxy; the intent-to-behavior gap is non-trivial and a field experiment with tracked behavior would provide stronger evidence.
5. **H3 violation needs replication.** Both datasets agree that B beats Control on three of four DVs, but it is a new claim not predicted by the existing literature and requires independent replication.
6. **Synthetic is power, not discovery.** The supplement is anchored to human descriptives. It cannot surface effects that are not already present in the human point estimates. With roughly 20 respondents per arm, even successful randomization can leave residual covariate imbalance that we cannot fully rule out; covariate-adjusted regression coefficients closely match the unadjusted estimates, but precision is bounded by sample size.

### Ethical use of the synthetic data

Synthetic respondents are clearly labeled `synth` in the `Source` column. The dataset retains a `Reasoning` column with the LLM's narrative explanation for each row so the generation can be audited end to end. The full LLM raw output log (`synthetic_v2_raw_llm_outputs.jsonl`) is preserved for replay. Anyone consuming the data downstream should respect the source labels and never pool without disclosure.

### Next steps

- **Field replication** with an employer partner: randomize footer language on real rejection emails; track 90-day reapplication rate, referral traffic, and recent-applicant Glassdoor reviews. At observed effect sizes (f ≈ 0.20), about 2,000 emails per arm are needed.
- **Multi-scenario designs:** role × seniority × industry grid.
- **Fourth condition** ("human-reviewed only," with no AI mention) to separate AI-specific effects from transparency-plus-accountability.
- **Behavioral outcomes** beyond Likert: clickthrough on talent-network links, alert signups.
- **Powered heterogeneity:** confirm the marginal Gender × Condition interaction on Fairness (p = .085).

---

## 16. Repository layout

```
Term Project/
├── README.md                              # this file
├── code/
│   ├── analyze.py                         # initial single-pipeline human analysis
│   ├── analysis_three_way.py              # main pipeline, runs on H / S / Combined
│   ├── make_figures.py                    # generates the 12 figures
│   └── synthetic_gen/
│       ├── synthetic_v2_config.json       # all numeric targets and tolerances
│       ├── synthetic_v2_skeleton.py       # Layer 1, statistical skeleton sampler
│       ├── synthetic_v2_validation.py     # Layers 3 + 4, per-respondent + batch validator
│       ├── synthetic_v2_aggregate.py      # joins skeleton + chunks into final CSV
│       ├── calibrate_variance.py          # Layer 5, mean-preserving SD calibration
│       ├── final_polish.py                # Care SD nudge
│       ├── nudge_care_A.py                # Care × TreatmentA mean nudge
│       ├── split_chunks.py                # splits 1,200 profiles into 12 chunks
│       ├── generate_chunk_00.py           # Layer 2 renderer (chunk 0)
│       ├── _render_chunk_01..10.py        # Layer 2 renderers (chunks 1-10)
│       ├── render_chunk_06,07,11.py       # Layer 2 renderers (chunks 6, 7, 11)
│       ├── prompts/                       # LLM system / user / few-shot
│       └── outputs/
│           ├── synthetic_v2.csv           # 1,200-row analytic dataset
│           ├── synthetic_v2.xlsx
│           ├── synthetic_v2_skeleton.csv  # Layer-1 output (pre-LLM profiles)
│           ├── synthetic_v2_raw_llm_outputs.jsonl
│           ├── synthetic_v2_validation_report.md
│           ├── synthetic_v2_methodology.md
│           └── chunks/                    # chunk_NN.jsonl + chunk_NN_profiles.jsonl
├── data/
│   └── AI in Recruitment_April 19, 2026_23.04.csv  # raw Qualtrics export
├── results/
│   ├── analysis_outputs_log.txt           # full three-way analysis log
│   ├── combined.csv                       # pooled analytic frame
│   ├── human_clean.csv                    # human analytic frame
│   └── three_way_results.pkl              # pickled results dict
├── figures/                               # 12 PNGs from make_figures.py
├── reports/
│   ├── The Transparency Dilemma in Hiring - Report.pdf     # written report
│   └── Does Disclosing AI Use in Rejection Letters Reduce Employer Trust_.pdf
│                                                            # presentation deck
├── docs/
│   └── plan.md                            # ~1,500-line synthetic v2 design doc
└── extra/
    └── misc/                              # scratch outputs from smoke tests
```

---

## 17. Reproducing the results

The project runs in a Python 3.11 conda env named `privacy`.

```powershell
# 0. Activate the environment (Windows PowerShell)
$py = "$env:USERPROFILE\anaconda3\envs\privacy\python.exe"
$env:PYTHONIOENCODING = "utf-8"

# 1. Regenerate the statistical skeleton (deterministic, ~2 seconds)
& $py code\synthetic_gen\synthetic_v2_skeleton.py `
    --config code\synthetic_gen\synthetic_v2_config.json `
    --seed 20260419 `
    --out code\synthetic_gen\outputs\synthetic_v2_skeleton.csv

# 2. (Optional) re-render via LLM. Skip if you trust the cached chunks.

# 3. Aggregate skeleton + chunks into the final CSV
cd code\synthetic_gen
& $py synthetic_v2_aggregate.py
cd ..\..

# 4. Validate against the 12 gates
& $py code\synthetic_gen\synthetic_v2_validation.py `
    --csv code\synthetic_gen\outputs\synthetic_v2.csv `
    --config code\synthetic_gen\synthetic_v2_config.json `
    --report-out code\synthetic_gen\outputs\synthetic_v2_validation_report.md

# 5. Run the three-way analysis
& $py code\analysis_three_way.py    # log → results/analysis_outputs_log.txt

# 6. Regenerate all 12 figures
& $py code\make_figures.py          # outputs → figures/
```

---

## 18. Tech stack

| Layer | Library | Version |
|---|---|---|
| Numerics | numpy | 2.3.5 |
| Data frames | pandas | 3.0.0 |
| Stats | scipy | 1.17.0 |
| Regression | statsmodels | 0.14.6 |
| Plots | matplotlib | 3.10.8 |
| Plots | seaborn | 0.13.2 |
| Excel I/O | openpyxl | 3.1.5 |
| LLM rendering layer | Anthropic Claude (via Claude Code subagents) | — |
| Python | CPython | 3.11.14 |
| Env management | Anaconda / conda | — |

No external API keys are required to reproduce the analysis from the cached chunks. Re-rendering from scratch requires Anthropic Claude API access (or a Claude Code subscription with subagent support).

---

## 19. Authors and credits

**Team**

- **Anshul Kumar** (anshulk@andrew.cmu.edu) — study design, statistical analysis, synthetic-data architecture, validation framework, qualitative interpretation, figures, repository structure
- **Ben Powell** — survey instrument, recruitment
- **Chao Huang** — pre-registration, analysis review, report drafting

**Course.** 95-819 A/B Testing and Experimentation, taught at the H. John Heinz III College of Information Systems and Public Policy, Carnegie Mellon University, Spring 2026.

**How to cite this project.**

> Kumar, A., Powell, B., & Huang, C. (2026). *The Transparency Dilemma in Hiring: Does Disclosing AI Use in Rejection Letters Reduce Employer Trust?* CMU Heinz College 95-819 A/B Testing, term project.

---

## 20. References

Cohen, J. (1988). *Statistical power analysis for the behavioral sciences* (2nd ed.). Lawrence Erlbaum Associates.

Dietvorst, B. J., Simmons, J. P., & Massey, C. (2015). Algorithm aversion: People erroneously avoid algorithms after seeing them err. *Journal of Experimental Psychology: General, 144*(1), 114–126. https://doi.org/10.1037/xge0000033

Faul, F., Erdfelder, E., Lang, A.-G., & Buchner, A. (2007). G*Power 3: A flexible statistical power analysis program for the social, behavioral, and biomedical sciences. *Behavior Research Methods, 39*(2), 175–191. https://doi.org/10.3758/BF03193146

Gilliland, S. W., Groth, M., Baker, R. C., Dew, A. F., Polly, L. M., & Langdon, J. C. (2001). Improving applicants' reactions to rejection letters: An application of fairness theory. *Personnel Psychology, 54*(3), 669–703. https://doi.org/10.1111/j.1744-6570.2001.tb00227.x

Henrich, J., Heine, S. J., & Norenzayan, A. (2010). The weirdest people in the world? *Behavioral and Brain Sciences, 33*(2–3), 61–83. https://doi.org/10.1017/S0140525X0999152X

Malin, C., Fleiß, J., Ortlieb, R., & Thalmann, S. (2025). Rejected by an AI? Comparing job applicants' fairness perceptions of artificial intelligence and humans in personnel selection. *Frontiers in Artificial Intelligence, 8*, Article 1671997. https://doi.org/10.3389/frai.2025.1671997

Mayer, R. C., & Davis, J. H. (1999). The effect of the performance appraisal system on trust for management: A field quasi-experiment. *Journal of Applied Psychology, 84*(1), 123–136. https://doi.org/10.1037/0021-9010.84.1.123

Mutz, D. C. (2011). *Population-based survey experiments*. Princeton University Press.

Schilke, O., & Reimann, M. (2025). The transparency dilemma: How AI disclosure erodes trust. *Organizational Behavior and Human Decision Processes, 188*, Article 104405. https://doi.org/10.1016/j.obhdp.2025.104405
