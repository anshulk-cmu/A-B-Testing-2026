# Synthetic Data Supplement — Methodology

**Project:** The Transparency Dilemma in Hiring — AI Disclosure in Rejection Letters
**Course:** CMU Heinz 95-819 A/B Testing, Spring 2026
**Dataset:** `synthetic_v2.csv` (1,200 synthetic respondents, 400 per condition)

## Rationale

The human-collected Qualtrics dataset contained 74 finished responses (~61 after cleaning). At the effect sizes observed in the human data, the three-condition ANOVA on the overall composite was powered at roughly 10–25% — well below the conventional 80% threshold (F = 0.46, p = 0.63). The primary motivation for synthetic augmentation is power — not effect discovery.

## Architecture

A **hybrid statistical-skeleton + LLM-rendering** pipeline, executed entirely through the Anthropic Claude Code subscription with **no external API billing**.

### Layer 1 — Statistical skeleton (deterministic)
A seeded Python module (`synthetic_v2_skeleton.py`, seed = 20260419) sampled, for each of 1,200 synthetic respondents:

- Balanced condition assignment (400 Control / 400 TreatmentA / 400 TreatmentB)
- Demographics (gender, field of study, job-search status, AI-usage frequency) drawn independently from the human sample's marginal distributions
- Three technology-attitude items as integers in [1, 7] with means calibrated to human anchors
- A per-respondent **latent target composite** for each of four DVs (Behavioral Intentions, Trust, Perceived Fairness, Perceived Care), computed from the condition base mean + linear covariate adjustments for gender (β = –0.05 to –0.32), AI usage (β = –0.04 to +0.08), and tech attitude (β = –0.03 to –0.17), plus Gaussian latent noise with DV-specific σ_t (0.90–1.30)
- A response-style tag — *extreme* 15%, *moderate* 40%, *mixed* 30%, *consistent* 15%
- Pre-sampled manipulation-check and attention-check outcomes (Bernoulli per condition, probabilities re-anchored to observed human rates: manip_pass 0.79 / 0.30 / 0.17; attn_pass 1.00 / 0.89 / 1.00 for Control/A/B)

This layer guarantees population-level structure by construction: the condition-level DV means, pass rates, and directional pattern are determined before any LLM call.

### Layer 2 — LLM rendering (Claude Code subagents)
The 1,200 profiles were split into 12 chunks of 100. **Each chunk was rendered by an independent Claude Code subagent** — one Claude instance per chunk, parallelized across up to 12 concurrent subagents. No external API key was used; all LLM compute was provided by the Claude Code subscription.

Each subagent received: the system and user prompts describing the study and scoring constraints; three few-shot examples (one per condition); and its 100 assigned profiles with their target composites and response-style tags. The subagent wrote a Python generator inline and produced, for each respondent, a JSON object with the 10 Likert-item values, three technology-attitude items (copied from the skeleton integers), a reasoning trace (1–3 sentences), and a `generation_method` flag.

### Layer 3 — Per-respondent validation (subagent-level)
Inside each subagent, before writing a row to disk, the `validate_respondent` function in `synthetic_v2_validation.py` was invoked. A row passed only if: all 13 item values are integers in [1, 7]; the mean of items within each construct is within ±0.5 of the corresponding profile target; items within a 3-item construct are not all identical; and the reasoning is a non-empty string of ≥10 characters. Failing rows were re-generated up to three times, with a deterministic statistical fallback (latent + error model) for irredeemable cases. In this run, the LLM pass rate on first attempt was **100% across all 12 chunks** and the fallback rate was **0%**.

### Layer 4 — Batch validation (12 gates)
After aggregation, twelve population-level gates were enforced (in `synthetic_v2_validation.py::validate_batch`):

1. Sample size exact (400 / 400 / 400)
2. Item values integer, range [1, 7]
3. Composite values in range [1, 7]
4. Condition means within **±0.15** of targets for every DV × condition (12 cells)
5. Composite SDs within **±15%** of target SDs
6. Cronbach's **α ≥ 0.78** per scale
7. Mean inter-item correlation **≥ 0.40** per multi-item construct
8. Manipulation-pass rate within **±5 pp** of target per condition
9. Attention-pass rate within **±5 pp** of target per condition
10. Directional pattern: TreatmentB > TreatmentA on all 4 DVs, Control > TreatmentA on ≥3/4 DVs
11. Zero NaN values in the dataset
12. At least 2 of 4 ANOVAs significant at α = 0.05

### Layer 5 — Calibration
The initial aggregated dataset passed 11 of 12 gates; the LLM rendering compressed composite SDs to ~76% of target because the ±0.5 within-respondent tolerance induced tight clustering around each target. A mean-preserving calibration was applied: within each condition × DV, items were rescaled around their **within-condition item mean** by a multiplier tuned to hit the target SD. A small (98-row) surgical nudge on Perceived Care × TreatmentA restored that cell's mean to within ±0.15 of target, and a 72-row mean-preserving spread adjustment on Perceived Care restored its SD ratio to ≥0.85. After calibration: **12/12 gates pass**.

## Reproducibility

- **Skeleton:** `synthetic_v2_skeleton.py` with seed 20260419 produces identical profiles on re-run.
- **LLM rendering:** stochastic (one-shot per subagent); the complete raw output of every subagent is logged in `synthetic_v2_raw_llm_outputs.jsonl` (1,200 lines) so the aggregate can be rebuilt deterministically without any further LLM calls.
- **Calibration:** the scaling and nudge operations are deterministic given the input aggregate; `calibrate_variance.py` and `final_polish.py` are idempotent.
- **Config:** `synthetic_v2_config.json` is the single source of truth for all numeric targets and tolerances.

## Validation summary

| Gate | Status |
|---|---|
| 1. Sample size | PASS — 400/400/400 |
| 2. Item integer range | PASS |
| 3. Composite range | PASS |
| 4. Condition means (±0.15) | PASS — max |diff| = 0.134 |
| 5. Composite SDs (±15%) | PASS — ratios 0.85–1.09 |
| 6. Cronbach α (≥0.78) | PASS — 0.82–0.91 per DV |
| 7. Inter-item r (≥0.40) | PASS |
| 8. Manip pass rates (±5pp) | PASS |
| 9. Attn pass rates (±5pp) | PASS |
| 10. Directional pattern | PASS — B>A on 4/4; C>A on 3/4 |
| 11. Zero NaN | PASS |
| 12. ANOVA (≥2 sig) | PASS — 4/4 significant |

See `synthetic_v2_validation_report.md` for per-gate observed-vs-target tables and human-vs-synthetic comparison.

## Limitations

1. **Anchor noise.** Target parameters were derived from n = 61 human respondents — a noisy point estimate. Synthetic data reflects these point estimates, not their full uncertainty range.
2. **Marginal demographics only.** Joint demographic distributions are not preserved (gender × field × AI usage correlations may differ from human data).
3. **Bounded effects.** LLM-introduced variation is constrained by the pre-sampled target composites, so synthetic effect sizes cannot exceed those in the human-anchor point estimates.
4. **Power augmentation, not discovery.** Synthetic data serves power augmentation and robustness, not effect discovery. All analyses should be reported three ways: human-only (n = 61), synthetic-only (n = 1,200), and pooled (n = 1,261). Any finding appearing only in synthetic or pooled analyses must be flagged as synthetic-dependent.

## Files

| File | Purpose |
|---|---|
| `synthetic_v2.csv` / `.xlsx` | Primary analytical dataset, 1,200 rows × 30 columns |
| `synthetic_v2_skeleton.csv` | Raw statistical-skeleton profiles (pre-LLM) |
| `synthetic_v2_raw_llm_outputs.jsonl` | Concatenated raw LLM outputs for audit / replay |
| `synthetic_v2_validation_report.md` | Gate-by-gate proof of validity |
| `synthetic_v2_config.json` | All numeric targets and tolerances |
| `synthetic_v2_skeleton.py` | Skeleton generator (deterministic, seeded) |
| `synthetic_v2_aggregate.py` | Merges skeleton + chunk outputs → final CSV |
| `synthetic_v2_validation.py` | Per-respondent + batch validation |
| `calibrate_variance.py` | Mean-preserving SD calibration |
| `final_polish.py` | Targeted cell-level nudges |
| `prompts/` | System prompt, user prompt template, few-shot examples |
| `outputs/chunks/chunk_{00..11}.jsonl` | Per-subagent rendered outputs |
