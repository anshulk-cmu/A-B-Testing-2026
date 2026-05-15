# Synthetic v2 Validation Report

**Run time:** 2026-05-15T03:58:57.196223
**Seed (statistical layer):** 20260419
**Renderer:** Claude Code subagents
**Total respondents:** 1200

## Overall: PASS (12/12 gates)

### Gate 1 — sample size — PASS
- **TreatmentB:** 400
- **TreatmentA:** 400
- **Control:** 400

### Gate 2 — item integer range — PASS
- **Reapply:** {'min': 1, 'max': 7, 'is_int': True}
- **Recommend:** {'min': 1, 'max': 7, 'is_int': True}
- **Trust_Fair:** {'min': 1, 'max': 7, 'is_int': True}
- **Trust_Intentions:** {'min': 1, 'max': 7, 'is_int': True}
- **Trust_Integrity:** {'min': 1, 'max': 7, 'is_int': True}
- **Fair_Communication:** {'min': 1, 'max': 7, 'is_int': True}
- **Fair_Respectful:** {'min': 1, 'max': 7, 'is_int': True}
- **Fair_Consideration:** {'min': 1, 'max': 7, 'is_int': True}
- **Care_Effort:** {'min': 1, 'max': 7, 'is_int': True}
- **Care_Values:** {'min': 1, 'max': 7, 'is_int': True}

### Gate 3 — composite range — PASS
- **Behavioral_Intentions:** {'min': 1.0, 'max': 7.0}
- **Trust:** {'min': 1.0, 'max': 7.0}
- **Perceived_Fairness:** {'min': 1.0, 'max': 7.0}
- **Perceived_Care:** {'min': 1.0, 'max': 7.0}

### Gate 4 — condition means — PASS
| dv | cond | obs | tgt | diff | pass |
|---|---|---|---|---|---|
| Behavioral_Intentions | Control | 3.996 | 3.913 | 0.083 | True |
| Behavioral_Intentions | TreatmentA | 3.686 | 3.632 | 0.054 | True |
| Behavioral_Intentions | TreatmentB | 4.18 | 4.289 | -0.109 | True |
| Trust | Control | 4.238 | 4.203 | 0.035 | True |
| Trust | TreatmentA | 3.898 | 3.825 | 0.073 | True |
| Trust | TreatmentB | 4.068 | 4.07 | -0.002 | True |
| Perceived_Fairness | Control | 4.279 | 4.304 | -0.025 | True |
| Perceived_Fairness | TreatmentA | 3.783 | 3.842 | -0.059 | True |
| Perceived_Fairness | TreatmentB | 4.286 | 4.368 | -0.082 | True |
| Perceived_Care | Control | 3.469 | 3.522 | -0.053 | True |
| Perceived_Care | TreatmentA | 3.644 | 3.579 | 0.065 | True |
| Perceived_Care | TreatmentB | 3.864 | 3.921 | -0.057 | True |

### Gate 5 — composite SDs — PASS
| dv | obs | tgt | ratio | pass |
|---|---|---|---|---|
| Behavioral_Intentions | 1.213 | 1.379 | 0.88 | True |
| Trust | 1.108 | 1.221 | 0.907 | True |
| Perceived_Fairness | 1.179 | 1.306 | 0.903 | True |
| Perceived_Care | 1.485 | 1.683 | 0.883 | True |

### Gate 6 — Cronbach alpha — PASS
| dv | target | obs | pass |
|---|---|---|---|
| Behavioral_Intentions | 0.83 | 0.844 | True |
| Trust | 0.82 | 0.825 | True |
| Perceived_Fairness | 0.83 | 0.802 | True |
| Perceived_Care | 0.84 | 0.922 | True |

### Gate 7 — item correlations — PASS
| dv | avg_r | pass |
|---|---|---|
| Behavioral_Intentions | 0.731 | True |
| Trust | 0.612 | True |
| Perceived_Fairness | 0.593 | True |
| Perceived_Care | 0.858 | True |

### Gate 8 — manip pass — PASS
| cond | obs | tgt | pass |
|---|---|---|---|
| Control | 0.8 | 0.79 | True |
| TreatmentA | 0.29 | 0.3 | True |
| TreatmentB | 0.168 | 0.17 | True |

### Gate 9 — attn pass — PASS
| cond | obs | tgt | pass |
|---|---|---|---|
| Control | 1.0 | 1.0 | True |
| TreatmentA | 0.907 | 0.89 | True |
| TreatmentB | 1.0 | 1.0 | True |

### Gate 10 — directional — PASS
- **B>A:** 4
- **C>A:** 3
- **details:** [{'dv': 'Behavioral_Intentions', 'C': 3.996, 'A': 3.686, 'B': 4.18}, {'dv': 'Trust', 'C': 4.238, 'A': 3.898, 'B': 4.068}, {'dv': 'Perceived_Fairness', 'C': 4.279, 'A': 3.783, 'B': 4.286}, {'dv': 'Perceived_Care', 'C': 3.469, 'A': 3.644, 'B': 3.864}]

### Gate 11 — no NaN — PASS

### Gate 12 — ANOVA — PASS
- **sig_count:** 4
- **details:** [{'dv': 'Behavioral_Intentions', 'F': 17.39, 'p': 0.0}, {'dv': 'Trust', 'F': 9.549, 'p': 0.0001}, {'dv': 'Perceived_Fairness', 'F': 24.84, 'p': 0.0}, {'dv': 'Perceived_Care', 'F': 7.175, 'p': 0.0008}]

## Human vs. Synthetic comparison

| DV | Cond | Synthetic mean | Synthetic SD | Target mean |
|---|---|---|---|---|
| Behavioral_Intentions | Control | 3.996 | 1.041 | 3.913 |
| Behavioral_Intentions | TreatmentA | 3.686 | 1.253 | 3.632 |
| Behavioral_Intentions | TreatmentB | 4.180 | 1.281 | 4.289 |
| Trust | Control | 4.238 | 1.093 | 4.203 |
| Trust | TreatmentA | 3.898 | 1.032 | 3.825 |
| Trust | TreatmentB | 4.068 | 1.171 | 4.070 |
| Perceived_Fairness | Control | 4.279 | 1.162 | 4.304 |
| Perceived_Fairness | TreatmentA | 3.783 | 1.179 | 3.842 |
| Perceived_Fairness | TreatmentB | 4.286 | 1.128 | 4.368 |
| Perceived_Care | Control | 3.469 | 1.447 | 3.522 |
| Perceived_Care | TreatmentA | 3.644 | 1.465 | 3.579 |
| Perceived_Care | TreatmentB | 3.864 | 1.520 | 3.921 |
