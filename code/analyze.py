"""Analysis of AI in Recruitment A/B test data."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "AI in Recruitment_April 19, 2026_23.04.csv"

# Qualtrics exports 3 header rows. Row 0 = var names, Row 1 = question text, Row 2 = ImportIds.
df = pd.read_csv(CSV, skiprows=[1, 2])

print("=" * 70)
print("DATASET OVERVIEW")
print("=" * 70)
print(f"Total rows (incl. partials): {len(df)}")
print(f"Finished = True:             {(df['Finished'] == True).sum()}")
print(f"Progress = 100:              {(df['Progress'] == 100).sum()}")

# Keep only finished responses with a known condition
df_f = df[(df['Finished'] == True) & (df['Condition'].isin(['Control', 'TreatmentA', 'TreatmentB']))].copy()
print(f"Finished + valid condition:  {len(df_f)}")

print("\nCondition assignment (all rows):")
print(df['Condition'].value_counts(dropna=False))

print("\nCondition assignment (finished only):")
print(df_f['Condition'].value_counts())

# --- Manipulation check ---
print("\n" + "=" * 70)
print("MANIPULATION CHECK")
print("=" * 70)
print("\nQ44 (what email did you see?) by Condition:")
ct = pd.crosstab(df_f['Condition'], df_f['Q44'])
print(ct)

print("\nmanip_pass by Condition:")
mp = df_f.groupby('Condition')['manip_pass'].agg(['sum', 'count', 'mean'])
mp.columns = ['passed', 'n', 'pass_rate']
print(mp.round(3))

# Attention check: Q29 should be "Somewhat Disagree"
print("\nAttention check (Q29 = 'Somewhat Disagree'):")
print(f"  Passed: {(df_f['Q29'] == 'Somewhat Disagree').sum()}/{len(df_f)}")

# --- Build trust & fairness composite scores ---
likert_map = {
    'Strongly Disagree': 1, 'Disagree': 2, 'Somewhat disagree': 3,
    'Neutral': 4,
    'Somewhat agree': 5, 'Agree': 6, 'Strongly agree': 7,
    # Capitalization variants seen in file:
    'Somewhat Disagree': 3, 'Somewhat Agree': 5, 'Strongly Agree': 7,
}

q_items = ['Q43_1', 'Q43_2', 'Q43_3', 'Q43_4', 'Q43_5',
           'Q43_6', 'Q43_7', 'Q43_8', 'Q43_9', 'Q43_10']
for q in q_items:
    df_f[q + '_n'] = df_f[q].map(likert_map)

# Per literature on applicant reactions, split into sub-scales:
#  Intent / advocacy: Q43_1, Q43_2
#  Trust:             Q43_3, Q43_4, Q43_5
#  Procedural fairness & respect: Q43_6, Q43_7, Q43_8, Q43_9, Q43_10
df_f['intent']   = df_f[['Q43_1_n', 'Q43_2_n']].mean(axis=1)
df_f['trust']    = df_f[['Q43_3_n', 'Q43_4_n', 'Q43_5_n']].mean(axis=1)
df_f['fairness'] = df_f[['Q43_6_n', 'Q43_7_n', 'Q43_8_n', 'Q43_9_n', 'Q43_10_n']].mean(axis=1)
df_f['overall']  = df_f[[q + '_n' for q in q_items]].mean(axis=1)

print("\n" + "=" * 70)
print("OUTCOME MEANS BY CONDITION (1=Strongly Disagree … 7=Strongly Agree)")
print("=" * 70)
summary = df_f.groupby('Condition')[['intent', 'trust', 'fairness', 'overall']].agg(['mean', 'std', 'count'])
print(summary.round(2))

# --- Pairwise comparisons (Welch t-tests) on overall score ---
print("\n" + "=" * 70)
print("WELCH t-TESTS ON OVERALL COMPOSITE")
print("=" * 70)
conds = ['Control', 'TreatmentA', 'TreatmentB']
for a, b in [('Control', 'TreatmentA'), ('Control', 'TreatmentB'), ('TreatmentA', 'TreatmentB')]:
    x = df_f.loc[df_f['Condition'] == a, 'overall'].dropna()
    y = df_f.loc[df_f['Condition'] == b, 'overall'].dropna()
    t, p = stats.ttest_ind(x, y, equal_var=False)
    d = (x.mean() - y.mean()) / np.sqrt(((x.std() ** 2) + (y.std() ** 2)) / 2)
    print(f"  {a:10s} (M={x.mean():.2f}, n={len(x)})  vs  {b:10s} (M={y.mean():.2f}, n={len(y)})"
          f"   t={t:.2f}, p={p:.3f}, d={d:.2f}")

# --- One-way ANOVA on each sub-scale ---
print("\n" + "=" * 70)
print("ONE-WAY ANOVA (Condition -> outcome)")
print("=" * 70)
for dv in ['intent', 'trust', 'fairness', 'overall']:
    groups = [df_f.loc[df_f['Condition'] == c, dv].dropna() for c in conds]
    F, p = stats.f_oneway(*groups)
    print(f"  {dv:10s}: F={F:.2f}, p={p:.3f}")

# --- Effect of dropping manipulation-check failures ---
print("\n" + "=" * 70)
print("SENSITIVITY: only respondents who passed manipulation check")
print("=" * 70)
df_pass = df_f[df_f['manip_pass'] == 1]
print(f"n = {len(df_pass)}  (Control={sum(df_pass.Condition=='Control')}, "
      f"A={sum(df_pass.Condition=='TreatmentA')}, B={sum(df_pass.Condition=='TreatmentB')})")
print(df_pass.groupby('Condition')[['intent', 'trust', 'fairness', 'overall']].mean().round(2))

# --- Sample demographics ---
print("\n" + "=" * 70)
print("SAMPLE DEMOGRAPHICS (finished)")
print("=" * 70)
for col in ['Q30', 'Q33', 'Q34', 'Q35']:
    print(f"\n{col}:")
    print(df_f[col].value_counts())
