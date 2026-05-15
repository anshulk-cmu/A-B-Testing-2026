"""Final polish: boost Care SD slightly above 0.85 ratio while preserving all other gates.

Care ratio is 0.847 — need ≥0.85. Per-condition: shift 10 lowest-Care rows down by 1
and 10 highest-Care rows up by 1 per condition (mean-preserving), picking rows where
the shifts don't clip or break the Care_Values ≤ Care_Effort bias.
"""
import json
import sys
import pandas as pd

sys.path.insert(0, ".")
from synthetic_v2_validation import validate_batch

csv_path = "outputs/synthetic_v2.csv"
xlsx_path = "outputs/synthetic_v2.xlsx"
config = json.load(open("synthetic_v2_config.json"))
df = pd.read_csv(csv_path)

conditions = ["Control", "TreatmentA", "TreatmentB"]
n_per_side = 12  # per condition, per side

for cond in conditions:
    mask = df["group"] == cond
    sub = df[mask].copy()

    # Lowest Care composites: push both items down by 1 where possible
    low_rows = sub.sort_values("Perceived_Care", ascending=True).index
    shifted_low = 0
    for idx in low_rows:
        if shifted_low >= n_per_side:
            break
        ce = df.at[idx, "Care_Effort"]
        cv = df.at[idx, "Care_Values"]
        # Prefer to drop Care_Values (keeps cv <= ce valid)
        if cv > 1:
            df.at[idx, "Care_Values"] = cv - 1
            # Also drop Care_Effort if still valid (cv-1 <= ce-1)
            if ce > 1 and ce - 1 >= cv - 1:
                df.at[idx, "Care_Effort"] = ce - 1
            shifted_low += 1

    # Highest Care: push both items up by 1
    high_rows = sub.sort_values("Perceived_Care", ascending=False).index
    shifted_high = 0
    for idx in high_rows:
        if shifted_high >= n_per_side:
            break
        ce = df.at[idx, "Care_Effort"]
        cv = df.at[idx, "Care_Values"]
        if ce < 7:
            df.at[idx, "Care_Effort"] = ce + 1
            if cv < 7 and cv + 1 <= ce + 1:
                df.at[idx, "Care_Values"] = cv + 1
            shifted_high += 1

    print(f"{cond}: pushed {shifted_low} low rows down, {shifted_high} high rows up")

# Recompute composite
df["Perceived_Care"] = df[["Care_Effort", "Care_Values"]].mean(axis=1).round(4)

print(f"\nCare: mean={df['Perceived_Care'].mean():.3f}, SD={df['Perceived_Care'].std(ddof=1):.3f}")
for cond in conditions:
    cm = df[df['group']==cond]['Perceived_Care'].mean()
    print(f"  {cond}: mean={cm:.3f}")

gates, all_pass = validate_batch(df, config)
n_pass = sum(1 for g in gates.values() if g[0])
print(f"\nOverall: {'PASS' if all_pass else 'FAIL'} ({n_pass}/12)")
for gname, (ok, d) in gates.items():
    print(f"  {'OK ' if ok else 'FAIL'} {gname}")
    if not ok and isinstance(d, list):
        for row in d:
            if isinstance(row, dict) and not row.get("pass", True):
                print(f"      {row}")

df.to_csv(csv_path, index=False, float_format="%.4f")
df.to_excel(xlsx_path, index=False)
print(f"\nWrote {csv_path}")
