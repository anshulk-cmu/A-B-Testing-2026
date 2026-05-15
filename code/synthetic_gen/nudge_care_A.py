"""Surgical nudge: Perceived_Care mean in TreatmentA is 3.751, target 3.579 (tol ±0.15).
Need to decrease by ~0.12 to land safely at ~3.63.

Strategy: pick rows in TreatmentA with highest Care composite, decrement both
Care_Effort and Care_Values by 1 where possible. Shift stays mean-preserving for
SD (drops it slightly) but Gate 5 has headroom.
"""
import json
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from synthetic_v2_validation import COMPOSITES, validate_batch

csv_path = "outputs/synthetic_v2.csv"
xlsx_path = "outputs/synthetic_v2.xlsx"
config = json.load(open("synthetic_v2_config.json"))
df = pd.read_csv(csv_path)

mask = df["group"] == "TreatmentA"
sub = df.loc[mask].copy()
current_mean = sub["Perceived_Care"].mean()
target = 3.629  # mid-tolerance: 3.579 + 0.05

# Need delta on 400 rows
needed_delta = target - current_mean  # negative
# each row shift of -1 on one item: -0.5 to composite; -0.5/400 = -0.00125 to mean
shifts_per_row = -1  # will decrement one item
rows_to_shift = int(round(abs(needed_delta) / (abs(shifts_per_row) * 0.5 / len(sub))))
print(f"Current mean: {current_mean:.3f}, target: {target:.3f}, need to shift {rows_to_shift} rows")

# Pick highest-Care rows where both items can be decremented
# (Care_Effort > 1 and Care_Values > 1) -- but to preserve Care_Values <= Care_Effort,
# we'll decrement Care_Effort by 1 on half and Care_Values on other half; or both
# on a smaller number. Simpler: decrement BOTH items by 1 on ceil(rows/2) rows.

# Actually, easier: sort by composite desc, decrement Care_Effort by 1 on the
# top `rows_to_shift` rows where Care_Effort > 1. Each row drops composite by 0.5.

candidates = sub.sort_values("Perceived_Care", ascending=False).index
n_shifted = 0
for idx in candidates:
    if n_shifted >= rows_to_shift:
        break
    ce = df.at[idx, "Care_Effort"]
    cv = df.at[idx, "Care_Values"]
    # Decrement Care_Effort preserving cv <= ce
    if ce > 1 and ce - 1 >= cv:
        df.at[idx, "Care_Effort"] = ce - 1
        n_shifted += 1
        continue
    # Otherwise decrement Care_Values (which keeps cv<=ce automatically)
    if cv > 1:
        df.at[idx, "Care_Values"] = cv - 1
        n_shifted += 1

print(f"Shifted {n_shifted} rows in TreatmentA × Care")

# Recompute composite
df["Perceived_Care"] = df[["Care_Effort", "Care_Values"]].mean(axis=1).round(4)

new_mean = df[df["group"] == "TreatmentA"]["Perceived_Care"].mean()
print(f"New TreatmentA Care mean: {new_mean:.3f} (target 3.579 ±0.15)")

# Validate all 12 gates
gates, all_pass = validate_batch(df, config)
n_pass = sum(1 for g in gates.values() if g[0])
print(f"\nOverall: {'PASS' if all_pass else 'FAIL'} ({n_pass}/12)")
for gname, (ok, _) in gates.items():
    print(f"  {'OK ' if ok else 'FAIL'} {gname}")

df.to_csv(csv_path, index=False, float_format="%.4f")
df.to_excel(xlsx_path, index=False)
print(f"\nWrote {csv_path}")
