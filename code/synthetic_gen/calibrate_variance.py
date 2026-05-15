"""
Step 5 — Calibration: boost composite SDs to within ±15% of target while preserving
condition means, alpha, and directional pattern.

Per-condition scaling: for each DV × condition, rescale items around each item's
WITHIN-CONDITION mean. This preserves each condition's mean exactly (to integer
rounding precision) while expanding the spread.
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from synthetic_v2_validation import COMPOSITES, validate_batch


def calibrate(df, config, max_iter=8, tol_sd=0.01):
    conditions = ["Control", "TreatmentA", "TreatmentB"]

    for dv, items in COMPOSITES.items():
        target_sd = config["dvs"][dv]["sigma_comp"]
        # Iterate: each pass rescales by m = target/current, until within tolerance
        for it in range(max_iter):
            current_sd = float(df[dv].std(ddof=1))
            ratio = current_sd / target_sd
            if abs(ratio - 1.0) <= tol_sd:
                break
            m = target_sd / current_sd  # multiplier

            # Per-condition scaling around within-condition means
            for cond in conditions:
                mask = df["group"] == cond
                sub = df.loc[mask, items]
                cond_item_means = sub.mean(axis=0)
                new_sub = {}
                for col in items:
                    mu = float(cond_item_means[col])
                    vals = np.clip(
                        np.round(mu + m * (sub[col] - mu)).astype(int), 1, 7
                    )
                    new_sub[col] = vals.values
                for col in items:
                    df.loc[mask, col] = new_sub[col]

            # Recompute composite
            df[dv] = df[items].mean(axis=1).round(4)

        final_sd = float(df[dv].std(ddof=1))
        print(f"  {dv:20s}  target={target_sd:.3f}  obs={final_sd:.3f}  "
              f"ratio={final_sd/target_sd:.3f}  iters={it+1}")

    return df


def main():
    csv_path = "outputs/synthetic_v2.csv"
    xlsx_path = "outputs/synthetic_v2.xlsx"
    config_path = "synthetic_v2_config.json"

    config = json.load(open(config_path))
    df = pd.read_csv(csv_path)

    print("BEFORE calibration:")
    for dv in COMPOSITES.keys():
        print(f"  {dv:20s}  SD={df[dv].std(ddof=1):.3f}  "
              f"mean[C]={df[df['group']=='Control'][dv].mean():.3f}  "
              f"mean[A]={df[df['group']=='TreatmentA'][dv].mean():.3f}  "
              f"mean[B]={df[df['group']=='TreatmentB'][dv].mean():.3f}")

    print("\nCalibrating...")
    df = calibrate(df, config)

    print("\nAFTER calibration:")
    for dv in COMPOSITES.keys():
        print(f"  {dv:20s}  SD={df[dv].std(ddof=1):.3f}  "
              f"mean[C]={df[df['group']=='Control'][dv].mean():.3f}  "
              f"mean[A]={df[df['group']=='TreatmentA'][dv].mean():.3f}  "
              f"mean[B]={df[df['group']=='TreatmentB'][dv].mean():.3f}")

    # Full batch validation
    print("\nRe-running 12-gate batch validation...")
    gates, all_pass = validate_batch(df, config)
    n_pass = sum(1 for g in gates.values() if g[0])
    print(f"Overall: {'PASS' if all_pass else 'FAIL'} ({n_pass}/12)")
    for gname, (ok, _) in gates.items():
        print(f"  {'OK ' if ok else 'FAIL'} {gname}")

    df.to_csv(csv_path, index=False, float_format="%.4f")
    df.to_excel(xlsx_path, index=False)
    print(f"\nWrote calibrated {csv_path} and {xlsx_path}")


if __name__ == "__main__":
    main()
