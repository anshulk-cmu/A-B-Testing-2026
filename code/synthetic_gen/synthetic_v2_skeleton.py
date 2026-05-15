"""
Step 1 — Statistical skeleton sampling.

Produces 1,200 respondent profiles with per-respondent target composites,
demographics, response-style tags, and pre-sampled pass outcomes.
Deterministic given seed; no LLM calls.

Usage:
  python3 synthetic_v2_skeleton.py --config synthetic_v2_config.json \
    --seed 20260419 --out outputs/synthetic_v2_skeleton.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_config(path):
    return json.load(open(path))


def sample_demographics(rng, n, demo_config):
    out = {}
    for col, probs in demo_config.items():
        cats = list(probs.keys())
        p = np.array(list(probs.values()), dtype=float)
        p = p / p.sum()
        values = rng.choice(cats, size=n, p=p)
        if col == "AI_Usage_Freq":
            values = np.array([int(v) for v in values])
        out[col] = values
    return out


def sample_condition(rng, n_per):
    conds = np.repeat(["Control", "TreatmentA", "TreatmentB"], n_per)
    idx = rng.permutation(len(conds))
    return conds[idx].tolist()


def sample_tech_items(rng, n, tech_config):
    items = tech_config["items"]
    means = tech_config["means"]
    sigma_t = tech_config["sigma_t"]
    sigma_e = tech_config["sigma_e"]

    theta = rng.normal(5.0, sigma_t, size=n)
    item_vals = {}
    for item in items:
        target = means[item]
        x = theta + rng.normal(0, sigma_e, size=n) + (target - 5.0)
        item_vals[item] = np.clip(np.round(x).astype(int), 1, 7)
    composite = np.mean([item_vals[i] for i in items], axis=0).round(3)
    return item_vals, composite


def sample_dv_targets(rng, df_profiles, dv_config, ai_center, tech_center):
    """Compute per-respondent target composite for each DV."""
    n = len(df_profiles)
    targets = {}
    for dv_name, cfg in dv_config.items():
        means = cfg["means"]
        bf = cfg["beta_female"]
        ba = cfg["beta_AI_Usage_Freq"]
        bt = cfg["beta_Tech_Attitude"]
        sigma_t = cfg["sigma_t_skeleton"]

        vec = np.zeros(n)
        for i, row in df_profiles.iterrows():
            base = means[row["condition"]]
            female_ind = 1.0 if row["gender"] == "Female" else 0.0
            adj = (
                bf * (female_ind - 0.5)
                + ba * (row["ai_usage_freq"] - ai_center)
                + bt * (row["tech_attitude_target"] - tech_center)
            )
            target = base + adj + rng.normal(0, sigma_t)
            vec[i] = float(np.clip(target, 1.0, 7.0))
        targets[dv_name] = vec.round(3)
    return targets


def sample_response_style(rng, n, style_probs):
    styles = list(style_probs.keys())
    p = np.array(list(style_probs.values()), dtype=float)
    p = p / p.sum()
    return rng.choice(styles, size=n, p=p).tolist()


def sample_pass(rng, condition_arr, pass_config):
    n = len(condition_arr)
    out = np.zeros(n, dtype=int)
    for cond, prob in pass_config.items():
        mask = np.array(condition_arr) == cond
        out[mask] = (rng.uniform(size=mask.sum()) < prob).astype(int)
    return out


def generate_skeleton(config, seed):
    rng = np.random.default_rng(seed)
    n_per = config["n_per_condition"]
    total = n_per * 3

    conditions = sample_condition(rng, n_per)
    demos = sample_demographics(rng, total, config["demographics"])
    tech_items, tech_composite = sample_tech_items(rng, total, config["tech_attitude"])

    df = pd.DataFrame({
        "respondent_id": [f"syn_{i+1:04d}" for i in range(total)],
        "condition": conditions,
        "gender": demos["Gender"],
        "field_of_study": demos["Field_of_Study"],
        "job_search_status": demos["Job_Search_Status"],
        "ai_usage_freq": demos["AI_Usage_Freq"],
        "tech_early_adopter_target": tech_items["Tech_Early_Adopter"],
        "tech_ai_comfort_target": tech_items["Tech_AI_Comfort"],
        "tech_ai_quality_target": tech_items["Tech_AI_Quality"],
        "tech_attitude_target": tech_composite,
    })

    dv_targets = sample_dv_targets(
        rng,
        df,
        config["dvs"],
        ai_center=config["ai_usage_center"],
        tech_center=config["tech_attitude_center"],
    )
    name_map = {
        "Behavioral_Intentions": "bi_target",
        "Trust": "trust_target",
        "Perceived_Fairness": "fairness_target",
        "Perceived_Care": "care_target",
    }
    for dv, vals in dv_targets.items():
        df[name_map[dv]] = vals

    df["response_style"] = sample_response_style(
        rng, total, config["response_style_probs"]
    )

    df["manip_pass"] = sample_pass(rng, conditions, config["pass_rates"]["manip_pass"])
    df["attn_pass"] = sample_pass(rng, conditions, config["pass_rates"]["attn_pass"])
    df["noticed_disclosure"] = df["manip_pass"]

    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = load_config(args.config)
    seed = args.seed if args.seed is not None else config.get("seed", 20260419)

    df = generate_skeleton(config, seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"Wrote {len(df)} profiles to {args.out}")
    print("\nCondition counts:")
    print(df["condition"].value_counts().sort_index())
    print("\nPer-condition DV target means:")
    print(
        df.groupby("condition")[
            ["bi_target", "trust_target", "fairness_target", "care_target"]
        ].mean().round(3)
    )
    print("\nPer-condition manip_pass rates:")
    print(df.groupby("condition")["manip_pass"].mean().round(3))
    print("\nPer-condition attn_pass rates:")
    print(df.groupby("condition")["attn_pass"].mean().round(3))
    print("\nResponse style distribution:")
    print(df["response_style"].value_counts(normalize=True).round(3))


if __name__ == "__main__":
    main()
