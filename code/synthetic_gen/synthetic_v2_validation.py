"""
Validation framework.
  - validate_respondent: per-respondent checks (used by subagents during rendering)
  - statistical_fallback: emergency per-respondent generation when LLM fails 3x
  - validate_batch: 12-gate population-level validation over the final DataFrame
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f_oneway


ITEM_COLS = [
    "Reapply", "Recommend",
    "Trust_Fair", "Trust_Intentions", "Trust_Integrity",
    "Fair_Communication", "Fair_Respectful", "Fair_Consideration",
    "Care_Effort", "Care_Values",
]

TECH_COLS = ["Tech_Early_Adopter", "Tech_AI_Comfort", "Tech_AI_Quality"]

COMPOSITES = {
    "Behavioral_Intentions": ["Reapply", "Recommend"],
    "Trust": ["Trust_Fair", "Trust_Intentions", "Trust_Integrity"],
    "Perceived_Fairness": ["Fair_Communication", "Fair_Respectful", "Fair_Consideration"],
    "Perceived_Care": ["Care_Effort", "Care_Values"],
}

TARGET_KEY = {
    "Behavioral_Intentions": "bi_target",
    "Trust": "trust_target",
    "Perceived_Fairness": "fairness_target",
    "Perceived_Care": "care_target",
}


def validate_respondent(rendered, skeleton_row, tolerance=0.5):
    """Per-respondent checks.
    rendered:      dict produced by the LLM for one respondent (the JSON object)
    skeleton_row:  dict or Series from the skeleton CSV for the same respondent
    Returns:       (passed: bool, reasons: list[str])
    """
    reasons = []

    required = ITEM_COLS + TECH_COLS + ["reasoning"]
    for f in required:
        if f not in rendered:
            reasons.append(f"missing field: {f}")
    if reasons:
        return False, reasons

    for f in ITEM_COLS + TECH_COLS:
        v = rendered[f]
        if isinstance(v, bool) or not isinstance(v, int):
            reasons.append(f"{f} not int: {v!r}")
            continue
        if not (1 <= v <= 7):
            reasons.append(f"{f} out of range: {v}")

    for dv_name, items in COMPOSITES.items():
        tkey = TARGET_KEY[dv_name]
        if tkey not in skeleton_row:
            continue
        target = float(skeleton_row[tkey])
        try:
            obs = float(np.mean([rendered[f] for f in items]))
        except Exception as e:
            reasons.append(f"{dv_name}: could not average items ({e})")
            continue
        if abs(obs - target) > tolerance:
            reasons.append(
                f"{dv_name} composite {obs:.2f} vs target {target:.2f} "
                f"(|diff|={abs(obs-target):.2f} > {tolerance})"
            )

    for dv_name, items in COMPOSITES.items():
        if len(items) < 3:
            continue
        try:
            vals = [rendered[f] for f in items]
        except KeyError:
            continue
        if len(set(vals)) == 1:
            reasons.append(f"{dv_name}: all {len(vals)} items identical at {vals[0]}")

    r = rendered.get("reasoning", "")
    if not isinstance(r, str) or len(r.strip()) < 10:
        reasons.append("reasoning missing or too short")

    return len(reasons) == 0, reasons


def statistical_fallback(skeleton_row, config, rng=None):
    """Generate items for one respondent using the latent + error model.
    Used when LLM fails after 3 retries. Produces statistically valid but
    less varied items.
    """
    if rng is None:
        rng = np.random.default_rng()

    items = {}
    dv_config = config["dvs"]
    for dv_name, cfg in dv_config.items():
        target = float(skeleton_row[TARGET_KEY[dv_name]])
        sigma_e = cfg["sigma_e"]
        for item in cfg["items"]:
            x = target + rng.normal(0, sigma_e)
            items[item] = int(np.clip(round(x), 1, 7))

    # Force within-construct non-constancy for 3-item constructs:
    for dv_name, cfg in dv_config.items():
        if len(cfg["items"]) >= 3:
            vals = [items[f] for f in cfg["items"]]
            if len(set(vals)) == 1:
                i0 = cfg["items"][0]
                items[i0] = int(np.clip(vals[0] + (1 if vals[0] < 7 else -1), 1, 7))

    # Tech items: take the integer targets from skeleton row directly
    items["Tech_Early_Adopter"] = int(skeleton_row["tech_early_adopter_target"])
    items["Tech_AI_Comfort"] = int(skeleton_row["tech_ai_comfort_target"])
    items["Tech_AI_Quality"] = int(skeleton_row["tech_ai_quality_target"])

    items["reasoning"] = (
        f"Statistical fallback for {skeleton_row['respondent_id']}: items drawn from "
        "latent-plus-error model because LLM validation failed after 3 retries."
    )
    return items


def cronbach(items_df: pd.DataFrame) -> float:
    X = items_df.dropna().astype(float)
    k = X.shape[1]
    if k < 2:
        return float("nan")
    item_var_sum = X.var(axis=0, ddof=1).sum()
    total_var = X.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return float("nan")
    return float((k / (k - 1)) * (1 - item_var_sum / total_var))


def validate_batch(df: pd.DataFrame, config: dict):
    """Run all 12 gates. Returns (gates_dict, all_pass_bool)."""
    gates = {}
    n_per = config["n_per_condition"]
    conditions = ["Control", "TreatmentA", "TreatmentB"]
    comp_cols = list(COMPOSITES.keys())

    # Gate 1 — sample size
    counts = df["group"].value_counts().to_dict()
    g1_ok = all(counts.get(c, 0) == n_per for c in conditions) and len(df) == n_per * 3
    gates["Gate 1 — sample size"] = (g1_ok, counts)

    # Gate 2 — items integer [1,7]
    details = {}
    g2_ok = True
    for c in ITEM_COLS:
        try:
            col = df[c]
        except KeyError:
            g2_ok = False
            details[c] = "missing"
            continue
        ok = pd.api.types.is_integer_dtype(col) and col.between(1, 7).all()
        if not ok:
            g2_ok = False
        details[c] = {"min": int(col.min()), "max": int(col.max()),
                      "is_int": bool(pd.api.types.is_integer_dtype(col))}
    gates["Gate 2 — item integer range"] = (g2_ok, details)

    # Gate 3 — composite range
    details = {}
    g3_ok = True
    for c in comp_cols:
        col = df[c]
        ok = col.between(1, 7).all()
        if not ok:
            g3_ok = False
        details[c] = {"min": float(col.min()), "max": float(col.max())}
    gates["Gate 3 — composite range"] = (g3_ok, details)

    # Gate 4 — condition means within tolerance
    tol = config["validation"]["condition_mean_tolerance"]
    rows = []
    g4_ok = True
    for dv in comp_cols:
        for cond in conditions:
            obs = float(df[df["group"] == cond][dv].mean())
            tgt = float(config["dvs"][dv]["means"][cond])
            ok = abs(obs - tgt) <= tol
            if not ok:
                g4_ok = False
            rows.append({"dv": dv, "cond": cond, "obs": round(obs, 3),
                         "tgt": tgt, "diff": round(obs - tgt, 3), "pass": ok})
    gates["Gate 4 — condition means"] = (g4_ok, rows)

    # Gate 5 — composite SDs within ±pct
    sd_tol = config["validation"]["sd_tolerance_pct"]
    rows = []
    g5_ok = True
    for dv in comp_cols:
        obs = float(df[dv].std(ddof=1))
        tgt = float(config["dvs"][dv]["sigma_comp"])
        ratio = obs / tgt if tgt > 0 else float("nan")
        ok = (1 - sd_tol) <= ratio <= (1 + sd_tol)
        if not ok:
            g5_ok = False
        rows.append({"dv": dv, "obs": round(obs, 3), "tgt": tgt,
                     "ratio": round(ratio, 3), "pass": ok})
    gates["Gate 5 — composite SDs"] = (g5_ok, rows)

    # Gate 6 — Cronbach alpha
    alpha_min = config["validation"]["alpha_min"]
    rows = []
    g6_ok = True
    for dv, items in COMPOSITES.items():
        a = cronbach(df[items])
        ok = (a == a) and (a >= alpha_min)  # NaN-safe
        if not ok:
            g6_ok = False
        rows.append({"dv": dv, "target": config["dvs"][dv]["alpha"],
                     "obs": round(a, 3) if a == a else None, "pass": ok})
    gates["Gate 6 — Cronbach alpha"] = (g6_ok, rows)

    # Gate 7 — avg item correlation >= threshold
    min_r = config["validation"]["min_item_correlation"]
    rows = []
    g7_ok = True
    for dv, items in COMPOSITES.items():
        if len(items) < 2:
            continue
        c = df[items].corr().values
        k = len(items)
        avg_r = (c.sum() - k) / (k * (k - 1))
        ok = avg_r >= min_r
        if not ok:
            g7_ok = False
        rows.append({"dv": dv, "avg_r": round(float(avg_r), 3), "pass": ok})
    gates["Gate 7 — item correlations"] = (g7_ok, rows)

    # Gate 8 & 9 — pass rates
    rate_tol = config["validation"]["pass_rate_tolerance"]
    for gname, col, cfg_key in [
        ("Gate 8 — manip pass", "Manip_Pass", "manip_pass"),
        ("Gate 9 — attn pass", "Attn_Pass", "attn_pass"),
    ]:
        rows = []
        ok_all = True
        for cond in conditions:
            obs = float(df[df["group"] == cond][col].mean())
            tgt = float(config["pass_rates"][cfg_key][cond])
            ok = abs(obs - tgt) <= rate_tol
            if not ok:
                ok_all = False
            rows.append({"cond": cond, "obs": round(obs, 3), "tgt": tgt, "pass": ok})
        gates[gname] = (ok_all, rows)

    # Gate 10 — directional
    ba = 0
    ca = 0
    rows = []
    for dv in comp_cols:
        c = float(df[df["group"] == "Control"][dv].mean())
        a = float(df[df["group"] == "TreatmentA"][dv].mean())
        b = float(df[df["group"] == "TreatmentB"][dv].mean())
        if b > a:
            ba += 1
        if c > a:
            ca += 1
        rows.append({"dv": dv, "C": round(c, 3), "A": round(a, 3), "B": round(b, 3)})
    g10_ok = (ba == 4) and (ca >= 3)
    gates["Gate 10 — directional"] = (g10_ok, {"B>A": ba, "C>A": ca, "details": rows})

    # Gate 11 — no NaN
    na_counts = df.isna().sum().to_dict()
    g11_ok = df.isna().sum().sum() == 0
    gates["Gate 11 — no NaN"] = (g11_ok, {k: int(v) for k, v in na_counts.items() if v > 0})

    # Gate 12 — ANOVA >=2 of 4 significant
    sig = 0
    rows = []
    for dv in comp_cols:
        groups = [df[df["group"] == c][dv].values for c in conditions]
        F, p = f_oneway(*groups)
        if p < 0.05:
            sig += 1
        rows.append({"dv": dv, "F": round(float(F), 3), "p": round(float(p), 4)})
    g12_ok = sig >= 2
    gates["Gate 12 — ANOVA"] = (g12_ok, {"sig_count": sig, "details": rows})

    all_pass = all(r[0] for r in gates.values())
    return gates, all_pass


def format_validation_report(gates, all_pass, df, config, metadata):
    """Render the gates dict as a markdown report."""
    lines = []
    lines.append("# Synthetic v2 Validation Report\n")
    for k, v in metadata.items():
        lines.append(f"**{k}:** {v}")
    lines.append("")

    n_pass = sum(1 for r in gates.values() if r[0])
    status = "PASS" if all_pass else "FAIL"
    lines.append(f"## Overall: {status} ({n_pass}/12 gates)\n")

    for gname, (ok, detail) in gates.items():
        lines.append(f"### {gname} — {'PASS' if ok else 'FAIL'}")
        if isinstance(detail, list):
            if detail and isinstance(detail[0], dict):
                headers = list(detail[0].keys())
                lines.append("| " + " | ".join(headers) + " |")
                lines.append("|" + "|".join(["---"] * len(headers)) + "|")
                for row in detail:
                    lines.append("| " + " | ".join(str(row.get(h, "")) for h in headers) + " |")
            else:
                lines.append(str(detail))
        elif isinstance(detail, dict):
            for k, v in detail.items():
                lines.append(f"- **{k}:** {v}")
        else:
            lines.append(str(detail))
        lines.append("")

    lines.append("## Human vs. Synthetic comparison\n")
    lines.append("| DV | Cond | Synthetic mean | Synthetic SD | Target mean |")
    lines.append("|---|---|---|---|---|")
    for dv in COMPOSITES.keys():
        for cond in ["Control", "TreatmentA", "TreatmentB"]:
            m = df[df["group"] == cond][dv].mean()
            s = df[df["group"] == cond][dv].std(ddof=1)
            t = config["dvs"][dv]["means"][cond]
            lines.append(f"| {dv} | {cond} | {m:.3f} | {s:.3f} | {t:.3f} |")
    lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--report-out", default="outputs/synthetic_v2_validation_report.md")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    config = json.load(open(args.config))
    gates, all_pass = validate_batch(df, config)

    metadata = {
        "Run time": pd.Timestamp.now().isoformat(),
        "Seed (statistical layer)": config.get("seed"),
        "Renderer": "Claude Code subagents",
        "Total respondents": len(df),
    }
    report = format_validation_report(gates, all_pass, df, config, metadata)
    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.report_out, "w") as f:
        f.write(report)

    status = "PASS" if all_pass else "FAIL"
    n_pass = sum(1 for r in gates.values() if r[0])
    print(f"Overall: {status} ({n_pass}/12 gates)")
    for gname, (ok, _) in gates.items():
        print(f"  {'OK ' if ok else 'FAIL'} {gname}")
    print(f"\nReport: {args.report_out}")
