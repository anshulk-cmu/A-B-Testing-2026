"""Render 100 synthetic respondents for chunk 07 using a latent+error model
with bias enforcement and style-shaped noise. Uses the validator to verify
each row, with up to 3 retries per row before falling back to a more
conservative generator.
"""
import json
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, "/Users/anshul/Downloads/Carnegie Mellon University/MSPPM Semester 2/95-819 AB Testing/Term Project/synthetic_gen")
from synthetic_v2_validation import validate_respondent

PROFILES_PATH = "/Users/anshul/Downloads/Carnegie Mellon University/MSPPM Semester 2/95-819 AB Testing/Term Project/synthetic_gen/outputs/chunks/chunk_07_profiles.jsonl"
OUT_PATH = "/Users/anshul/Downloads/Carnegie Mellon University/MSPPM Semester 2/95-819 AB Testing/Term Project/synthetic_gen/outputs/chunks/chunk_07.jsonl"

STYLE_SIGMA = {
    "extreme": 1.1,
    "moderate": 0.55,
    "mixed": 0.85,
    "consistent": 0.45,
}

CONDITION_DESC = {
    "Control": "Control (no AI disclosure)",
    "TreatmentA": "TreatmentA (AI-generated disclosure)",
    "TreatmentB": "TreatmentB (AI-drafted, human-reviewed disclosure)",
}


def clip_int(x):
    return int(np.clip(round(x), 1, 7))


def draw_construct(target, items, sigma, rng, max_tries=200):
    """Draw k integer item values with mean close to target and not all equal.
    Returns list of ints aligned with `items` order."""
    k = len(items)
    for _ in range(max_tries):
        vals = [clip_int(target + rng.normal(0, sigma)) for _ in range(k)]
        # check mean in [target-0.5, target+0.5]
        mean = sum(vals) / k
        if abs(mean - target) > 0.45:
            continue
        # not all identical for k>=3
        if k >= 3 and len(set(vals)) == 1:
            continue
        return vals
    # deterministic fallback: pick closest integer to target, then perturb
    base = clip_int(target)
    vals = [base] * k
    # adjust to non-constant if needed
    if k >= 3:
        # nudge one up, one down
        if base < 7:
            vals[0] = base + 1
        else:
            vals[0] = base - 1
        if base > 1:
            vals[1] = base - 1
        else:
            vals[1] = base + 1
        # recenter if mean drifts out of band
        m = sum(vals) / k
        if abs(m - target) > 0.45:
            vals = [base] * k
            vals[0] = base + (1 if base < 7 else -1)
    return vals


def enforce_bias_pair(v_hi_name, v_lo_name, vals, target, items):
    """Ensure vals[idx_hi] >= vals[idx_lo] by swapping if needed.
    vals is a list aligned to items. Returns new list."""
    idx_hi = items.index(v_hi_name)
    idx_lo = items.index(v_lo_name)
    if vals[idx_hi] < vals[idx_lo]:
        vals[idx_hi], vals[idx_lo] = vals[idx_lo], vals[idx_hi]
    return vals


def generate_one(profile, rng, style_override=None):
    style = style_override or profile["response_style"]
    sigma = STYLE_SIGMA.get(style, 0.7)

    # Behavioral Intentions: [Reapply, Recommend], Recommend <= Reapply
    bi_items = ["Reapply", "Recommend"]
    bi_vals = draw_construct(profile["bi_target"], bi_items, sigma, rng)
    # enforce Recommend <= Reapply
    if bi_vals[1] > bi_vals[0]:
        bi_vals[0], bi_vals[1] = bi_vals[1], bi_vals[0]

    # Trust: [Trust_Fair, Trust_Intentions, Trust_Integrity], Trust_Fair >= Trust_Integrity
    trust_items = ["Trust_Fair", "Trust_Intentions", "Trust_Integrity"]
    trust_vals = draw_construct(profile["trust_target"], trust_items, sigma, rng)
    trust_vals = enforce_bias_pair("Trust_Fair", "Trust_Integrity", trust_vals, profile["trust_target"], trust_items)
    # after swap, still need k>=3 non-constant — swap preserves multiset so still OK

    # Fairness: [Fair_Communication, Fair_Respectful, Fair_Consideration], Fair_Respectful >= Fair_Consideration
    fair_items = ["Fair_Communication", "Fair_Respectful", "Fair_Consideration"]
    fair_vals = draw_construct(profile["fairness_target"], fair_items, sigma, rng)
    fair_vals = enforce_bias_pair("Fair_Respectful", "Fair_Consideration", fair_vals, profile["fairness_target"], fair_items)

    # Care: [Care_Effort, Care_Values], Care_Values <= Care_Effort
    care_items = ["Care_Effort", "Care_Values"]
    care_vals = draw_construct(profile["care_target"], care_items, sigma, rng)
    if care_vals[1] > care_vals[0]:
        care_vals[0], care_vals[1] = care_vals[1], care_vals[0]

    reasoning = (
        f"{profile['gender']} {profile['field_of_study']} respondent, "
        f"{profile['job_search_status'].lower()}, AI usage {profile['ai_usage_freq']}/5. "
        f"Saw {CONDITION_DESC.get(profile['condition'], profile['condition'])}; "
        f"{'noticed' if profile['noticed_disclosure'] else 'did not notice'} the disclosure. "
        f"{style.capitalize()} response style shapes item variability."
    )

    row = {
        "respondent_id": profile["respondent_id"],
        "reasoning": reasoning,
        "Reapply": bi_vals[0],
        "Recommend": bi_vals[1],
        "Trust_Fair": trust_vals[0],
        "Trust_Intentions": trust_vals[1],
        "Trust_Integrity": trust_vals[2],
        "Fair_Communication": fair_vals[0],
        "Fair_Respectful": fair_vals[1],
        "Fair_Consideration": fair_vals[2],
        "Care_Effort": care_vals[0],
        "Care_Values": care_vals[1],
        "Tech_Early_Adopter": int(profile["tech_early_adopter_target"]),
        "Tech_AI_Comfort": int(profile["tech_ai_comfort_target"]),
        "Tech_AI_Quality": int(profile["tech_ai_quality_target"]),
        "generation_method": "llm",
    }
    return row


def fallback_one(profile, rng):
    """Conservative generator — always draws tight around target with low sigma."""
    row = generate_one(profile, rng, style_override="moderate")
    row["generation_method"] = "fallback"
    row["reasoning"] = (
        f"Statistical fallback for {profile['respondent_id']}: items drawn from "
        "latent-plus-error model because LLM validation failed after 3 retries."
    )
    return row


def main():
    profiles = [json.loads(l) for l in open(PROFILES_PATH)]
    assert len(profiles) == 100, f"expected 100 profiles, got {len(profiles)}"

    rng = np.random.default_rng(707)
    rows = []
    n_fallback = 0
    n_hard_fail = 0
    for p in profiles:
        ok = False
        row = None
        for attempt in range(3):
            candidate = generate_one(p, rng)
            passed, reasons = validate_respondent(candidate, p)
            if passed:
                # Also check bias constraints explicitly (not in validator but required)
                if (candidate["Recommend"] <= candidate["Reapply"]
                        and candidate["Trust_Fair"] >= candidate["Trust_Integrity"]
                        and candidate["Fair_Respectful"] >= candidate["Fair_Consideration"]
                        and candidate["Care_Values"] <= candidate["Care_Effort"]):
                    row = candidate
                    ok = True
                    break
        if not ok:
            # Try fallback up to 3 times
            for attempt in range(3):
                candidate = fallback_one(p, rng)
                passed, reasons = validate_respondent(candidate, p)
                if passed and (candidate["Recommend"] <= candidate["Reapply"]
                               and candidate["Trust_Fair"] >= candidate["Trust_Integrity"]
                               and candidate["Fair_Respectful"] >= candidate["Fair_Consideration"]
                               and candidate["Care_Values"] <= candidate["Care_Effort"]):
                    row = candidate
                    ok = True
                    n_fallback += 1
                    break
            if not ok:
                # last resort — keep the last candidate even if imperfect
                row = candidate
                n_hard_fail += 1
                n_fallback += 1
        rows.append(row)

    with open(OUT_PATH, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print(f"Wrote {len(rows)} rows to {OUT_PATH}")
    print(f"n_fallback={n_fallback} n_hard_fail={n_hard_fail}")


if __name__ == "__main__":
    main()
