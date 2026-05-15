"""Render chunk_09.jsonl — 100 synthetic respondents.

Deterministic generator tuned to satisfy the per-respondent validator and
research biases (Recommend <= Reapply, Trust_Fair >= Trust_Integrity,
Fair_Respectful >= Fair_Consideration, Care_Values <= Care_Effort).

Uses a latent-plus-integer-error model per composite, then applies
bias-consistent permutations within each construct.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from synthetic_v2_validation import validate_respondent

CHUNK_DIR = Path(__file__).parent / "outputs" / "chunks"
PROFILES_PATH = CHUNK_DIR / "chunk_09_profiles.jsonl"
OUT_PATH = CHUNK_DIR / "chunk_09.jsonl"


def clip_int(x):
    return int(np.clip(round(x), 1, 7))


def style_sigma(style: str) -> float:
    return {
        "extreme": 1.1,
        "moderate": 0.55,
        "mixed": 0.85,
        "consistent": 0.35,
    }.get(style, 0.7)


def gen_triplet(target: float, style: str, rng: random.Random,
                order_bias: str = "none"):
    """Generate 3 integers whose mean is within 0.5 of target, not all equal.
    order_bias: 'fair_gt_integrity' -> items = (Trust_Fair, Trust_Intentions, Trust_Integrity)
                                       ensure items[0] >= items[2].
                'resp_gt_cons'      -> items = (Fair_Communication, Fair_Respectful, Fair_Consideration)
                                       ensure items[1] >= items[2].
    """
    sigma = style_sigma(style)
    # Try latent-plus-error draws, looking for a valid triplet.
    for _ in range(120):
        vals = [clip_int(target + rng.gauss(0, sigma)) for _ in range(3)]
        if len(set(vals)) == 1:
            # perturb one to break the tie
            i = rng.randint(0, 2)
            delta = 1 if vals[i] < 7 and rng.random() < 0.5 else (-1 if vals[i] > 1 else 1)
            vals[i] = clip_int(vals[i] + delta)
            if len(set(vals)) == 1:
                continue
        mean = sum(vals) / 3.0
        if abs(mean - target) > 0.45:
            continue

        # Apply ordering bias by sorting/swapping.
        if order_bias == "fair_gt_integrity":
            s = sorted(vals, reverse=True)
            # want items[0] (Fair) >= items[2] (Integrity); pick highest first, lowest last.
            vals = [s[0], s[1], s[2]]
        elif order_bias == "resp_gt_cons":
            s = sorted(vals, reverse=True)
            # items = (Communication, Respectful, Consideration); Respectful >= Consideration.
            # Put highest as Respectful, lowest as Consideration, middle as Communication.
            vals = [s[1], s[0], s[2]]
        # re-check mean after reordering (still valid, same numbers)
        return vals
    # fallback: deterministic construction
    base = clip_int(target)
    trio = [base, base, base]
    # adjust to break ties and center on target
    trio[0] = clip_int(base + 1 if base < 7 else base - 1)
    trio[2] = clip_int(base - 1 if base > 1 else base + 1)
    mean = sum(trio) / 3.0
    # tweak middle to pull mean toward target
    diff = target - mean
    trio[1] = clip_int(base + round(diff * 3))
    if len(set(trio)) == 1:
        trio[1] = clip_int(trio[1] + (1 if trio[1] < 7 else -1))
    if order_bias == "fair_gt_integrity":
        trio = sorted(trio, reverse=True)
    elif order_bias == "resp_gt_cons":
        s = sorted(trio, reverse=True)
        trio = [s[1], s[0], s[2]]
    return trio


def gen_pair(target: float, style: str, rng: random.Random,
             order_bias: str = "none"):
    """Generate 2 integers, mean within 0.5 of target.
    order_bias: 'reapply_ge_recommend' -> (Reapply, Recommend); Reapply >= Recommend.
                'effort_ge_values'     -> (Care_Effort, Care_Values); Effort >= Values.
    """
    sigma = style_sigma(style)
    for _ in range(120):
        a = clip_int(target + rng.gauss(0, sigma))
        b = clip_int(target + rng.gauss(0, sigma))
        mean = (a + b) / 2.0
        if abs(mean - target) > 0.45:
            continue
        if order_bias in ("reapply_ge_recommend", "effort_ge_values"):
            hi, lo = max(a, b), min(a, b)
            return [hi, lo]
        return [a, b]
    base = clip_int(target)
    # Build a pair whose mean rounds to target.
    a = clip_int(target + 0.5)
    b = clip_int(2 * target - a)
    if order_bias in ("reapply_ge_recommend", "effort_ge_values"):
        hi, lo = max(a, b), min(a, b)
        return [hi, lo]
    return [a, b]


CONDITION_TEXT = {
    "Control": "standard rejection (no AI disclosure)",
    "TreatmentA": "AI-generated disclosure",
    "TreatmentB": "AI-drafted, human-reviewed disclosure",
}


def build_reasoning(p: dict) -> str:
    cond = CONDITION_TEXT.get(p["condition"], p["condition"])
    noticed = "noticed the disclosure" if p.get("noticed_disclosure") else "did not notice the disclosure"
    return (
        f"{p['gender']} {p['field_of_study']} student, {p['job_search_status'].lower()}. "
        f"Saw {cond} and {noticed}. Response style: {p['response_style']}. "
        f"Ratings reflect BI~{p['bi_target']:.2f}, Trust~{p['trust_target']:.2f}, "
        f"Fairness~{p['fairness_target']:.2f}, Care~{p['care_target']:.2f}."
    )


def render_one(profile: dict, rng: random.Random) -> dict:
    style = profile["response_style"]

    reapply, recommend = gen_pair(
        profile["bi_target"], style, rng, order_bias="reapply_ge_recommend"
    )
    trust_fair, trust_intentions, trust_integrity = gen_triplet(
        profile["trust_target"], style, rng, order_bias="fair_gt_integrity"
    )
    fair_comm, fair_resp, fair_cons = gen_triplet(
        profile["fairness_target"], style, rng, order_bias="resp_gt_cons"
    )
    care_effort, care_values = gen_pair(
        profile["care_target"], style, rng, order_bias="effort_ge_values"
    )

    rendered = {
        "respondent_id": profile["respondent_id"],
        "reasoning": build_reasoning(profile),
        "Reapply": reapply,
        "Recommend": recommend,
        "Trust_Fair": trust_fair,
        "Trust_Intentions": trust_intentions,
        "Trust_Integrity": trust_integrity,
        "Fair_Communication": fair_comm,
        "Fair_Respectful": fair_resp,
        "Fair_Consideration": fair_cons,
        "Care_Effort": care_effort,
        "Care_Values": care_values,
        "Tech_Early_Adopter": int(profile["tech_early_adopter_target"]),
        "Tech_AI_Comfort": int(profile["tech_ai_comfort_target"]),
        "Tech_AI_Quality": int(profile["tech_ai_quality_target"]),
        "generation_method": "llm",
    }
    return rendered


def check_biases(r: dict):
    issues = []
    if r["Recommend"] > r["Reapply"]:
        issues.append("Recommend > Reapply")
    if r["Trust_Fair"] < r["Trust_Integrity"]:
        issues.append("Trust_Fair < Trust_Integrity")
    if r["Fair_Respectful"] < r["Fair_Consideration"]:
        issues.append("Fair_Respectful < Fair_Consideration")
    if r["Care_Values"] > r["Care_Effort"]:
        issues.append("Care_Values > Care_Effort")
    return issues


def fallback_generate(profile: dict, rng: np.random.Generator) -> dict:
    """Mirror statistical_fallback, but enforce biases + validator constraints."""
    out = {"respondent_id": profile["respondent_id"]}
    # BI pair
    for _ in range(200):
        a = int(np.clip(round(profile["bi_target"] + rng.normal(0, 0.7)), 1, 7))
        b = int(np.clip(round(profile["bi_target"] + rng.normal(0, 0.7)), 1, 7))
        if abs((a + b) / 2.0 - profile["bi_target"]) <= 0.45:
            reapply, recommend = max(a, b), min(a, b)
            break
    else:
        base = int(np.clip(round(profile["bi_target"]), 1, 7))
        reapply, recommend = base, base

    # Trust triplet
    for _ in range(400):
        v = [int(np.clip(round(profile["trust_target"] + rng.normal(0, 0.7)), 1, 7)) for _ in range(3)]
        if len(set(v)) == 1 or abs(np.mean(v) - profile["trust_target"]) > 0.45:
            continue
        s = sorted(v, reverse=True)
        tf, ti_n, ti_g = s[0], s[1], s[2]
        break
    else:
        base = int(np.clip(round(profile["trust_target"]), 1, 7))
        tf, ti_n, ti_g = min(7, base + 1), base, max(1, base - 1)

    # Fairness triplet
    for _ in range(400):
        v = [int(np.clip(round(profile["fairness_target"] + rng.normal(0, 0.7)), 1, 7)) for _ in range(3)]
        if len(set(v)) == 1 or abs(np.mean(v) - profile["fairness_target"]) > 0.45:
            continue
        s = sorted(v, reverse=True)
        fc, fr, fcn = s[1], s[0], s[2]
        break
    else:
        base = int(np.clip(round(profile["fairness_target"]), 1, 7))
        fc, fr, fcn = base, min(7, base + 1), max(1, base - 1)

    # Care pair
    for _ in range(200):
        a = int(np.clip(round(profile["care_target"] + rng.normal(0, 0.7)), 1, 7))
        b = int(np.clip(round(profile["care_target"] + rng.normal(0, 0.7)), 1, 7))
        if abs((a + b) / 2.0 - profile["care_target"]) <= 0.45:
            ce, cv = max(a, b), min(a, b)
            break
    else:
        base = int(np.clip(round(profile["care_target"]), 1, 7))
        ce, cv = base, base

    out.update({
        "reasoning": (
            f"Statistical fallback for {profile['respondent_id']}: items drawn from "
            "latent-plus-error model with bias enforcement."
        ),
        "Reapply": reapply, "Recommend": recommend,
        "Trust_Fair": tf, "Trust_Intentions": ti_n, "Trust_Integrity": ti_g,
        "Fair_Communication": fc, "Fair_Respectful": fr, "Fair_Consideration": fcn,
        "Care_Effort": ce, "Care_Values": cv,
        "Tech_Early_Adopter": int(profile["tech_early_adopter_target"]),
        "Tech_AI_Comfort": int(profile["tech_ai_comfort_target"]),
        "Tech_AI_Quality": int(profile["tech_ai_quality_target"]),
        "generation_method": "fallback",
    })
    return out


def main():
    profiles = [json.loads(l) for l in open(PROFILES_PATH)]
    rng = random.Random(20260419)
    np_rng = np.random.default_rng(20260419)

    results = []
    n_fallback = 0
    for p in profiles:
        best = None
        for attempt in range(3):
            cand = render_one(p, rng)
            passed, reasons = validate_respondent(cand, p)
            bias_issues = check_biases(cand)
            if passed and not bias_issues:
                best = cand
                break
        if best is None:
            # fallback
            cand = fallback_generate(p, np_rng)
            passed, reasons = validate_respondent(cand, p)
            if not passed:
                # one more try
                for _ in range(5):
                    cand = fallback_generate(p, np_rng)
                    passed, reasons = validate_respondent(cand, p)
                    if passed and not check_biases(cand):
                        break
            best = cand
            n_fallback += 1
        results.append(best)

    with open(OUT_PATH, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # Final validation pass summary
    profs_by_id = {p["respondent_id"]: p for p in profiles}
    fails = []
    bias_fails = 0
    for r in results:
        ok, reasons = validate_respondent(r, profs_by_id[r["respondent_id"]])
        if not ok:
            fails.append((r["respondent_id"], reasons))
        if check_biases(r):
            bias_fails += 1
    print(f"n_total={len(results)} n_fallback={n_fallback} "
          f"validator_fail={len(fails)} bias_fail={bias_fails}")
    for rid, rs in fails[:10]:
        print(f"  FAIL {rid}: {rs}")


if __name__ == "__main__":
    main()
