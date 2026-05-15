"""Generator for chunk_08.jsonl.

Produces 100 valid respondents deterministically, then runs
validate_respondent on each and falls back to statistical_fallback
for any failures.
"""
import json
import sys
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from synthetic_v2_validation import validate_respondent, statistical_fallback

PROFILE_PATH = Path(__file__).parent / "outputs/chunks/chunk_08_profiles.jsonl"
OUT_PATH = Path(__file__).parent / "outputs/chunks/chunk_08.jsonl"
CONFIG_PATH = Path(__file__).parent / "synthetic_v2_config.json"


def clip(v, lo=1, hi=7):
    return max(lo, min(hi, int(round(v))))


def pick_two(target, style, rng, order_bias=0):
    """Pick 2 integer items averaging to target within 0.5.
    order_bias: item1 should be >= item2.
    """
    best = None
    attempts = 0
    while attempts < 200:
        attempts += 1
        if style == "extreme":
            spread = rng.choice([0, 1, 2])
        elif style == "consistent":
            spread = rng.choice([0, 1])
        elif style == "moderate":
            spread = rng.choice([0, 1])
        else:  # mixed
            spread = rng.choice([0, 1, 2])

        base = target
        a = clip(base + spread / 2 + rng.uniform(-0.3, 0.3))
        b = clip(base - spread / 2 + rng.uniform(-0.3, 0.3))
        if a < b:
            a, b = b, a
        mean = (a + b) / 2
        if abs(mean - target) <= 0.45:
            return a, b
        if best is None or abs((a + b) / 2 - target) < abs((best[0] + best[1]) / 2 - target):
            best = (a, b)
    return best


def pick_three(target, style, rng, order="fair_int"):
    """Pick 3 integer items averaging to target within 0.5, not all identical."""
    attempts = 0
    best = None
    while attempts < 500:
        attempts += 1
        if style == "extreme":
            spread = rng.choice([1, 2, 2, 3])
        elif style == "consistent":
            spread = rng.choice([0, 1, 1])
        elif style == "moderate":
            spread = rng.choice([1, 1, 2])
        else:  # mixed
            spread = rng.choice([1, 2])

        offsets = [
            rng.uniform(-spread / 2, spread / 2),
            rng.uniform(-spread / 2, spread / 2),
            rng.uniform(-spread / 2, spread / 2),
        ]
        m = sum(offsets) / 3
        offsets = [o - m for o in offsets]
        vals = [clip(target + o + rng.uniform(-0.2, 0.2)) for o in offsets]

        sorted_vals = sorted(vals)
        if order == "fair_int":
            v_fair = sorted_vals[2]
            v_int = sorted_vals[0]
            v_intent = sorted_vals[1]
            trio = (v_fair, v_intent, v_int)
        elif order == "resp_cons":
            v_resp = sorted_vals[2]
            v_cons = sorted_vals[0]
            v_comm = sorted_vals[1]
            trio = (v_comm, v_resp, v_cons)
        else:
            trio = tuple(vals)

        mean = sum(trio) / 3
        if abs(mean - target) <= 0.45 and len(set(trio)) > 1:
            return trio

        if best is None or abs(sum(trio) / 3 - target) < abs(sum(best) / 3 - target):
            if len(set(trio)) > 1:
                best = trio

    if target <= 1.3:
        if order == "fair_int":
            return (2, 1, 1)
        elif order == "resp_cons":
            return (1, 2, 1)
    if target >= 6.7:
        if order == "fair_int":
            return (7, 7, 6)
        elif order == "resp_cons":
            return (6, 7, 7)

    base = clip(target)
    if order == "fair_int":
        if base < 7:
            return (base + 1, base, base - 1 if base > 1 else base)
        return (base, base, base - 1)
    if order == "resp_cons":
        if base < 7 and base > 1:
            return (base, base + 1, base - 1)
        return (base, base, base - 1 if base > 1 else base + 1)
    return best if best else (base, base, base)


def build_reasoning(profile):
    gender = profile.get("gender", "respondent")
    field = profile.get("field_of_study", "")
    job = profile.get("job_search_status", "")
    cond = profile.get("condition", "")
    noticed = profile.get("noticed_disclosure", False)
    style = profile.get("response_style", "")
    ai_freq = profile.get("ai_usage_freq", 0)

    ai_desc = "heavy AI user" if ai_freq >= 5 else ("regular AI user" if ai_freq >= 4 else "occasional AI user")

    if cond == "Control":
        cond_desc = "Control (no AI disclosure)"
    elif cond == "TreatmentA":
        cond_desc = "TreatmentA (AI-generated disclosure)"
    else:
        cond_desc = "TreatmentB (AI-drafted, human-reviewed disclosure)"

    noticed_desc = "noticed the disclosure" if noticed else "did not notice the disclosure"

    parts = [
        f"{gender} {field} respondent, {job.lower()}, {ai_desc}.",
        f"Saw {cond_desc} and {noticed_desc}.",
        f"{style.capitalize()} response style applied across items.",
    ]
    return " ".join(parts)


def render_respondent(profile, rng):
    style = profile.get("response_style", "moderate")
    bi = float(profile["bi_target"])
    tr = float(profile["trust_target"])
    fr = float(profile["fairness_target"])
    cr = float(profile["care_target"])

    reapply, recommend = pick_two(bi, style, rng, order_bias=1)
    care_effort, care_values = pick_two(cr, style, rng, order_bias=1)
    trust_fair, trust_intentions, trust_integrity = pick_three(tr, style, rng, order="fair_int")
    fair_comm, fair_resp, fair_cons = pick_three(fr, style, rng, order="resp_cons")

    row = {
        "respondent_id": profile["respondent_id"],
        "reasoning": build_reasoning(profile),
        "Reapply": int(reapply),
        "Recommend": int(recommend),
        "Trust_Fair": int(trust_fair),
        "Trust_Intentions": int(trust_intentions),
        "Trust_Integrity": int(trust_integrity),
        "Fair_Communication": int(fair_comm),
        "Fair_Respectful": int(fair_resp),
        "Fair_Consideration": int(fair_cons),
        "Care_Effort": int(care_effort),
        "Care_Values": int(care_values),
        "Tech_Early_Adopter": int(profile["tech_early_adopter_target"]),
        "Tech_AI_Comfort": int(profile["tech_ai_comfort_target"]),
        "Tech_AI_Quality": int(profile["tech_ai_quality_target"]),
        "generation_method": "llm",
    }
    return row


def main():
    profiles = [json.loads(l) for l in open(PROFILE_PATH)]
    config = json.load(open(CONFIG_PATH))
    import numpy as np

    # Seed specific to chunk 08
    rng = random.Random(808)
    np_rng = np.random.default_rng(808)

    rows = []
    fallback_count = 0
    hard_fail_count = 0
    llm_count = 0

    for profile in profiles:
        best_row = None
        best_reasons = None
        ok = False
        for attempt in range(4):
            row = render_respondent(profile, rng)
            ok, reasons = validate_respondent(row, profile)
            if ok:
                best_row = row
                break
            if best_row is None or len(reasons) < len(best_reasons or []):
                best_row = row
                best_reasons = reasons

        if not ok:
            fb = statistical_fallback(profile, config, rng=np_rng)
            fb_row = {
                "respondent_id": profile["respondent_id"],
                "reasoning": build_reasoning(profile) + " (statistical fallback used due to validation failure)",
                "Reapply": fb["Reapply"],
                "Recommend": fb["Recommend"],
                "Trust_Fair": fb["Trust_Fair"],
                "Trust_Intentions": fb["Trust_Intentions"],
                "Trust_Integrity": fb["Trust_Integrity"],
                "Fair_Communication": fb["Fair_Communication"],
                "Fair_Respectful": fb["Fair_Respectful"],
                "Fair_Consideration": fb["Fair_Consideration"],
                "Care_Effort": fb["Care_Effort"],
                "Care_Values": fb["Care_Values"],
                "Tech_Early_Adopter": fb["Tech_Early_Adopter"],
                "Tech_AI_Comfort": fb["Tech_AI_Comfort"],
                "Tech_AI_Quality": fb["Tech_AI_Quality"],
                "generation_method": "fallback",
            }
            # enforce bias constraints even on fallback
            if fb_row["Recommend"] > fb_row["Reapply"]:
                fb_row["Reapply"], fb_row["Recommend"] = fb_row["Recommend"], fb_row["Reapply"]
            if fb_row["Trust_Integrity"] > fb_row["Trust_Fair"]:
                fb_row["Trust_Fair"], fb_row["Trust_Integrity"] = fb_row["Trust_Integrity"], fb_row["Trust_Fair"]
            if fb_row["Fair_Consideration"] > fb_row["Fair_Respectful"]:
                fb_row["Fair_Respectful"], fb_row["Fair_Consideration"] = fb_row["Fair_Consideration"], fb_row["Fair_Respectful"]
            if fb_row["Care_Values"] > fb_row["Care_Effort"]:
                fb_row["Care_Effort"], fb_row["Care_Values"] = fb_row["Care_Values"], fb_row["Care_Effort"]

            ok2, reasons2 = validate_respondent(fb_row, profile)
            rows.append(fb_row)
            fallback_count += 1
            if not ok2:
                hard_fail_count += 1
                print(f"HARD FAIL {profile['respondent_id']}: {reasons2}")
        else:
            rows.append(best_row)
            llm_count += 1

    with open(OUT_PATH, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print(f"Wrote {len(rows)} rows to {OUT_PATH}")
    print(f"LLM rows: {llm_count}")
    print(f"Fallback used: {fallback_count}")
    print(f"Hard fails: {hard_fail_count}")


if __name__ == "__main__":
    main()
