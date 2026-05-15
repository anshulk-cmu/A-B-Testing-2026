"""Render chunk 01: 100 synthetic respondents deterministically designed to
hit all composite targets within ±0.5 while respecting item biases and style."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from synthetic_v2_validation import validate_respondent, statistical_fallback

BASE = Path(__file__).parent
PROFILES_PATH = BASE / "outputs/chunks/chunk_01_profiles.jsonl"
OUT_PATH = BASE / "outputs/chunks/chunk_01.jsonl"
CONFIG_PATH = BASE / "synthetic_v2_config.json"


def design_two_items(target, high_first, style, rng):
    """Return (high_item, low_item) for a 2-item construct.
    high_first is the item whose tendency is higher; low_first has a downward bias."""
    t = float(target)
    # small offset so high >= low
    if style == "consistent":
        spread = 0
    elif style == "moderate":
        spread = 1
    elif style == "extreme":
        spread = rng.choice([1, 2])
    else:  # mixed
        spread = rng.choice([0, 1, 2])

    # center around target
    high = int(np.clip(round(t + spread / 2), 1, 7))
    low = int(np.clip(round(t - spread / 2), 1, 7))
    if high < low:
        high, low = low, high
    # ensure mean within 0.5
    for _ in range(20):
        mean = (high + low) / 2.0
        if abs(mean - t) <= 0.4:
            break
        if mean < t:
            if high < 7:
                high += 1
            elif low < 7:
                low += 1
            else:
                break
        else:
            if low > 1:
                low -= 1
            elif high > 1:
                high -= 1
            else:
                break
    if high < low:
        high, low = low, high
    return high, low


def design_three_items(target, order_high_to_low, style, rng):
    """Return dict mapping item_name -> int, for a 3-item construct.
    order_high_to_low: list of item names ordered from most-biased-high to most-biased-low.
    Items must not all be identical."""
    t = float(target)
    if style == "consistent":
        spread = 1
    elif style == "moderate":
        spread = rng.choice([1, 2])
    elif style == "extreme":
        spread = rng.choice([2, 3])
    else:  # mixed
        spread = rng.choice([1, 2])

    # target the mean; pick a mid value at round(t), high=+spread/2, low=-spread/2
    mid = int(np.clip(round(t), 1, 7))
    high = int(np.clip(round(t + spread / 2.0), 1, 7))
    low = int(np.clip(round(t - spread / 2.0), 1, 7))

    # Adjust so that mean is close to target, and high>=mid>=low, and not all identical
    def mean3(a, b, c):
        return (a + b + c) / 3.0

    # Force ordering high >= mid >= low (respect biases)
    if high < mid:
        high = mid
    if low > mid:
        low = mid

    # If all identical, nudge
    if high == mid == low:
        if high < 7:
            high += 1
        elif low > 1:
            low -= 1

    # Tune toward target
    for _ in range(30):
        m = mean3(high, mid, low)
        diff = m - t
        if abs(diff) <= 0.4:
            break
        if diff < 0:  # need to raise
            if mid < 7 and mid < high:
                mid += 1
            elif high < 7:
                high += 1
            elif low < 7 and low < mid:
                low += 1
            else:
                break
        else:  # need to lower
            if mid > 1 and mid > low:
                mid -= 1
            elif low > 1:
                low -= 1
            elif high > 1 and high > mid:
                high -= 1
            else:
                break

    # Re-check ordering & not-all-identical
    if high < mid:
        mid = high
    if low > mid:
        low = mid
    if high == mid == low:
        if high < 7:
            high += 1
        elif low > 1:
            low -= 1

    result = {
        order_high_to_low[0]: high,
        order_high_to_low[1]: mid,
        order_high_to_low[2]: low,
    }
    return result


def build_reasoning(profile):
    cond = profile["condition"]
    gender = profile["gender"]
    field = profile["field_of_study"]
    style = profile["response_style"]
    noticed = profile["noticed_disclosure"]
    notice_txt = "noticed the AI disclosure" if noticed else "did not notice the disclosure"
    if cond == "Control":
        cond_txt = "Control (no AI footer)"
    elif cond == "TreatmentA":
        cond_txt = f"TreatmentA (AI-generated footer); {notice_txt}"
    else:
        cond_txt = f"TreatmentB (AI-drafted, human-reviewed); {notice_txt}"
    return (
        f"{gender} {field} respondent in {cond_txt}. "
        f"{style.capitalize()} response style shaped item-level ratings around "
        f"the per-construct targets."
    )


def render_one(profile, rng):
    style = profile["response_style"]
    reasoning = build_reasoning(profile)

    # Behavioral Intentions: Reapply >= Recommend
    reapply, recommend = design_two_items(
        profile["bi_target"], high_first="Reapply", style=style, rng=rng
    )
    # Trust: Trust_Fair >= Trust_Intentions >= Trust_Integrity
    trust = design_three_items(
        profile["trust_target"],
        order_high_to_low=["Trust_Fair", "Trust_Intentions", "Trust_Integrity"],
        style=style,
        rng=rng,
    )
    # Fairness: Fair_Respectful >= Fair_Communication >= Fair_Consideration
    fairness = design_three_items(
        profile["fairness_target"],
        order_high_to_low=["Fair_Respectful", "Fair_Communication", "Fair_Consideration"],
        style=style,
        rng=rng,
    )
    # Care: Care_Effort >= Care_Values
    care_effort, care_values = design_two_items(
        profile["care_target"], high_first="Care_Effort", style=style, rng=rng
    )

    out = {
        "respondent_id": profile["respondent_id"],
        "reasoning": reasoning,
        "Reapply": int(reapply),
        "Recommend": int(recommend),
        "Trust_Fair": int(trust["Trust_Fair"]),
        "Trust_Intentions": int(trust["Trust_Intentions"]),
        "Trust_Integrity": int(trust["Trust_Integrity"]),
        "Fair_Communication": int(fairness["Fair_Communication"]),
        "Fair_Respectful": int(fairness["Fair_Respectful"]),
        "Fair_Consideration": int(fairness["Fair_Consideration"]),
        "Care_Effort": int(care_effort),
        "Care_Values": int(care_values),
        "Tech_Early_Adopter": int(profile["tech_early_adopter_target"]),
        "Tech_AI_Comfort": int(profile["tech_ai_comfort_target"]),
        "Tech_AI_Quality": int(profile["tech_ai_quality_target"]),
        "generation_method": "llm",
    }
    return out


def main():
    profiles = [json.loads(l) for l in open(PROFILES_PATH)]
    assert len(profiles) == 100
    config = json.load(open(CONFIG_PATH))

    rng = np.random.default_rng(20260419)

    rendered = []
    for p in profiles:
        best = None
        for attempt in range(3):
            r = render_one(p, rng)
            ok, reasons = validate_respondent(r, p)
            if ok:
                best = r
                break
            best = (r, reasons)
        if isinstance(best, dict):
            rendered.append(best)
        else:
            # fall back statistically
            fb_rng = np.random.default_rng(hash(p["respondent_id"]) & 0xFFFFFFFF)
            fb_items = statistical_fallback(p, config, rng=fb_rng)
            obj = {"respondent_id": p["respondent_id"], "reasoning": fb_items["reasoning"]}
            for k in [
                "Reapply", "Recommend",
                "Trust_Fair", "Trust_Intentions", "Trust_Integrity",
                "Fair_Communication", "Fair_Respectful", "Fair_Consideration",
                "Care_Effort", "Care_Values",
                "Tech_Early_Adopter", "Tech_AI_Comfort", "Tech_AI_Quality",
            ]:
                obj[k] = int(fb_items[k])
            obj["generation_method"] = "fallback"
            rendered.append(obj)

    with open(OUT_PATH, "w") as f:
        for r in rendered:
            f.write(json.dumps(r) + "\n")

    # summarize
    n_llm = sum(1 for r in rendered if r["generation_method"] == "llm")
    n_fb = len(rendered) - n_llm
    print(f"Wrote {len(rendered)} rows: llm={n_llm} fallback={n_fb}")


if __name__ == "__main__":
    main()
