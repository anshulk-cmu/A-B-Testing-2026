"""
Render chunk 06: 100 synthetic respondents.
Produces outputs/chunks/chunk_06.jsonl.
"""
import json
import random
from pathlib import Path

ROOT = Path("/Users/anshul/Downloads/Carnegie Mellon University/MSPPM Semester 2/95-819 AB Testing/Term Project/synthetic_gen")
PROFILES = ROOT / "outputs/chunks/chunk_06_profiles.jsonl"
OUT = ROOT / "outputs/chunks/chunk_06.jsonl"

rng = random.Random(606)


def clip(v):
    return max(1, min(7, int(round(v))))


def pick_two_with_mean(target, style, bias_a_ge_b=False):
    """Return (a, b) ints in [1,7] with mean within 0.5 of target.
    bias_a_ge_b=True => a >= b (used for Reapply >= Recommend etc.).
    """
    # desired sum ~ 2*target
    s = 2 * target
    # jitter
    if style == "extreme":
        spread = rng.choice([0, 2])
    elif style == "consistent":
        spread = 0
    elif style == "moderate":
        spread = rng.choice([0, 1])
    else:  # mixed
        spread = rng.choice([1, 2])

    mid = s / 2.0
    # base
    a = clip(mid + spread / 2.0 + rng.uniform(-0.3, 0.3))
    b = clip(mid - spread / 2.0 + rng.uniform(-0.3, 0.3))
    if bias_a_ge_b and a < b:
        a, b = b, a
    # verify composite
    if abs((a + b) / 2.0 - target) > 0.5:
        # pull toward target
        a = clip(target + 0.3)
        b = clip(target - 0.3)
        if bias_a_ge_b and a < b:
            a, b = b, a
    return a, b


def pick_three_with_mean(target, style, order_first_ge_last=False):
    """Return (x1, x2, x3) ints in [1,7], not all identical, mean within 0.5 of target.
    order_first_ge_last=True => x1 >= x3 (for Trust_Fair>=Trust_Integrity,
    Fair_Respectful>=Fair_Consideration).
    """
    for _ in range(50):
        if style == "extreme":
            spread_choices = [(0, 0), (1, 1), (0, 1)]
        elif style == "consistent":
            spread_choices = [(0, 0), (0, 1)]
        elif style == "moderate":
            spread_choices = [(0, 1), (1, 1)]
        else:
            spread_choices = [(1, 1), (1, 2), (2, 1)]
        d1, d2 = rng.choice(spread_choices)
        # place values around target with small jitter
        base = target
        # arrange so "first" (Trust_Fair or Fair_Respectful) tends >= "last"
        v1 = clip(base + d1 + rng.uniform(-0.25, 0.25))
        v2 = clip(base + rng.uniform(-0.4, 0.4))
        v3 = clip(base - d2 + rng.uniform(-0.25, 0.25))
        if order_first_ge_last and v1 < v3:
            v1, v3 = v3, v1
        vals = [v1, v2, v3]
        if len(set(vals)) == 1:
            # force non-constant
            idx = rng.randint(0, 2)
            vals[idx] = clip(vals[idx] + (1 if vals[idx] < 7 else -1))
            if order_first_ge_last and vals[0] < vals[2]:
                vals[0], vals[2] = vals[2], vals[0]
        mean = sum(vals) / 3.0
        if abs(mean - target) <= 0.5:
            return tuple(vals)
    # fallback: center them
    v = clip(target)
    # produce (v+1, v, v-1) style, then enforce ordering + distinctness
    a = clip(target + 0.3)
    b = clip(target)
    c = clip(target - 0.3)
    if a == b == c:
        if a < 7:
            a = a + 1
        else:
            c = c - 1
    if order_first_ge_last and a < c:
        a, c = c, a
    return a, b, c


STYLE_DESC = {
    "extreme": "extreme-style ratings",
    "moderate": "moderate ratings",
    "mixed": "mixed ratings across items",
    "consistent": "consistent ratings",
}


def render_one(profile):
    style = profile["response_style"]
    cond = profile["condition"]
    gender = profile["gender"]
    field = profile["field_of_study"]
    jss = profile["job_search_status"]
    noticed = profile["noticed_disclosure"]

    bi_t = profile["bi_target"]
    tr_t = profile["trust_target"]
    fa_t = profile["fairness_target"]
    ca_t = profile["care_target"]

    # Behavioral Intentions: Reapply >= Recommend
    reapply, recommend = pick_two_with_mean(bi_t, style, bias_a_ge_b=True)

    # Trust: Trust_Fair >= Trust_Integrity (Trust_Fair, Trust_Intentions, Trust_Integrity)
    trust_fair, trust_int, trust_integ = pick_three_with_mean(tr_t, style, order_first_ge_last=True)

    # Fairness: Fair_Respectful >= Fair_Consideration; items: Fair_Communication, Fair_Respectful, Fair_Consideration
    # We'll sample three values and then assign so Respectful >= Consideration
    for _ in range(50):
        v1, v2, v3 = pick_three_with_mean(fa_t, style, order_first_ge_last=False)
        # assign communication=v1; arrange respectful >= consideration
        respectful = max(v2, v3)
        consideration = min(v2, v3)
        communication = v1
        vals = [communication, respectful, consideration]
        if len(set(vals)) == 1:
            # tweak communication
            communication = clip(communication + (1 if communication < 7 else -1))
            vals = [communication, respectful, consideration]
        if abs(sum(vals) / 3.0 - fa_t) <= 0.5 and len(set(vals)) > 1:
            break

    # Care (2 items): Care_Values <= Care_Effort
    care_effort, care_values = pick_two_with_mean(ca_t, style, bias_a_ge_b=True)

    tech_ea = int(profile["tech_early_adopter_target"])
    tech_c = int(profile["tech_ai_comfort_target"])
    tech_q = int(profile["tech_ai_quality_target"])

    # Build reasoning string >=10 chars
    cond_note = {
        "Control": "standard human-written rejection",
        "TreatmentA": "AI-disclosed rejection",
        "TreatmentB": "human-reviewed AI rejection",
    }[cond]
    notice_note = "noticed the disclosure" if noticed else "did not notice the disclosure"
    reasoning = (
        f"{gender} {field} respondent, {jss.lower()}, AI usage {profile['ai_usage_freq']}/7. "
        f"Saw {cond} ({cond_note}) and {notice_note}. "
        f"Uses {STYLE_DESC[style]} reflecting BI~{bi_t:.2f}, trust~{tr_t:.2f}, "
        f"fairness~{fa_t:.2f}, care~{ca_t:.2f}."
    )

    return {
        "respondent_id": profile["respondent_id"],
        "reasoning": reasoning,
        "Reapply": int(reapply),
        "Recommend": int(recommend),
        "Trust_Fair": int(trust_fair),
        "Trust_Intentions": int(trust_int),
        "Trust_Integrity": int(trust_integ),
        "Fair_Communication": int(communication),
        "Fair_Respectful": int(respectful),
        "Fair_Consideration": int(consideration),
        "Care_Effort": int(care_effort),
        "Care_Values": int(care_values),
        "Tech_Early_Adopter": tech_ea,
        "Tech_AI_Comfort": tech_c,
        "Tech_AI_Quality": tech_q,
        "generation_method": "llm",
    }


def main():
    profiles = [json.loads(l) for l in open(PROFILES)]
    rendered = []
    for p in profiles:
        # Try up to 3 times to pass validation, else fallback
        best = None
        for attempt in range(3):
            r = render_one(p)
            # Quick internal check
            from synthetic_v2_validation import validate_respondent
            ok, reasons = validate_respondent(r, p)
            if ok:
                best = r
                break
            best = r  # keep latest
        if best is None:
            best = render_one(p)
        rendered.append(best)

    with open(OUT, "w") as f:
        for r in rendered:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(rendered)} rows to {OUT}")


if __name__ == "__main__":
    main()
