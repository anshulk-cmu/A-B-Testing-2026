"""
Step 3 — Aggregation.
Reads chunks/chunk_*.jsonl + skeleton CSV -> produces synthetic_v2.csv/.xlsx.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from synthetic_v2_validation import ITEM_COLS, TECH_COLS, COMPOSITES


def load_rendered(chunks_dir: Path):
    rows = []
    for p in sorted(glob.glob(str(chunks_dir / "chunk_*.jsonl"))):
        if p.endswith("_profiles.jsonl"):
            continue
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
    return rows


def assemble(skeleton_csv: Path, chunks_dir: Path) -> pd.DataFrame:
    skel = pd.read_csv(skeleton_csv)
    rendered_rows = load_rendered(chunks_dir)
    if not rendered_rows:
        raise RuntimeError(f"No rendered rows found under {chunks_dir}")

    rendered = pd.DataFrame(rendered_rows)
    if "respondent_id" not in rendered.columns:
        raise ValueError("rendered chunks missing respondent_id")

    # De-duplicate by respondent_id, keep last occurrence (later = calibration overrides)
    rendered = rendered.drop_duplicates(subset=["respondent_id"], keep="last")

    merged = skel.merge(rendered, on="respondent_id", how="left",
                        suffixes=("", "_rendered"))

    missing = merged[merged[ITEM_COLS[0]].isna()]
    if len(missing) > 0:
        raise RuntimeError(f"{len(missing)} respondents missing rendered items; "
                           f"first: {missing['respondent_id'].head().tolist()}")

    # Cast item columns to int
    for col in ITEM_COLS + TECH_COLS:
        merged[col] = merged[col].astype(int)

    # Composites
    for dv_name, items in COMPOSITES.items():
        merged[dv_name] = merged[items].mean(axis=1).round(4)
    merged["Tech_Attitude"] = merged[TECH_COLS].mean(axis=1).round(4)

    # Metadata renames / derived columns
    merged["group"] = merged["condition"]
    merged["Gender"] = merged["gender"]
    merged["Field_of_Study"] = merged["field_of_study"]
    merged["Job_Search_Status"] = merged["job_search_status"]
    merged["AI_Usage_Freq"] = merged["ai_usage_freq"].astype(int)
    merged["Manip_Pass"] = merged["manip_pass"].astype(int)
    merged["Attn_Pass"] = merged["attn_pass"].astype(int)
    merged["Both_Pass"] = (merged["Manip_Pass"] & merged["Attn_Pass"]).astype(int)
    merged["Response_Style"] = merged["response_style"]
    merged["Reasoning"] = merged.get("reasoning", "")
    merged["Generation_Method"] = merged.get("generation_method", "llm").fillna("llm")

    final_cols = [
        "respondent_id", "group",
        "Gender", "Field_of_Study", "Job_Search_Status", "AI_Usage_Freq",
        "Tech_Early_Adopter", "Tech_AI_Comfort", "Tech_AI_Quality",
        "Manip_Pass", "Attn_Pass", "Both_Pass",
        "Reapply", "Recommend",
        "Trust_Fair", "Trust_Intentions", "Trust_Integrity",
        "Fair_Communication", "Fair_Respectful", "Fair_Consideration",
        "Care_Effort", "Care_Values",
        "Behavioral_Intentions", "Trust", "Perceived_Fairness", "Perceived_Care",
        "Tech_Attitude",
        "Response_Style", "Reasoning", "Generation_Method",
    ]
    out = merged[final_cols].copy()

    # Assertions
    assert len(out) == len(skel), f"Row count mismatch: {len(out)} vs {len(skel)}"
    assert out.isna().sum().sum() == 0, "NaN found in final output"
    for col in ITEM_COLS + TECH_COLS:
        assert pd.api.types.is_integer_dtype(out[col]), f"{col} not int"
        assert out[col].between(1, 7).all(), f"{col} out of range"

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skeleton", default="outputs/synthetic_v2_skeleton.csv")
    ap.add_argument("--chunks-dir", default="outputs/chunks")
    ap.add_argument("--out-csv", default="outputs/synthetic_v2.csv")
    ap.add_argument("--out-xlsx", default="outputs/synthetic_v2.xlsx")
    args = ap.parse_args()

    out = assemble(Path(args.skeleton), Path(args.chunks_dir))
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False, float_format="%.4f")
    out.to_excel(args.out_xlsx, index=False)

    print(f"Wrote {len(out)} rows to {args.out_csv} and {args.out_xlsx}")
    print(f"Generation method counts: {out['Generation_Method'].value_counts().to_dict()}")
    print(f"Group counts: {out['group'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
