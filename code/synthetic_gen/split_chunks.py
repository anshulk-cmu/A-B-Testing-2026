"""Split synthetic_v2_skeleton.csv into 12 chunks of 100 profiles each, as JSONL."""
import json
from pathlib import Path
import pandas as pd

df = pd.read_csv("outputs/synthetic_v2_skeleton.csv")
assert len(df) == 1200, f"expected 1200, got {len(df)}"

chunks_dir = Path("outputs/chunks")
chunks_dir.mkdir(parents=True, exist_ok=True)

chunk_size = 100
for k in range(12):
    slice_ = df.iloc[k * chunk_size:(k + 1) * chunk_size]
    path = chunks_dir / f"chunk_{k:02d}_profiles.jsonl"
    with open(path, "w") as f:
        for _, row in slice_.iterrows():
            f.write(json.dumps({
                "respondent_id": row["respondent_id"],
                "condition": row["condition"],
                "gender": row["gender"],
                "field_of_study": row["field_of_study"],
                "job_search_status": row["job_search_status"],
                "ai_usage_freq": int(row["ai_usage_freq"]),
                "tech_early_adopter_target": int(row["tech_early_adopter_target"]),
                "tech_ai_comfort_target": int(row["tech_ai_comfort_target"]),
                "tech_ai_quality_target": int(row["tech_ai_quality_target"]),
                "tech_attitude_target": float(row["tech_attitude_target"]),
                "bi_target": float(row["bi_target"]),
                "trust_target": float(row["trust_target"]),
                "fairness_target": float(row["fairness_target"]),
                "care_target": float(row["care_target"]),
                "response_style": row["response_style"],
                "noticed_disclosure": bool(row["noticed_disclosure"]),
            }) + "\n")
    print(f"wrote {path} ({len(slice_)} rows)")

print("\nChunk-level condition distribution:")
for k in range(12):
    slice_ = df.iloc[k * chunk_size:(k + 1) * chunk_size]
    counts = slice_["condition"].value_counts().to_dict()
    print(f"  chunk_{k:02d}: {counts}")
