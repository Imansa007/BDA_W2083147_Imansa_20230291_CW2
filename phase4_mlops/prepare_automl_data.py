"""
Phase 4.1 - Prepare the AutoML training and test files from ORIGINAL Kaggle observations.

Brief 4.1: up to 10,000 original observations; label PurchaseIntent; features
ProductCategory, ProductBrand, ProductPrice, CustomerAge, CustomerGender,
PurchaseFrequency, CustomerSatisfaction; exclude the target and row IDs; use a
suitable group-aware or chronological validation split.

Split choice (documented for the report):
  - Group-aware by ProductID, seed 42, 80% train / 20% test. In this dataset each
    ProductID appears once, so no product can leak between train and test.
  - Not chronological: the dataset has no native timestamp (event_timestamp in Silver
    is generated), so a time split would only follow file order.
  - ProductID is used ONLY to make the split and is dropped from both output files.

Input : data/silver_export.csv (native Kaggle columns are retained in Silver)
Output: data/automl/train/ and data/automl/test/  (git-ignored data), each holding the
        CSV plus an MLTable file, the folder format Azure ML Studio's "Table (mltable)"
        data asset expects

        outputs/automl_data_summary.json                             (counts, committed)
"""
import json
import random
from pathlib import Path

import pandas as pd

SEED, TEST_SHARE = 42, 0.20
FEATURES = ["ProductCategory", "ProductBrand", "ProductPrice", "CustomerAge",
            "CustomerGender", "PurchaseFrequency", "CustomerSatisfaction"]
LABEL, GROUP = "PurchaseIntent", "ProductID"

df = pd.read_csv("data/silver_export.csv")
missing = [c for c in FEATURES + [LABEL, GROUP] if c not in df.columns]
if missing:
    raise SystemExit(f"Missing native columns in Silver export: {missing}")
df = df[[GROUP] + FEATURES + [LABEL]].dropna()

# Group-aware split: shuffle the distinct ProductIDs once with a fixed seed
groups = sorted(df[GROUP].astype(str).unique())
random.Random(SEED).shuffle(groups)
test_groups = set(groups[: round(len(groups) * TEST_SHARE)])
is_test = df[GROUP].astype(str).isin(test_groups)
train, test = df[~is_test], df[is_test]

MLTABLE = """paths:
  - file: ./{name}
transformations:
  - read_delimited:
      delimiter: ','
      encoding: 'utf8'
      header: all_files_same_headers
"""
for part_name, part in [("train", train), ("test", test)]:
    folder = Path("data/automl") / part_name
    folder.mkdir(parents=True, exist_ok=True)
    csv_name = f"automl_{part_name}.csv"
    part[FEATURES + [LABEL]].to_csv(folder / csv_name, index=False)
    (folder / "MLTable").write_text(MLTABLE.format(name=csv_name))


def balance(part):
    counts = part[LABEL].value_counts().sort_index()
    return {"rows": int(len(part)), "label_0": int(counts.get(0, 0)),
            "label_1": int(counts.get(1, 0)), "positive_rate": round(float(part[LABEL].mean()), 4)}


summary = {
    "source": "data/silver_export.csv (native Kaggle columns)",
    "original_rows": int(len(df)),
    "distinct_product_ids": int(df[GROUP].nunique()),
    "max_rows_per_product_id": int(df[GROUP].value_counts().max()),
    "split": f"group-aware by {GROUP}, seed {SEED}, test share {TEST_SHARE}",
    "product_ids_in_both_sets": len(set(train[GROUP].astype(str)) & set(test[GROUP].astype(str))),
    "features": FEATURES, "label": LABEL, "excluded": [GROUP, "all derived/generated columns"],
    "all": balance(df), "train": balance(train), "test": balance(test),
}
Path("outputs").mkdir(exist_ok=True)
Path("outputs/automl_data_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
