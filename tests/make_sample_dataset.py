"""Rebuild the 3,000-order test sample from the full dataset: python -m tests.make_sample_dataset"""

import pandas as pd

from ml.config import FINAL_DATASET_FILE, RANDOM_SEED
from tests.conftest import SAMPLE_FILE

N_ORDERS = 3000

if __name__ == "__main__":
    df = pd.read_parquet(FINAL_DATASET_FILE)
    order_ids = df["order_id"].drop_duplicates().sample(N_ORDERS, random_state=RANDOM_SEED)
    sample = df[df["order_id"].isin(order_ids)].reset_index(drop=True)
    sample.to_parquet(SAMPLE_FILE, index=False)
    print(f"Saved {len(sample):,} rows to {SAMPLE_FILE}")
