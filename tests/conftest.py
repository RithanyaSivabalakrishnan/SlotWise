"""
Use the full dataset when it exists, otherwise the small sample stored in Git.
This runs before any test module is imported, so they all see the same file.
"""

from pathlib import Path

import ml.config as config

SAMPLE_FILE = Path(__file__).parent / "data" / "sample_choice_events.parquet"
USING_SAMPLE = not config.FINAL_DATASET_FILE.exists()
if USING_SAMPLE:
    config.FINAL_DATASET_FILE = SAMPLE_FILE


def pytest_report_header():
    return f"SlotWise data: {'3,000-order sample' if USING_SAMPLE else 'full dataset'}"
