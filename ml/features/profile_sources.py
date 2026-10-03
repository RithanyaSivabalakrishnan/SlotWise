import json

import pandas as pd

from ml.config import (
    ECOM_FILE,
    LOGISTICS_FILE,
    XY_FILE,
    TW_FILE,
    DATA_PROCESSED,
)

PROFILE_PATH = DATA_PROCESSED / "source_profiles.json"


def profile_dataframe(df: pd.DataFrame, name: str) -> dict:
    profile = {
        "dataset": name,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": df.isna().sum().astype(int).to_dict(),
        "unique_counts": df.nunique(dropna=True).astype(int).to_dict(),
    }

    datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns
    profile["datetime_ranges"] = {
        c: {
            "min": str(df[c].min()),
            "max": str(df[c].max()),
        }
        for c in datetime_cols
    }

    numeric_cols = df.select_dtypes(include="number").columns
    profile["numeric_summary"] = {
        c: {
            "min": float(df[c].min()),
            "median": float(df[c].median()),
            "max": float(df[c].max()),
        }
        for c in numeric_cols
    }

    return profile


def main() -> None:
    ecom = pd.read_csv(ECOM_FILE)
    logistics = pd.read_csv(LOGISTICS_FILE)
    xy = pd.read_excel(XY_FILE)
    tw = pd.read_excel(TW_FILE)

    for df in (ecom, logistics):
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].astype(str).str.strip()

    for df in (ecom, logistics):
        for col in df.columns:
            if "date" in col.lower():
                df[col] = pd.to_datetime(df[col], errors="coerce")

    profiles = [
        profile_dataframe(ecom, "ecom_shipping"),
        profile_dataframe(logistics, "delivery_logistics"),
        profile_dataframe(xy, "zenodo_xy"),
        profile_dataframe(tw, "zenodo_tw"),
    ]

    with open(PROFILE_PATH, "w") as f:
        json.dump(profiles, f, indent=2)

    print(f"Saved source profiles to {PROFILE_PATH}")


if __name__ == "__main__":
    main()