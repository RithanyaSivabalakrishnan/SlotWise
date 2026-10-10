import pandas as pd

logistics = pd.read_csv("ml/data/raw/Delivery_Logistics.csv")

col = "delivery_time_hours"
print("Unique values (first 50):")
print(logistics[col].dropna().astype(str).unique()[:50])

print("\nValue counts (top 30):")
print(logistics[col].value_counts().head(30))

print("\nSample of problematic-looking values:")
print(logistics[~logistics[col].astype(str).str.replace(".", "", 1).str.isdigit()].head(20))