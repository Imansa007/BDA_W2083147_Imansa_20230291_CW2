import glob
import pandas as pd

path = glob.glob("data/raw/*.csv")[0]          # finds your CSV
df = pd.read_csv(path)
print("file:", path)
print("rows:", len(df), "| columns:", df.shape[1])
print("column names:", df.columns.tolist())
print(df.head())
print("PurchaseIntent share of 1s:", round(df["PurchaseIntent"].mean(), 3))