import pandas as pd

df = pd.read_csv("results.csv")

df["artificial_score"] = df.apply(
    lambda r: r["confidence"] if r["prediction"] == "artificial" else 1 - r["confidence"],
    axis=1,
)

print(df.groupby("truth")["artificial_score"].describe().round(3))