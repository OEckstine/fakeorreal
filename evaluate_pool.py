import pandas as pd
from pathlib import Path
from PIL import Image
from transformers import pipeline

POOL = Path("data/game_pool")
classifier = pipeline("image-classification", model="Smogy/SMOGY-Ai-images-detector")

df = pd.read_csv(POOL / "labels.csv")
preds = []
for f in df["filename"]:
    top = classifier(Image.open(POOL / f).convert("RGB"))[0]["label"]
    preds.append("fake" if top == "artificial" else "real")

df["model"] = preds
df["correct"] = df["model"] == df["label"]
summary = df.groupby(["source", "label"])["correct"].mean().round(2)
print(summary)
summary.reset_index().to_csv("pool_results.csv", index=False)