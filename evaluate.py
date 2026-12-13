import random
import json
from pathlib import Path

import pandas as pd
from PIL import Image
from transformers import pipeline

MODEL = "Smogy/SMOGY-Ai-images-detector"
DATA_DIR = Path("data/cifake/test")
N_PER_CLASS = 250
random.seed(42)  

LABEL_MAP = {"FAKE": "artificial", "REAL": "human"}

classifier = pipeline("image-classification", model=MODEL)

samples = []
for folder, label in LABEL_MAP.items():
    files = sorted((DATA_DIR / folder).glob("*"))
    for f in random.sample(files, N_PER_CLASS):
        samples.append((f, label))

print(f"Running model on {len(samples)} images...")
images = [Image.open(f).convert("RGB") for f, _ in samples]
predictions = classifier(images, batch_size=16)

rows = []
for (path, truth), pred in zip(samples, predictions):
    top = pred[0]  
    rows.append({
        "file": str(path),
        "truth": truth,
        "prediction": top["label"],
        "confidence": round(top["score"], 4),
        "correct": top["label"] == truth,
    })

df = pd.DataFrame(rows)
df.to_csv("results.csv", index=False)

overall = df["correct"].mean()
fake_acc = df[df["truth"] == "artificial"]["correct"].mean()
real_acc = df[df["truth"] == "human"]["correct"].mean()

summary = {
    "model": MODEL,
    "images_tested": len(df),
    "overall_accuracy": round(overall, 3),
    "accuracy_on_fake": round(fake_acc, 3),
    "accuracy_on_real": round(real_acc, 3),
}
with open("results.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))