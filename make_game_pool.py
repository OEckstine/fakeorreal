import shutil
from pathlib import Path

import pandas as pd

POOL = Path("data/game_pool")
N_CIFAKE = 10  
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}

if POOL.exists():
    shutil.rmtree(POOL)
POOL.mkdir(parents=True)

rows = []

results = pd.read_csv("results.csv")
for truth, label in [("artificial", "fake"), ("human", "real")]:
    picks = results[results["truth"] == truth].sample(N_CIFAKE, random_state=42)
    for i, path in enumerate(picks["file"]):
        name = f"cifake_{label}_{i:02d}{Path(path).suffix.lower()}"
        shutil.copy(path, POOL / name)
        rows.append({"filename": name, "label": label, "source": "CIFAKE"})

for label in ["real", "fake"]:
    folder = Path("data/myimages") / label
    if not folder.exists():
        continue
    files = [f for f in sorted(folder.iterdir()) if f.suffix.lower() in IMAGE_TYPES]
    for i, f in enumerate(files):
        name = f"modern_{label}_{i:02d}{f.suffix.lower()}"
        shutil.copy(f, POOL / name)
        rows.append({"filename": name, "label": label, "source": "Modern"})

df = pd.DataFrame(rows)
df.to_csv(POOL / "labels.csv", index=False)
print(df.groupby(["source", "label"]).size())