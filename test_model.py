from transformers import pipeline
from PIL import Image

classifier = pipeline("image-classification", model="Smogy/SMOGY-Ai-images-detector")

image = Image.open("data/test.jpg").convert("RGB")
result = classifier(image)
print(result)