# Synthetic or Real?

For my final a built a Streamlit app that tests whether a person, or an AI detector, can tell a real photograph from an AI-generated image.

![Game screen](docs/game.png)

## Overview

As generated images become harder to spot, AI detectors are often presented as the answer. This project puts one to the test. Users can upload any image for a verdict, or play a game where they guess first and then see how the model did on the same image.

## The model

I used the [`Smogy/SMOGY-Ai-images-detector`](https://huggingface.co/Smogy/SMOGY-Ai-images-detector) which is an image classifier on Hugging Face. It is a fine-tune version of `Organika/sdxl-detector` and was trained on more than 50,000 real and AI-generated images gathered from Reddit, Kaggle and public domain collections. It labels an image as `artificial` or `human` with a confidence score. Its authors report about 98% accuracy on their own test split.

## The data

The data I used came from [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) (Bird & Lotfi, 2023) and contains 120,000 images: 60,000 real photos from CIFAR-10 and 60,000 synthetic equivalents generated with Stable Diffusion 1.4. All images are 32×32 pixels.

I also added 20 images of my own. 10 of the photos are ones from pintrest and then I made similar copies of them on firefly using the google ai model to generate.

## Process

1. I tested the model on a single photo to confirm it ran and to learn its output labels.
2. I then evaluated it on CIFAKE (`evaluate.py`): 500 random test images, 250 real and 250 fake.
3. I then checked its confidence scores (`check_scores.py`) to see if a different cutoff would help. It would not: both real and fake images scored a median of 1.0 "artificial."
4. After that I built a game pool (`make_game_pool.py`): 20 CIFAKE images and 20 of my own, with a labels file.
5. After building it I also evaluated the pool (`evaluate_pool.py`) to compare old, low-resolution images with modern ones.
6. Lastly I built the Streamlit app (`app.py`) with three tabs: a guessing game, an upload tool and an about page with the results.

## Results

On CIFAKE (500 images), the model caught 99.6% of AI images but correctly identified only 3.6% of real images. On my modern images (20 images), it caught 30% of AI images and correctly identified 90% of real images.

The model fails in opposite directions depending on the data. On CIFAKE it calls almost everything AI-generated. On recent, high-resolution images it calls almost everything real, missing 7 of my 10 AI images.

To me this suggests the detector responds to image quality (resolution, sharpness, compression) more than to whether an image was actually generated. Low resolution reads as fake, and high resolution reads as real. It was also trained before the generators I used existed, so their output passes as authentic.

In one full game of all 40 images, I scored a 23/40 and the model scored a 22/40. Neither of us did much better than chance.

## Takeaways

A detector that reports 98% accuracy on its own test data can collapse on images from a different source. It is weakest on exactly the images people most need it for: new, realistic outputs from current generators. Detection tools are always trained on yesterday's generators, so their confidence scores should be treated as one piece of evidence, not proof.

## Limitations

The modern image set is small (10 per class), and CIFAKE's tiny images are an extreme case. A fuller study would test more generators and resolutions.

## Running the app

git clone https://github.com/OEckstine/fakeorreal
cd fakeorreal
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py

## Files

app.py: Streamlit app

evaluate.py: Accuracy on 500 CIFAKE test images

check_scores.py: Confidence score distribution by class

make_game_pool.py: Builds the game image set

evaluate_pool.py: Accuracy on CIFAKE vs. modern images

data/game_pool/: 40 game images and labels.csv

results.json, results.csv, pool_results.csv: Evaluation outputs |
