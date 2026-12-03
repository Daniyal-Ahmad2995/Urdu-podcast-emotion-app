# Urdu Podcast Emotion Analyzer

Streamlit app for the Deep Learning course project (Phase 2, Task 5).

Upload the CSV of a transcribed podcast episode with at least the columns `start_s` and `transcript`.
For every clip the app predicts one of 12 emotions and shows:

- a table of predictions (downloadable as CSV),
- the share of each emotion in every 5-minute bin (heatmap and trend lines),
- a per-clip emotion timeline.

**Model:** `intfloat/multilingual-e5-base` sentence embeddings (mean pooling) + a PyTorch MLP trained on
human-reviewed labels. Only the classifier weights are stored in this repository (`model/best_emotion_model.pt`,
about 2 MB); the encoder is downloaded from the Hugging Face Hub on the first run and cached.

This repository contains code and model weights only. No project data, audio or labels are included.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
