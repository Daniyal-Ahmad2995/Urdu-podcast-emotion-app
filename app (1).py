"""
Urdu Podcast Emotion Analyzer — Streamlit app (Phase 2, Task 5)

Upload the CSV of a transcribed podcast episode (columns: start_s, transcript). For every clip the app predicts
one of 12 emotions with the best model from Task 2 (multilingual-E5-base embeddings + PyTorch MLP), then shows
a downloadable table, the share of each emotion per 5-minute bin, and a per-clip timeline.

The repository contains only code and the trained classifier weights (model/best_emotion_model.pt).
The text encoder is downloaded from the Hugging Face Hub the first time the app runs and is then cached.
"""
import io
import os
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "best_emotion_model.pt")
GENRE_PATH = os.path.join(os.path.dirname(__file__), "model", "best_genre_model.pt")   # optional
BIN_S = 300                 # 5-minute bins (start_s is in seconds in the project CSVs)
MAX_ROWS = 2000             # protect the free CPU from very large uploads
BATCH = 16
TEXT_COLUMNS = ["transcript", "human_transcript"]   # first one found is used

torch.set_num_threads(max(1, os.cpu_count() or 1))
st.set_page_config(page_title="Urdu Podcast Emotion Analyzer", layout="wide")


# --------------------------------------------------------------------------------------------- model
class EmotionMLP(nn.Module):
    """Same architecture as in the training notebook (Task 2)."""

    def __init__(self, d_in, n_classes, hidden, dropout):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


@st.cache_resource(show_spinner="Loading the emotion model and the text encoder (first run only)…")
def load_models():
    """Loaded once per server process and shared by every user (st.cache_resource)."""
    bundle = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    clf = EmotionMLP(bundle["d_in"], len(bundle["labels"]), bundle["hidden"], bundle["dropout"])
    clf.load_state_dict(bundle["state_dict"])
    clf.eval()
    genre = None
    if os.path.exists(GENRE_PATH):
        gb = torch.load(GENRE_PATH, map_location="cpu", weights_only=False)
        same_encoder = all(gb[k] == bundle[k] for k in ("encoder_hf_name", "encoder_prefix", "pooling", "d_in"))
        if same_encoder:                              # the genre model reuses the emotion model's embeddings
            gclf = EmotionMLP(gb["d_in"], len(gb["labels"]), gb["hidden"], gb["dropout"])
            gclf.load_state_dict(gb["state_dict"])
            genre = (gb, gclf.eval())
    if os.environ.get("APP_FAKE_ENCODER"):          # offline testing hook only
        tok, enc = None, None
    else:
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(bundle["encoder_hf_name"])
        enc = AutoModel.from_pretrained(bundle["encoder_hf_name"]).eval()
    return bundle, clf, tok, enc, genre


@torch.no_grad()
def embed(texts, bundle, tok, enc, progress):
    """Mean-pooled sentence embeddings, exactly as in Part 1 (prefix, max length, pooling)."""
    if enc is None:                                   # offline testing hook only
        rng = np.random.RandomState(0)
        progress.progress(1.0, text="Encoding (test mode)")
        return rng.normal(size=(len(texts), bundle["d_in"])).astype(np.float32)
    texts = [bundle["encoder_prefix"] + t for t in texts]
    order = np.argsort([len(t) for t in texts])[::-1]
    out = np.zeros((len(texts), bundle["d_in"]), dtype=np.float32)
    t0 = time.time()
    for b in range(0, len(texts), BATCH):
        idx = order[b:b + BATCH]
        x = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=bundle["max_len"],
                return_tensors="pt")
        h = enc(**x).last_hidden_state
        if bundle["pooling"] == "cls":
            v = h[:, 0]
        else:
            m = x["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1).clamp(min=1)
        out[idx] = v.numpy()
        done = min(b + BATCH, len(texts))
        progress.progress(done / len(texts), text=f"Encoding clips: {done}/{len(texts)} ({time.time() - t0:.0f}s)")
    return out


@torch.no_grad()
def classify(emb, bundle, clf):
    x = (emb - bundle["scaler_mean"]) / bundle["scaler_scale"]
    proba = torch.softmax(clf(torch.tensor(x, dtype=torch.float32)), 1).numpy()
    return proba


# --------------------------------------------------------------------------------------------- input checks
def read_and_check(uploaded):
    """Returns (dataframe, text_column, messages) or raises ValueError with a user-friendly message."""
    raw = uploaded.getvalue()
    df = None
    for enc in ("utf-8", "utf-8-sig", "cp1256"):
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=enc)
            break
        except UnicodeDecodeError:
            continue
        except Exception as e:                        # not a CSV at all
            raise ValueError(f"The file could not be read as a CSV ({e}).")
    if df is None:
        raise ValueError("The file encoding is not supported. Please save the CSV as UTF-8.")
    df.columns = [str(c).strip() for c in df.columns]

    missing = []
    if "start_s" not in df.columns:
        missing.append("`start_s`")
    text_col = next((c for c in TEXT_COLUMNS if c in df.columns), None)
    if text_col is None:
        missing.append("`transcript`")
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}. "
                         f"Columns found in your file: {', '.join(map(str, df.columns)) or 'none'}.")
    if len(df) == 0:
        raise ValueError("The CSV has no rows.")
    if len(df) > MAX_ROWS:
        raise ValueError(f"The CSV has {len(df)} rows; this free demo accepts at most {MAX_ROWS} clips per episode.")

    notes = []
    df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
    bad_time = df["start_s"].isna() | (df["start_s"] < 0)
    if bad_time.any():
        notes.append(f"{int(bad_time.sum())} row(s) had a missing or invalid `start_s` and were removed.")
        df = df[~bad_time]
    df[text_col] = df[text_col].fillna("").astype(str).str.strip()
    empty = df[text_col].eq("")
    if empty.any():
        notes.append(f"{int(empty.sum())} row(s) had an empty transcript and were removed.")
        df = df[~empty]
    if len(df) == 0:
        raise ValueError("No usable rows are left after removing rows without `start_s` or transcript.")
    return df.sort_values("start_s").reset_index(drop=True), text_col, notes


def mmss(seconds):
    s = int(round(seconds))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


# --------------------------------------------------------------------------------------------- UI
st.title("Urdu Podcast Emotion Analyzer")
st.caption("Upload a transcribed podcast episode. Every clip gets one of 12 emotions, predicted from its Urdu "
           "transcript by a multilingual-E5 encoder and a neural classifier trained on human-reviewed labels.")

with st.sidebar:
    st.header("Input")
    st.markdown("CSV with at least these columns:\n- `start_s` — clip start time\n- `transcript` — Urdu text of the clip")
    unit = st.radio("Unit of `start_s`", ["seconds (as in the project CSVs)", "minutes"], index=0)
    st.markdown("If the file also has a `human_label` column, the app compares its predictions with it.")

uploaded = st.file_uploader("Episode CSV", type=["csv"])
if uploaded is None:
    st.info("Upload a CSV file to start.")
    st.stop()

try:
    df, text_col, notes = read_and_check(uploaded)
except ValueError as e:
    st.error(f"**Input error:** {e}")
    st.stop()
for n in notes:
    st.warning(n)
if unit.startswith("minutes"):
    df["start_s"] = df["start_s"] * 60

bundle, clf, tok, enc, genre = load_models()
labels = bundle["labels"]
emotion_order = labels

t0 = time.time()
progress = st.progress(0.0, text="Starting…")
emb = embed(df[text_col].tolist(), bundle, tok, enc, progress)
proba = classify(emb, bundle, clf)
progress.progress(1.0, text=f"Done: {len(df)} clips in {time.time() - t0:.1f} s")

df["predicted_emotion"] = np.array(labels)[proba.argmax(1)]
df["confidence"] = proba.max(1).round(3)
df["time"] = df["start_s"].apply(mmss)
df["minute"] = (df["start_s"] / 60).round(2)
df["bin_start_min"] = (df["start_s"] // BIN_S * BIN_S / 60).astype(int)

# ---- summary
non_neutral = df["predicted_emotion"].ne("neutral")
top = df.loc[non_neutral, "predicted_emotion"].value_counts()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Clips", len(df))
c2.metric("Episode length", mmss(df["start_s"].max()))
c3.metric("Emotional (non-neutral) clips", f"{non_neutral.mean():.0%}")
c4.metric("Most frequent emotion (excl. neutral)", top.index[0] if len(top) else "—")

# ---- podcast genre (episode level = average of the clip probabilities, as in Task 3)
if genre is not None:
    gb, gclf = genre
    gp = classify(emb, gb, gclf).mean(0)
    order_g = np.argsort(gp)[::-1]
    gtop = [(gb["labels"][i], float(gp[i])) for i in order_g[:3]]
    gcol1, gcol2 = st.columns([1, 2])
    gcol1.metric("Predicted podcast genre", gtop[0][0], help="Average of the genre probabilities of all clips. "
                 "The model knows the genres that had training episodes (no Food or Fitness).")
    with gcol2:
        st.markdown("**Top 3 genres**")
        for name, prob in gtop:
            st.progress(min(max(prob, 0.0), 1.0), text=f"{name}: {prob:.0%}")
    if "genre" in df.columns and df["genre"].notna().any():
        given = str(df["genre"].dropna().mode().iloc[0])
        st.caption(f"Genre in the uploaded file: **{given}**")

if "human_label" in df.columns:
    from sklearn.metrics import f1_score
    hl = df["human_label"].astype(str).str.strip().str.lower()
    m = hl.isin(labels)
    if m.any():
        f1 = f1_score(hl[m], df.loc[m, "predicted_emotion"], labels=sorted(set(hl[m])), average="macro",
                      zero_division=0)
        st.info(f"Compared with the `human_label` column ({int(m.sum())} clips): "
                f"agreement {np.mean(hl[m] == df.loc[m, 'predicted_emotion']):.0%}, macro-F1 {f1:.2f}.")

tab1, tab2, tab3 = st.tabs(["Predictions", "Emotion trends (5-minute bins)", "Clip timeline"])

# ---- 1. table + download
with tab1:
    show = df[["time", "predicted_emotion", "confidence", text_col]].rename(
        columns={"time": "start", "predicted_emotion": "emotion", text_col: "transcript"})
    st.dataframe(show, width="stretch", height=480,
                 column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1,
                                                                              format="%.2f")})
    out = df.drop(columns=["bin_start_min"]).copy()
    for i, l in enumerate(labels):
        out[f"p_{l}"] = proba[:, i].round(4)
    st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode("utf-8-sig"),
                       file_name="emotion_predictions.csv", mime="text/csv")

# ---- 2. share of each emotion per 5-minute bin
with tab2:
    share = (pd.crosstab(df["bin_start_min"], df["predicted_emotion"], normalize="index")
             .reindex(columns=emotion_order, fill_value=0))
    long = share.reset_index().melt(id_vars="bin_start_min", var_name="emotion", value_name="share")
    long["bin"] = long["bin_start_min"].astype(str) + "–" + (long["bin_start_min"] + 5).astype(str) + " min"
    st.subheader("Share of each emotion in every 5-minute bin")
    heat = alt.Chart(long).mark_rect(stroke="white", strokeWidth=1).encode(
        x=alt.X("bin_start_min:O", title="minute (start of 5-minute bin)"),
        y=alt.Y("emotion:N", sort=emotion_order, title=None),
        color=alt.Color("share:Q", scale=alt.Scale(domain=[0, 1], range=["#ffffff", "#1757ac"]), title="share"),
        tooltip=["bin", "emotion", alt.Tooltip("share:Q", format=".0%")],
    ).properties(height=380)
    st.altair_chart(heat, width="stretch")

    st.subheader("Trend lines")
    defaults = ["neutral"] + list(top.index[:3])
    pick = st.multiselect("Emotions to plot", emotion_order, default=defaults, max_selections=8)
    if pick:
        palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
        lines = alt.Chart(long[long.emotion.isin(pick)]).mark_line(point=True, strokeWidth=2).encode(
            x=alt.X("bin_start_min:Q", title="minute"),
            y=alt.Y("share:Q", title="share of clips", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("emotion:N", sort=pick, scale=alt.Scale(domain=pick, range=palette[:len(pick)])),
            tooltip=["bin", "emotion", alt.Tooltip("share:Q", format=".0%")],
        ).properties(height=320)
        st.altair_chart(lines, width="stretch")
    st.download_button("Download 5-minute shares (CSV)", share.round(4).to_csv().encode("utf-8"),
                       file_name="emotion_shares_5min.csv", mime="text/csv")

# ---- 3. per-clip timeline
with tab3:
    st.subheader("Predicted emotion of every clip along the episode")
    tl = df[["minute", "time", "predicted_emotion", "confidence", text_col]].copy()
    tl["snippet"] = tl[text_col].str.slice(0, 120)
    timeline = alt.Chart(tl).mark_circle(size=90, color="#257de0").encode(
        x=alt.X("minute:Q", title="minute of episode"),
        y=alt.Y("predicted_emotion:N", sort=emotion_order, title=None),
        opacity=alt.Opacity("confidence:Q", scale=alt.Scale(domain=[0, 1], range=[0.25, 1]), title="confidence"),
        tooltip=["time", "predicted_emotion", alt.Tooltip("confidence:Q", format=".2f"), "snippet"],
    ).properties(height=400).interactive(bind_y=False)
    st.altair_chart(timeline, width="stretch")
    st.caption("Darker dots = more confident predictions. Hover a dot to read the clip; scroll to zoom in time.")

st.caption("Model: multilingual-E5-base (mean pooling) + MLP trained on human labels (12 emotions; genre: separate MLP "
           "on the same embeddings). "
           "Predictions are automatic and can be wrong, especially for sarcasm, which often depends on tone of voice.")
